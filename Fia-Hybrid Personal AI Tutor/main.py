"""
FIA - A Voice-First AI Tutor That Teaches, Not Just Answers.

Main pipeline: orchestrates the full voice-to-voice tutoring loop.

Pipeline:
  Microphone -> VAD -> STT -> Pedagogy Engine -> Model Router
    -> LLM (Gemini/Phi-3 fallback) -> Response Processor -> TTS -> Speaker
"""

import signal
import sys
import time
import re

import config
from utils.logger import get_logger
# Voice modules are imported lazily in initialize() to avoid
# requiring sounddevice/torch when running in text-only (web) mode.
from intelligence.pedagogy import PedagogyEngine
from intelligence.model_router import ModelRouter
from intelligence.response_processor import ResponseProcessor
from data.learner_profile import LearnerProfile
from data.session import SessionState

log = get_logger("main")

# ─── ASCII Banner ────────────────────────────────────────
BANNER = r"""
 _____ ___    _
|  ___|_ _|  / \
| |_   | |  / _ \
|  _|  | | / ___ \
|_|   |___/_/   \_\

Voice-First AI Tutor
"""


class FIA:
    """Main application class - orchestrates the complete pipeline."""

    def __init__(self):
        self.listener = None       # VoiceListener (lazy-loaded)
        self.transcriber = None    # Transcriber (lazy-loaded)
        self.speaker = None        # Speaker (lazy-loaded)
        self.pedagogy: PedagogyEngine | None = None
        self.router: ModelRouter | None = None
        self.processor: ResponseProcessor | None = None
        self.profile_db: LearnerProfile | None = None
        self.session: SessionState | None = None
        self.learner: dict | None = None
        self._running = False

    def initialize(self, load_voice: bool = True):
        """Initialize all components.

        Args:
            load_voice: When False, skip microphone/STT/TTS setup.
        """
        log.info("Initializing FIA...")

        # Data layer
        self.profile_db = LearnerProfile()

        # Voice I/O
        if load_voice:
            log.info("Setting up voice components...")
            from voice.listener import VoiceListener
            from voice.transcriber import Transcriber
            from voice.speaker import Speaker
            self.listener = VoiceListener()
            self.transcriber = Transcriber()
            self.transcriber.load()
            self.speaker = Speaker()
        else:
            log.info("Skipping voice component setup (text mode)")

        # Intelligence
        self.pedagogy = PedagogyEngine()
        self.router = ModelRouter()
        self.processor = ResponseProcessor()

        log.info("All components initialized")

    def setup_learner(self):
        """Set up the learner profile (first-time or returning)."""
        print("\n--- Learner Setup ---")
        name = input("What's your name? ").strip()
        if not name:
            name = "Student"

        self.learner = self.profile_db.get_or_create(name)
        self.pedagogy.update_learner(self.learner)

        # Load weak areas
        weak = self.profile_db.get_weak_areas(self.learner["id"])
        self.learner["weak_areas"] = weak

        print(f"\nWelcome, {self.learner['name']}! "
              f"(Level: {self.learner['level']})")
        if weak:
            print(f"Areas to work on: {', '.join(weak)}")
        print()

    def start_session(self):
        """Start a new tutoring session."""
        session_id = self.profile_db.start_session(self.learner["id"])
        self.session = SessionState(
            session_id=session_id,
            learner_id=self.learner["id"],
        )
        log.info(f"Session {session_id} started")

        # Greet the learner
        greeting = (
            f"Hi {self.learner['name']}! I'm FIA, your AI tutor. "
            "What would you like to learn about today?"
        )
        print(f"\nFIA: {greeting}\n")
        if self.speaker:
            self.speaker.speak(greeting)

    def _infer_topic(self, user_text: str) -> str:
        """Infer a compact topic label from user input."""
        text = (user_text or "").strip().lower()
        if not text:
            return "general"

        cleaned = re.sub(r"[^a-z0-9\s]", " ", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        for prefix in (
            "what is ", "what s ", "explain ", "tell me about ",
            "define ", "how does ", "how do ", "why does ", "why do ",
        ):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
                break

        stop = {
            "the", "a", "an", "to", "for", "of", "in", "on", "and",
            "is", "are", "do", "does", "i", "me", "you", "please",
            "simply", "simple", "about", "meaning", "life",
            "how", "what", "why", "when", "where", "who", "which",
        }
        words = [w for w in cleaned.split() if len(w) > 2 and w not in stop]
        if not words:
            return "general"
        return " ".join(words[:4])

    def _confidence_delta_for_intent(self, intent: str) -> float:
        """Heuristic confidence adjustment per user intent."""
        if intent in {"confusion"}:
            return -0.06
        if intent in {"agreement"}:
            return 0.10
        if intent in {"answer"}:
            return 0.07
        if intent in {"concept_query", "topic_change", "explore"}:
            return 0.04
        return 0.02

    def process_turn(
        self,
        user_text: str,
        preferred_language: str = "auto",
    ) -> str | None:
        """
        Process a single conversation turn.
        Returns the response text, or None to end session.
        """
        # Check for session control
        intent_check = self.pedagogy.classify_intent(user_text)
        if intent_check == "session_control":
            return None

        # Add user turn to session
        self.session.add_turn("user", user_text)

        # Pedagogy engine: classify + strategize + build prompt
        payload = self.pedagogy.process(user_text, self.session, preferred_language=preferred_language)

        # Track session topic and progress signals for analytics.
        if payload.intent in {"concept_query", "topic_change", "explore"}:
            topic = self._infer_topic(user_text)
            self.session.set_topic(topic)
            self.pedagogy.add_covered_topic(topic)
        elif not self.session.current_topic:
            self.session.set_topic("general")

        current_topic = self.session.current_topic or "general"
        self.profile_db.update_topic(
            learner_id=self.learner["id"],
            topic=current_topic,
            confidence_delta=self._confidence_delta_for_intent(payload.intent),
        )

        was_correct = None
        if payload.intent == "agreement":
            was_correct = True
        elif payload.intent == "confusion":
            was_correct = False
        self.pedagogy.record_outcome(was_correct)

        # Route to appropriate model
        raw_response = self.router.route(payload)

        # Clean response for speech
        response = self.processor.clean(raw_response, strategy=payload.strategy)

        if not response:
            response = "Hmm, let me think about that differently. Could you rephrase your question?"

        # Add response to session
        self.session.add_turn("assistant", response)

        # Log interaction
        self.profile_db.log_interaction(
            session_id=self.session.session_id,
            data={
                "user_text": user_text,
                "intent": payload.intent,
                "strategy": payload.strategy,
                "model_used": self.router.active_model,
                "response": response,
                "was_correct": was_correct,
            },
        )

        # Auto-save check
        if self.session.should_autosave:
            self.profile_db.update_last_session(self.learner["id"])
            log.debug(f"Auto-saved at turn {self.session.turn_count}")

        return response

    def run_voice_loop(self):
        """Main voice interaction loop."""
        if not self.listener or not self.transcriber or not self.speaker:
            raise RuntimeError("Voice components are not initialized")

        self._running = True
        print("Listening... (speak to interact, say 'stop' to end)\n")

        try:
            for audio_segment in self.listener.listen():
                if not self._running:
                    break

                # Stop speaker if still talking (interruptible)
                if self.speaker.is_speaking:
                    self.speaker.stop()

                # Transcribe
                user_text = self.transcriber.transcribe(audio_segment)
                if not user_text:
                    continue

                print(f"You: {user_text}")

                # Process turn
                response = self.process_turn(user_text)
                if response is None:
                    print("\nFIA: Goodbye! Great learning session today!")
                    self.speaker.speak("Goodbye! Great learning session today!")
                    break

                print(f"FIA: {response}")
                print(f"     [{self.router.active_model}] "
                      f"(turn {self.session.turn_count})\n")

                # Speak response
                self.speaker.speak(response)

        except KeyboardInterrupt:
            print("\n\nSession interrupted by user.")
        finally:
            self._running = False

    def run_text_loop(self):
        """
        Text-based interaction loop (fallback when audio doesn't work).
        Useful for testing without a microphone.
        """
        self._running = True
        print("Text mode: Type your messages (type 'quit' to exit)\n")

        while self._running:
            try:
                user_text = input("You: ").strip()
                if not user_text:
                    continue

                response = self.process_turn(user_text)
                if response is None:
                    print("\nFIA: Goodbye! Great learning session today!\n")
                    break

                print(f"FIA: {response}")
                print(f"     [{self.router.active_model}] "
                      f"(turn {self.session.turn_count})\n")

            except (KeyboardInterrupt, EOFError):
                print("\n\nSession ended.")
                break

        self._running = False

    def end_session(self):
        """End the current session and save data."""
        if self.session and self.session.is_active:
            self.session.end()
            self.profile_db.end_session(
                session_id=self.session.session_id,
                turns=self.session.turn_count,
                topics=self.session.topics_covered,
                summary=self.session.get_summary(),
            )
            self.profile_db.update_last_session(self.learner["id"])
            print(f"\n{self.session.get_summary()}")

    def shutdown(self):
        """Clean up all resources."""
        log.info("Shutting down FIA...")
        self._running = False

        if self.listener:
            self.listener.stop()
        if self.speaker:
            self.speaker.stop()
        if self.router:
            self.router.shutdown()
        if self.transcriber:
            self.transcriber.unload()

        from data.database import get_db
        get_db().close()

        log.info("FIA shutdown complete")

    def run(self, mode: str = "voice"):
        """
        Main entry point.

        Args:
            mode: 'voice' for microphone input, 'text' for keyboard input
        """
        print(BANNER)

        # Handle Ctrl+C gracefully
        def signal_handler(sig, frame):
            print("\n\nShutting down gracefully...")
            self._running = False
            if self.listener:
                self.listener.stop()

        signal.signal(signal.SIGINT, signal_handler)

        try:
            self.initialize(load_voice=(mode != "text"))
            self.setup_learner()
            self.start_session()

            if mode == "text":
                self.run_text_loop()
            else:
                self.run_voice_loop()

        except Exception as e:
            log.error(f"Fatal error: {e}", exc_info=True)
            print(f"\nFatal error: {e}")
        finally:
            self.end_session()
            self.shutdown()


def main():
    """CLI entry point."""
    mode = "voice"

    # Check for --text flag
    if "--text" in sys.argv:
        mode = "text"
        print("Starting in TEXT mode (no microphone required)")
    else:
        print("Starting in VOICE mode (microphone required)")
        print("Tip: Use --text flag for text-only mode\n")

    fia = FIA()
    fia.run(mode=mode)


if __name__ == "__main__":
    main()
