"""Flask GUI for FIA.

Provides a sleek web interface while reusing the existing FIA engine pipeline.
"""

from __future__ import annotations

import json
import re
import threading
import random
from datetime import datetime
from pathlib import Path
from typing import Any
from collections import Counter

from flask import Flask, jsonify, render_template, request

import config
from main import FIA
from utils import network
from utils.gpu_monitor import get_vram_usage_mb
from utils.logger import get_logger

log = get_logger("web_app")


SETTINGS_FILE = Path(config.DATA_DIR) / "gui_settings.json"
SETTINGS_SCHEMA: dict[str, tuple[type, Any]] = {
    "VAD_THRESHOLD": (float, config.VAD_THRESHOLD),
    "MAX_RESPONSE_SENTENCES": (int, config.MAX_RESPONSE_SENTENCES),
    "WHISPER_MODEL_SIZE": (str, config.WHISPER_MODEL_SIZE),
    "PHI3_N_GPU_LAYERS": (int, config.PHI3_N_GPU_LAYERS),
}


class GUIEngine:
    """Thread-safe adapter between the web UI and FIA backend."""

    def __init__(self):
        self.fia = FIA()
        self._initialized = False
        self._init_lock = threading.Lock()
        self._engine_lock = threading.RLock()
        self._settings = self._load_settings()
        self.active_topic_title: str = "General"

    def _load_settings(self) -> dict[str, Any]:
        settings = {key: default for key, (_, default) in SETTINGS_SCHEMA.items()}
        if SETTINGS_FILE.exists():
            try:
                loaded = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                for key, value in loaded.items():
                    if key in SETTINGS_SCHEMA:
                        settings[key] = value
            except (json.JSONDecodeError, OSError):
                pass

        for key, value in settings.items():
            setattr(config, key, value)
        return settings

    def get_settings(self) -> dict[str, Any]:
        return dict(self._settings)

    def update_settings(self, changes: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = {}
        for key, value in changes.items():
            if key not in SETTINGS_SCHEMA:
                continue

            target_type = SETTINGS_SCHEMA[key][0]
            try:
                casted = target_type(value)
            except (TypeError, ValueError):
                continue

            # Keep VAD threshold bounded to a safe range.
            if key == "VAD_THRESHOLD":
                casted = max(0.3, min(0.8, casted))

            normalized[key] = casted

        if not normalized:
            return self.get_settings()

        self._settings.update(normalized)
        for key, value in normalized.items():
            setattr(config, key, value)

        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(
            json.dumps(self._settings, indent=2),
            encoding="utf-8",
        )
        return self.get_settings()

    def ensure_initialized(self) -> None:
        if self._initialized:
            return

        with self._init_lock:
            if self._initialized:
                return
            # Web mode: skip voice hardware (mic/STT/TTS) by default.
            # Voice components are lazily loaded via ensure_voice_ready().
            self.fia.initialize(load_voice=False)
            self._initialized = True

    def ensure_voice_ready(self) -> None:
        """Lazily initialise voice components the first time they're needed."""
        self.ensure_initialized()
        if self.fia.listener is not None:
            return  # already loaded
        with self._init_lock:
            if self.fia.listener is not None:
                return
            from voice.listener import VoiceListener
            from voice.transcriber import Transcriber
            from voice.speaker import Speaker
            self.fia.listener = VoiceListener()
            self.fia.transcriber = Transcriber()
            self.fia.transcriber.load()
            self.fia.speaker = Speaker()

    def start_session(self, name: str, topic: str = "General") -> dict[str, Any]:
        self.ensure_initialized()

        with self._engine_lock:
            clean_name = (name or "").strip() or "Student"
            clean_topic = (topic or "General").strip() or "General"

            if self.fia.session and self.fia.session.is_active:
                self._end_session_internal()

            learner = self.fia.profile_db.get_or_create(clean_name)
            weak_areas = self.fia.profile_db.get_weak_areas(learner["id"])
            learner["weak_areas"] = weak_areas

            self.active_topic_title = clean_topic

            self.fia.learner = learner
            self.fia.pedagogy.update_learner(learner)
            self.fia.start_session()
            self.fia.session.set_topic(self.active_topic_title)

            return {
                "learner": learner,
                "greeting": (
                    f"Hi {learner['name']}! I'm FIA, your AI tutor. "
                    "What would you like to learn about today?"
                ),
                "turn": self.fia.session.turn_count,
                "thread": {
                    "title": self.active_topic_title,
                    "progress": 0.0,
                    "confidence": 0.0,
                },
            }

    def process_message(self, message: str) -> dict[str, Any]:
        self.ensure_initialized()

        with self._engine_lock:
            if not self.fia.session or not self.fia.session.is_active:
                raise RuntimeError("No active session")

            response = self.fia.process_turn(message)
            if response is None:
                summary = self._end_session_internal()
                return {
                    "sessionEnded": True,
                    "response": "Goodbye! Great learning session today!",
                    "summary": summary,
                    "turn": 0,
                    "model": self.fia.router.active_model,
                }

            return {
                "sessionEnded": False,
                "response": response,
                "turn": self.fia.session.turn_count,
                "model": self.fia.router.active_model,
            }

    def process_voice_turn(self, timeout_seconds: int = 15) -> dict[str, Any]:
        self.ensure_voice_ready()

        with self._engine_lock:
            if not self.fia.session or not self.fia.session.is_active:
                raise RuntimeError("No active session")

            if self.fia.speaker and self.fia.speaker.is_speaking:
                self.fia.speaker.stop()

            segment_box: dict[str, Any] = {"audio": None, "error": None}

            def _capture_one() -> None:
                try:
                    for segment in self.fia.listener.listen():
                        segment_box["audio"] = segment
                        break
                except Exception as exc:
                    segment_box["error"] = str(exc)
                finally:
                    self.fia.listener.stop()

            worker = threading.Thread(target=_capture_one, daemon=True)
            worker.start()
            worker.join(timeout=timeout_seconds)

            if worker.is_alive():
                self.fia.listener.stop()
                worker.join(timeout=2)
                raise RuntimeError("Voice capture timed out. Please try again.")

            if segment_box["error"]:
                raise RuntimeError(f"Voice error: {segment_box['error']}")

            audio = segment_box["audio"]
            if audio is None:
                raise RuntimeError("No speech detected.")

            transcript = self.fia.transcriber.transcribe(audio).strip()
            if not transcript:
                raise RuntimeError("Could not transcribe your speech.")

            result = self.process_message(transcript)
            result["transcript"] = transcript
            return result

    def end_session(self) -> str:
        self.ensure_initialized()
        with self._engine_lock:
            return self._end_session_internal()

    def _end_session_internal(self) -> str:
        summary = ""
        if self.fia.session and self.fia.session.is_active:
            summary = self.fia.session.get_summary()
            self.fia.end_session()
        return summary

    def status(self) -> dict[str, Any]:
        self.ensure_initialized()
        with self._engine_lock:
            session_duration = 0.0
            turn_count = 0
            if self.fia.session and self.fia.session.is_active:
                session_duration = self.fia.session.duration_minutes
                turn_count = self.fia.session.turn_count

            return {
                "online": network.is_online(),
                "activeModel": self.fia.router.active_model if self.fia.router else "none",
                "turnCount": turn_count,
                "sessionDurationMin": round(session_duration, 2),
                "vramUsedMb": get_vram_usage_mb(),
                "isSpeaking": self.fia.speaker.is_speaking if self.fia.speaker else False,
                "activeThreadTitle": self.active_topic_title,
            }

    def history(self, limit: int = 10) -> list[dict[str, Any]]:
        self.ensure_initialized()
        with self._engine_lock:
            if not self.fia.learner:
                return []

            rows = self.fia.profile_db.get_session_history(self.fia.learner["id"], limit=limit)
            normalized: list[dict[str, Any]] = []
            for row in rows:
                topics = []
                raw_topics = row.get("topics_covered")
                if raw_topics:
                    try:
                        topics = json.loads(raw_topics)
                    except (TypeError, ValueError):
                        topics = []

                normalized.append(
                    {
                        "id": row.get("id"),
                        "startedAt": row.get("started_at"),
                        "endedAt": row.get("ended_at"),
                        "turns": row.get("turns", 0),
                        "topics": topics,
                        "summary": row.get("summary") or "No summary captured.",
                    }
                )
            return normalized

    def history_interactions(self, session_id: int) -> list[dict[str, Any]]:
        """Get a full transcript for a learner session."""
        self.ensure_initialized()
        with self._engine_lock:
            if not self.fia.learner:
                raise RuntimeError("No active learner")

            learner_id = self.fia.learner["id"]
            session_row = self.fia.profile_db.db.fetchone(
                "SELECT id FROM session_logs WHERE id = ? AND learner_id = ?",
                (session_id, learner_id),
            )
            if not session_row:
                raise RuntimeError("Session not found for this learner")

            rows = self.fia.profile_db.get_session_interactions(session_id)
            transcript: list[dict[str, Any]] = []
            for row in rows:
                ts = row.get("timestamp")
                user_text = (row.get("user_text") or "").strip()
                response = (row.get("response") or "").strip()

                if user_text:
                    transcript.append(
                        {
                            "role": "user",
                            "text": user_text,
                            "timestamp": ts,
                        }
                    )

                if response:
                    transcript.append(
                        {
                            "role": "assistant",
                            "text": response,
                            "timestamp": ts,
                            "intent": row.get("intent") or "",
                            "strategy": row.get("strategy") or "",
                            "model": row.get("model_used") or "",
                        }
                    )

            return transcript

    def analytics(self) -> dict[str, Any]:
        self.ensure_initialized()
        with self._engine_lock:
            if not self.fia.learner:
                return {
                    "topics": [],
                    "weakAreas": [],
                    "strongAreas": [],
                    "sessions": [],
                    "modelUsage": [],
                    "totals": {
                        "sessions": 0,
                        "turns": 0,
                    },
                }

            learner_id = self.fia.learner["id"]
            topics = self.fia.profile_db.get_all_topics(learner_id)
            weak = self.fia.profile_db.get_weak_areas(learner_id)
            strong = self.fia.profile_db.get_strong_areas(learner_id)
            sessions = self.fia.profile_db.get_session_history(learner_id, limit=50)
            model_usage = self.fia.profile_db.get_model_usage_stats(learner_id)
            quiz_stats = self.fia.profile_db.get_quiz_stats(learner_id)

            total_turns = sum(int(item.get("turns") or 0) for item in sessions)
            trend = [
                {
                    "label": (item.get("started_at") or "")[:10],
                    "turns": int(item.get("turns") or 0),
                }
                for item in reversed(sessions)
            ]

            return {
                "topics": [
                    {
                        "topic": item.get("topic", ""),
                        "confidence": float(item.get("confidence") or 0.0),
                    }
                    for item in topics
                ],
                "weakAreas": weak,
                "strongAreas": strong,
                "sessions": trend,
                "modelUsage": [
                    {
                        "model": item.get("model_used") or "unknown",
                        "count": int(item.get("count") or 0),
                    }
                    for item in model_usage
                ],
                "totals": {
                    "sessions": len(sessions),
                    "turns": total_turns,
                },
                "quiz": quiz_stats,
            }

    def _collect_learning_material(self, limit_chunks: int = 40) -> list[str]:
        """Collect recent chat content for study-tool generation."""
        if not self.fia.learner:
            return []

        material: list[str] = []

        # Add recent chat from current thread/session context.
        if self.fia.session:
            interactions = self.fia.profile_db.get_session_interactions(self.fia.session.session_id)
            for i in interactions:
                user_text = (i.get("user_text") or "").strip()
                response = (i.get("response") or "").strip()
                if user_text:
                    material.append(f"Student asked: {user_text}")
                if response:
                    material.append(f"Tutor explained: {response}")

        return [m for m in material if m]

    def _generate_with_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Send a prompt to the model router and return raw text response."""
        if not self.fia.router:
            raise RuntimeError("Model router not initialized")

        from intelligence.pedagogy import PromptPayload
        payload = PromptPayload(
            system_prompt=system_prompt,
            conversation_history=[],
            user_message=user_prompt,
            strategy="study_tool",
            intent="study_tool",
        )
        return self.fia.router.route(payload)

    def _parse_json_from_llm(self, raw: str) -> Any:
        """Extract JSON from an LLM response that might have markdown fences."""
        cleaned = re.sub(r"```(?:json)?", "", raw).strip()
        cleaned = cleaned.rstrip("`").strip()
        return json.loads(cleaned)

    def generate_revision_sheet(self) -> dict[str, Any]:
        """Create a revision sheet using LLM to intelligently summarize material."""
        self.ensure_initialized()
        with self._engine_lock:
            if not self.fia.learner:
                raise RuntimeError("Start a session first")

            material = self._collect_learning_material(limit_chunks=60)
            combined = "\n\n".join(material)[:12000]

            if not combined.strip():
                return {
                    "title": f"Revision Sheet: {self.active_topic_title}",
                    "keyTerms": [],
                    "summaryPoints": ["No study material available yet. Start a tutoring session first."],
                    "actionPlan": ["Start a topic discussion with FIA", "Ask for examples or explanations", "Come back here to generate a revision sheet"],
                }

            system_prompt = (
                "You are an expert study-tool generator. Given the student's recent tutoring context, "
                "create a comprehensive revision sheet. Respond with ONLY valid JSON, no extra text.\n"
                "The JSON must have this exact structure:\n"
                '{"keyTerms": ["term1", "term2", ...], '
                '"summaryPoints": ["point1", "point2", ...], '
                '"actionPlan": ["step1", "step2", ...]}\n'
                "Rules:\n"
                "- keyTerms: 5-8 of the most important terms/concepts from the material\n"
                "- summaryPoints: 4-6 clear, concise summary points covering the key ideas\n"
                "- actionPlan: 3-4 actionable study steps specific to this material\n"
                "- All content must come directly from the provided tutoring context, not made up\n"
                "- Use clear, student-friendly language"
            )
            user_prompt = (
                f"Topic: {self.active_topic_title}\n\n"
                f"STUDY MATERIAL:\n{combined}\n\n"
                "Generate a revision sheet from this material."
            )

            try:
                raw = self._generate_with_llm(system_prompt, user_prompt)
                parsed = self._parse_json_from_llm(raw)
                return {
                    "title": f"Revision Sheet: {self.active_topic_title}",
                    "keyTerms": parsed.get("keyTerms", [])[:8],
                    "summaryPoints": parsed.get("summaryPoints", [])[:6],
                    "actionPlan": parsed.get("actionPlan", [])[:4],
                }
            except Exception as e:
                log.warning(f"LLM revision sheet failed, using fallback: {e}")
                sentences = re.split(r"(?<=[.!?])\s+", combined)
                sentences = [s.strip() for s in sentences if len(s.strip()) > 25]
                word_tokens = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", combined.lower())
                stop = {"that", "this", "with", "from", "have", "your", "their", "about", "into", "when", "where", "which", "what", "there", "were", "been", "will", "would", "could", "should", "them", "they", "then", "than"}
                freq = Counter(w for w in word_tokens if w not in stop)
                key_terms = [term for term, _ in freq.most_common(6)]
                return {
                    "title": f"Revision Sheet: {self.active_topic_title}",
                    "keyTerms": key_terms,
                    "summaryPoints": sentences[:5] if sentences else ["Not enough material yet."],
                    "actionPlan": ["Review the key terms above", "Explain each concept in your own words", "Test yourself with the quiz feature"],
                }

    def generate_flashcards(self, count: int = 6) -> dict[str, Any]:
        """Generate Q&A flashcards using LLM from recent tutoring context."""
        self.ensure_initialized()
        with self._engine_lock:
            if not self.fia.learner:
                raise RuntimeError("Start a session first")

            material = self._collect_learning_material(limit_chunks=60)
            combined = "\n\n".join(material)[:12000]

            if not combined.strip():
                return {
                    "topic": self.active_topic_title,
                    "cards": [{"question": "How do I get started?", "answer": "Start a tutoring session, ask FIA about a topic, then come back to generate flashcards from the discussion."}],
                }

            system_prompt = (
                "You are an expert study-tool generator. Given the student's recent tutoring context, "
                f"create exactly {count} flashcards for active recall practice. "
                "Respond with ONLY valid JSON, no extra text.\n"
                "The JSON must be an array of objects:\n"
                '[{"question": "...", "answer": "..."}, ...]\n'
                "Rules:\n"
                "- Questions should test understanding, not just recall single words\n"
                "- Ask 'What is...', 'How does...', 'Why...', 'Explain...', 'Compare...' style questions\n"
                "- Answers should be 1-3 sentences, clear and educational\n"
                "- All content must come directly from the provided tutoring context\n"
                "- Cover different aspects of the material, don't repeat topics\n"
                "- Use clear, student-friendly language"
            )
            user_prompt = (
                f"Topic: {self.active_topic_title}\n\n"
                f"STUDY MATERIAL:\n{combined}\n\n"
                f"Generate {count} flashcards from this material."
            )

            try:
                raw = self._generate_with_llm(system_prompt, user_prompt)
                parsed = self._parse_json_from_llm(raw)
                cards = parsed if isinstance(parsed, list) else parsed.get("cards", parsed.get("flashcards", []))
                if not isinstance(cards, list):
                    cards = []
                return {
                    "topic": self.active_topic_title,
                    "cards": [{"question": c.get("question", ""), "answer": c.get("answer", "")} for c in cards[:count]],
                }
            except Exception as e:
                log.warning(f"LLM flashcard generation failed, using fallback: {e}")
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", combined) if len(s.strip()) > 35]
                cards = []
                for s in sentences[:count]:
                    words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", s)
                    if words:
                        focus = max(words, key=len)
                        cards.append({"question": f"What can you tell me about: {focus}?", "answer": s})
                return {"topic": self.active_topic_title, "cards": cards or [{"question": "What is the key idea?", "answer": "Add more material to generate richer flashcards."}]}

    def generate_quiz(self, count: int = 5) -> dict[str, Any]:
        """Generate multiple-choice quiz using LLM from recent tutoring context."""
        self.ensure_initialized()
        with self._engine_lock:
            if not self.fia.learner:
                raise RuntimeError("Start a session first")

            material = self._collect_learning_material(limit_chunks=80)
            combined = "\n\n".join(material)[:16000]

            if not combined.strip():
                return {
                    "topic": self.active_topic_title,
                    "questions": [{"question": "What should you do first?", "options": ["Start a tutoring session", "Close the browser", "Delete everything", "Ignore the app"], "answerIndex": 0}],
                }

            system_prompt = (
                "You are an expert quiz generator. Given the student's recent tutoring context, "
                f"create exactly {count} multiple-choice questions that test genuine understanding. "
                "Respond with ONLY valid JSON, no extra text.\n"
                "The JSON must be an array of objects:\n"
                '[{"question": "...", "options": ["A", "B", "C", "D"], "answerIndex": 0}, ...]\n'
                "Rules:\n"
                "- Each question must have exactly 4 options\n"
                "- answerIndex is 0-based (0 for first option, 3 for last)\n"
                "- Questions should test understanding, not trivial details\n"
                "- Wrong options (distractors) should be plausible but clearly incorrect\n"
                "- All questions and correct answers must come from the provided tutoring context\n"
                "- Cover different parts of the material\n"
                "- Use clear, unambiguous language"
            )
            user_prompt = (
                f"Topic: {self.active_topic_title}\n\n"
                f"STUDY MATERIAL:\n{combined}\n\n"
                f"Generate {count} multiple-choice quiz questions from this material."
            )

            try:
                raw = self._generate_with_llm(system_prompt, user_prompt)
                parsed = self._parse_json_from_llm(raw)
                questions = parsed if isinstance(parsed, list) else parsed.get("questions", [])
                if not isinstance(questions, list):
                    questions = []

                valid = []
                for q in questions:
                    opts = q.get("options", [])
                    idx = q.get("answerIndex", 0)
                    if len(opts) == 4 and isinstance(idx, int) and 0 <= idx <= 3:
                        valid.append({"question": q.get("question", ""), "options": opts, "answerIndex": idx})
                    if len(valid) >= count:
                        break

                if valid:
                    return {"topic": self.active_topic_title, "questions": valid}
                raise ValueError("No valid questions parsed from LLM response")

            except Exception as e:
                log.warning(f"LLM quiz generation failed, using fallback: {e}")
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", combined) if len(s.strip()) > 45]
                pool_words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", combined)
                pool_words = [w for w in pool_words if w.lower() not in {"that", "with", "from", "this", "what", "when"}]
                unique_pool = list(dict.fromkeys(pool_words))
                questions = []
                random.shuffle(sentences)
                for sentence in sentences:
                    words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", sentence)
                    if len(words) < 4:
                        continue
                    answer = max(words, key=len)
                    prompt = sentence.replace(answer, "_____", 1)
                    decoys = [w for w in unique_pool if w.lower() != answer.lower()]
                    random.shuffle(decoys)
                    options = [answer] + decoys[:3]
                    if len(options) < 4:
                        continue
                    random.shuffle(options)
                    correct = options.index(answer)
                    questions.append({"question": prompt, "options": options, "answerIndex": correct})
                    if len(questions) >= count:
                        break
                if not questions:
                    questions = [{"question": f"What is {self.active_topic_title} about?", "options": ["A core study concept", "A random topic", "A hardware setting", "A UI theme"], "answerIndex": 0}]
                return {"topic": self.active_topic_title, "questions": questions}

    def submit_quiz(self, answers: list[int], questions: list[dict[str, Any]]) -> dict[str, Any]:
        """Score a quiz and persist an attempt."""
        self.ensure_initialized()
        with self._engine_lock:
            if not self.fia.learner:
                raise RuntimeError("Start a session first")

            total = len(questions)
            if total == 0:
                return {"score": 0, "total": 0, "percent": 0.0}

            score = 0
            for i, q in enumerate(questions):
                if i < len(answers) and int(answers[i]) == int(q.get("answerIndex", -1)):
                    score += 1

            percent = (score / total) * 100.0
            self.fia.profile_db.save_quiz_attempt(
                learner_id=self.fia.learner["id"],
                thread_id=None,
                score=percent,
                total_questions=total,
            )

            return {
                "score": score,
                "total": total,
                "percent": round(percent, 1),
            }

    def shutdown(self) -> None:
        with self._engine_lock:
            if self._initialized:
                self.fia.shutdown()
                self._initialized = False


app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)
engine = GUIEngine()


@app.route("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "time": datetime.now().isoformat()})


@app.post("/api/session/start")
def api_start_session():
    payload = request.get_json(silent=True) or {}
    try:
        result = engine.start_session(
            payload.get("name", "Student"),
            payload.get("topic", "General"),
        )
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/chat")
def api_chat():
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Message cannot be empty"}), 400

    try:
        result = engine.process_message(message)
        return jsonify(result)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/session/end")
def api_end_session():
    try:
        summary = engine.end_session()
        return jsonify({"summary": summary})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/status")
def api_status():
    try:
        return jsonify(engine.status())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/voice/turn")
def api_voice_turn():
    payload = request.get_json(silent=True) or {}
    timeout_seconds = int(payload.get("timeout", 15))
    timeout_seconds = max(5, min(timeout_seconds, 30))
    try:
        result = engine.process_voice_turn(timeout_seconds=timeout_seconds)
        return jsonify(result)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/analytics")
def api_analytics():
    try:
        return jsonify(engine.analytics())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/settings")
def api_get_settings():
    try:
        return jsonify(engine.get_settings())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.put("/api/settings")
def api_set_settings():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(engine.update_settings(payload))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/history")
def api_history():
    limit = request.args.get("limit", default=10, type=int)
    limit = max(1, min(limit, 50))
    try:
        return jsonify({"items": engine.history(limit=limit)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/history/<int:session_id>/interactions")
def api_history_interactions(session_id: int):
    try:
        return jsonify({"items": engine.history_interactions(session_id)})
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/study/quiz")
def api_study_quiz():
    count = request.args.get("count", default=5, type=int)
    count = max(1, min(count, 10))
    try:
        return jsonify(engine.generate_quiz(count=count))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/study/quiz/submit")
def api_study_quiz_submit():
    payload = request.get_json(silent=True) or {}
    try:
        answers = payload.get("answers") or []
        questions = payload.get("questions") or []
        result = engine.submit_quiz(answers=answers, questions=questions)
        return jsonify(result)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/study/revision-sheet")
def api_study_revision_sheet():
    try:
        return jsonify(engine.generate_revision_sheet())
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/study/flashcards")
def api_study_flashcards():
    count = request.args.get("count", default=6, type=int)
    count = max(1, min(count, 20))
    try:
        return jsonify(engine.generate_flashcards(count=count))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5050)
