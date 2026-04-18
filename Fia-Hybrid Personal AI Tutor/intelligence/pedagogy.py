"""
FIA Pedagogy Engine - The teaching brain.

Classifies user intent, selects teaching strategies, builds prompts,
and manages the learning flow. This is the most critical module.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import re

import config
from intelligence import prompts
from utils.logger import get_logger

log = get_logger("pedagogy")


@dataclass
class PromptPayload:
    """Complete payload sent to the model router."""
    system_prompt: str
    conversation_history: list[dict]
    user_message: str
    strategy: str
    intent: str
    metadata: dict = field(default_factory=dict)


class PedagogyEngine:
    """
    The teaching intelligence of FIA.
    Classifies what the user wants, decides how to teach,
    and constructs the optimal prompt for the LLM.
    """

    def __init__(self, learner_profile: dict | None = None):
        self.learner = learner_profile or {
            "name": "Student",
            "level": "beginner",
        }
        self._topics_covered: list[str] = []
        self._last_recall_time: datetime | None = None
        self._consecutive_correct = 0
        self._consecutive_wrong = 0

    def update_learner(self, profile: dict):
        """Update the learner profile reference."""
        self.learner = profile

    def _matches_pattern(self, text_lower: str, pattern: str) -> bool:
        """Match a pattern as a word/phrase boundary, not a loose substring."""
        escaped = re.escape(pattern.strip())
        return re.search(rf"(?<!\w){escaped}(?!\w)", text_lower) is not None

    def classify_intent(self, text: str) -> str:
        """
        Classify user intent from transcribed text.

        Returns one of:
            concept_query, answer, confusion, topic_change,
            agreement, session_control
        """
        text_lower = text.lower().strip()

        # Strong hint: question-form input should usually be treated as a query.
        if "?" in text_lower:
            log.debug("Intent: concept_query (question mark heuristic)")
            return "concept_query"

        # Check session control first (highest priority)
        for pattern in prompts.SESSION_CONTROL_PATTERNS:
            if self._matches_pattern(text_lower, pattern):
                log.debug(f"Intent: session_control (matched '{pattern}')")
                return "session_control"

        # Check confusion
        for pattern in prompts.CONFUSION_PATTERNS:
            if self._matches_pattern(text_lower, pattern):
                log.debug(f"Intent: confusion (matched '{pattern}')")
                return "confusion"

        # Check topic change
        for pattern in prompts.TOPIC_CHANGE_PATTERNS:
            if self._matches_pattern(text_lower, pattern):
                log.debug(f"Intent: topic_change (matched '{pattern}')")
                return "topic_change"

        # Check concept queries
        for pattern in prompts.QUERY_PATTERNS:
            if self._matches_pattern(text_lower, pattern):
                log.debug(f"Intent: concept_query (matched '{pattern}')")
                return "concept_query"

        # Check agreement
        for pattern in prompts.AGREEMENT_PATTERNS:
            if self._matches_pattern(text_lower, pattern):
                log.debug(f"Intent: agreement (matched '{pattern}')")
                return "agreement"

        # Default: treat free-form user input as exploration/query.
        log.debug("Intent: concept_query (default)")
        return "concept_query"

    def select_strategy(self, intent: str, session_state) -> str:
        """
        Select the teaching strategy based on intent and session context.
        """
        # Check if it's time for active recall
        if self._should_trigger_recall():
            log.info("Triggering active recall")
            return "recall"

        strategy_map = {
            "concept_query": "socratic",
            "confusion": "scaffold",
            "topic_change": "explore",
            "agreement": "socratic",     # Keep pushing forward
            "answer": self._evaluate_answer_strategy(),
            "session_control": "socratic",  # Won't matter, session ends
        }

        strategy = strategy_map.get(intent, "socratic")
        log.debug(f"Strategy: {strategy} (for intent: {intent})")
        return strategy

    def _evaluate_answer_strategy(self) -> str:
        """Decide strategy based on answer patterns."""
        if self._consecutive_wrong >= 2:
            return "scaffold"
        elif self._consecutive_correct >= 3:
            return "socratic"  # Challenge with harder questions
        return "encourage"

    def _should_trigger_recall(self) -> bool:
        """Check if enough time has passed to trigger active recall."""
        if not self._topics_covered:
            return False

        if self._last_recall_time is None:
            # First recall after some topics are covered
            if len(self._topics_covered) >= 2:
                return True
            return False

        elapsed = datetime.now() - self._last_recall_time
        return elapsed >= timedelta(minutes=config.RECALL_INTERVAL_MINUTES)

    def _get_recall_topic(self) -> str:
        """Pick a topic for active recall (oldest covered topic)."""
        if self._topics_covered:
            return self._topics_covered[0]
        return ""

    def build_prompt(
        self,
        user_text: str,
        strategy: str,
        session_state,
        preferred_language: str = "auto",
    ) -> str:
        """Build the complete system prompt with context."""
        weak_areas = self.learner.get("weak_areas", [])
        weak_str = ", ".join(weak_areas) if weak_areas else "none identified yet"

        recall_topic = ""
        if strategy == "recall":
            recall_topic = self._get_recall_topic()
            self._last_recall_time = datetime.now()

        current_topic = "general"
        if session_state and hasattr(session_state, "current_topic"):
            current_topic = session_state.current_topic or "general"

        return prompts.build_system_prompt(
            learner_name=self.learner.get("name", "Student"),
            learner_level=self.learner.get("level", "beginner"),
            current_topic=current_topic,
            weak_areas=weak_str,
            strategy=strategy,
            recall_topic=recall_topic,
            preferred_language=preferred_language,
        )

    def process(self, user_text: str, session_state, preferred_language: str = "auto") -> PromptPayload:
        """
        Main entry point. Process user input and produce a complete
        prompt payload for the model router.
        """
        intent = self.classify_intent(user_text)
        strategy = self.select_strategy(intent, session_state)
        system_prompt = self.build_prompt(user_text, strategy, session_state, preferred_language=preferred_language)

        # Get conversation history from session
        history = []
        if session_state and hasattr(session_state, "conversation_history"):
            history = session_state.conversation_history[
                -config.MAX_CONVERSATION_HISTORY :
            ]

        payload = PromptPayload(
            system_prompt=system_prompt,
            conversation_history=history,
            user_message=user_text,
            strategy=strategy,
            intent=intent,
            metadata={
                "learner_name": self.learner.get("name"),
                "learner_level": self.learner.get("level"),
                "consecutive_correct": self._consecutive_correct,
                "consecutive_wrong": self._consecutive_wrong,
            },
        )

        log.info(f"Pedagogy: intent={intent}, strategy={strategy}")
        return payload

    def record_outcome(self, was_correct: bool | None):
        """
        Record whether the student's answer was correct.
        Used to adapt difficulty. None means not applicable (e.g., a query).
        """
        if was_correct is None:
            return
        if was_correct:
            self._consecutive_correct += 1
            self._consecutive_wrong = 0
        else:
            self._consecutive_wrong += 1
            self._consecutive_correct = 0

    def add_covered_topic(self, topic: str):
        """Register a topic as covered in this session."""
        if topic and topic not in self._topics_covered:
            self._topics_covered.append(topic)
            log.debug(f"Topic covered: {topic}")
