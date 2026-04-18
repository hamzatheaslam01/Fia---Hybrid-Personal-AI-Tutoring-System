"""
FIA Session State - Ephemeral per-session state management.

Tracks conversation history, current topic, turn count,
and timing for active recall triggers.
"""

from dataclasses import dataclass, field
from datetime import datetime

import config
from utils.logger import get_logger

log = get_logger("session")


@dataclass
class SessionState:
    """Tracks the state of a single tutoring session."""

    session_id: int = 0
    learner_id: int = 0
    started_at: datetime = field(default_factory=datetime.now)
    turn_count: int = 0
    current_topic: str | None = None
    conversation_history: list[dict] = field(default_factory=list)
    topics_covered: list[str] = field(default_factory=list)
    model_switches: int = 0
    is_active: bool = True

    def add_turn(self, role: str, text: str):
        """Add a turn to the conversation history."""
        self.conversation_history.append({
            "role": role,
            "text": text,
            "timestamp": datetime.now().isoformat(),
        })

        # Prune old history to prevent token overflow
        if len(self.conversation_history) > config.MAX_CONVERSATION_HISTORY * 2:
            self.conversation_history = self.conversation_history[
                -config.MAX_CONVERSATION_HISTORY :
            ]

        if role == "user":
            self.turn_count += 1

    def set_topic(self, topic: str):
        """Update the current topic and track it."""
        if topic and topic != self.current_topic:
            self.current_topic = topic
            if topic not in self.topics_covered:
                self.topics_covered.append(topic)
                log.debug(f"New topic: {topic}")

    @property
    def duration_minutes(self) -> float:
        """How long the session has been running."""
        elapsed = datetime.now() - self.started_at
        return elapsed.total_seconds() / 60

    @property
    def should_autosave(self) -> bool:
        """Check if it's time for an autosave."""
        return (
            self.turn_count > 0
            and self.turn_count % config.SESSION_AUTOSAVE_TURNS == 0
        )

    def end(self):
        """Mark the session as ended."""
        self.is_active = False
        log.info(
            f"Session ended: {self.turn_count} turns, "
            f"{self.duration_minutes:.1f} minutes, "
            f"{len(self.topics_covered)} topics"
        )

    def get_summary(self) -> str:
        """Generate a brief session summary."""
        topics_str = ", ".join(self.topics_covered) if self.topics_covered else "general discussion"
        return (
            f"Session lasted {self.duration_minutes:.0f} minutes with "
            f"{self.turn_count} turns. Topics covered: {topics_str}."
        )
