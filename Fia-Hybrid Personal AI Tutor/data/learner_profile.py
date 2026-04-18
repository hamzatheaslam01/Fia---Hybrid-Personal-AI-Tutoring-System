"""
FIA Learner Profile - CRUD operations for learner data.

Manages learner identity, topic tracking, weak areas,
and performance history in SQLite.
"""

import json
from datetime import datetime

from data.database import get_db
from utils.logger import get_logger

log = get_logger("learner")


class LearnerProfile:
    """Manages persistent learner data."""

    def __init__(self):
        self.db = get_db()

    def get_or_create(self, name: str) -> dict:
        """
        Get an existing learner by name, or create a new one.
        Returns the learner as a dict.
        """
        learner = self.db.fetchone(
            "SELECT * FROM learners WHERE name = ?", (name,)
        )
        if learner:
            log.info(f"Welcome back, {name}!")
            return dict(learner)

        # Create new learner
        self.db.execute(
            "INSERT INTO learners (name, level) VALUES (?, ?)",
            (name, "beginner"),
        )
        self.db.commit()

        learner = self.db.fetchone(
            "SELECT * FROM learners WHERE name = ?", (name,)
        )
        log.info(f"New learner created: {name}")
        return dict(learner)

    def update_level(self, learner_id: int, level: str):
        """Update the learner's proficiency level."""
        self.db.execute(
            "UPDATE learners SET level = ? WHERE id = ?",
            (level, learner_id),
        )
        self.db.commit()
        log.debug(f"Learner {learner_id} level updated to {level}")

    def update_last_session(self, learner_id: int):
        """Update the last session timestamp."""
        self.db.execute(
            "UPDATE learners SET last_session = ? WHERE id = ?",
            (datetime.now().isoformat(), learner_id),
        )
        self.db.commit()

    def update_topic(
        self,
        learner_id: int,
        topic: str,
        confidence_delta: float = 0.1,
    ):
        """
        Update or create a topic record for the learner.
        confidence_delta: positive = improving, negative = struggling
        """
        existing = self.db.fetchone(
            "SELECT * FROM topics WHERE learner_id = ? AND topic = ?",
            (learner_id, topic),
        )

        if existing:
            new_confidence = max(0.0, min(1.0,
                existing["confidence"] + confidence_delta
            ))
            self.db.execute(
                """UPDATE topics
                   SET confidence = ?, times_covered = times_covered + 1,
                       last_covered = ?
                   WHERE id = ?""",
                (new_confidence, datetime.now().isoformat(), existing["id"]),
            )
        else:
            initial_confidence = max(0.0, min(1.0, 0.3 + confidence_delta))
            self.db.execute(
                """INSERT INTO topics (learner_id, topic, confidence,
                   times_covered, last_covered)
                   VALUES (?, ?, ?, 1, ?)""",
                (learner_id, topic, initial_confidence,
                 datetime.now().isoformat()),
            )

        self.db.commit()
        log.debug(f"Topic '{topic}' updated for learner {learner_id}")

    def get_weak_areas(self, learner_id: int, threshold: float = 0.4) -> list[str]:
        """Get topics where confidence is below threshold."""
        rows = self.db.fetchall(
            """SELECT topic FROM topics
               WHERE learner_id = ? AND confidence < ?
               ORDER BY confidence ASC LIMIT 5""",
            (learner_id, threshold),
        )
        return [row["topic"] for row in rows]

    def get_strong_areas(self, learner_id: int, threshold: float = 0.7) -> list[str]:
        """Get topics where confidence is above threshold."""
        rows = self.db.fetchall(
            """SELECT topic FROM topics
               WHERE learner_id = ? AND confidence >= ?
               ORDER BY confidence DESC LIMIT 5""",
            (learner_id, threshold),
        )
        return [row["topic"] for row in rows]

    def get_all_topics(self, learner_id: int) -> list[dict]:
        """Get all topics for a learner."""
        return self.db.fetchall(
            "SELECT * FROM topics WHERE learner_id = ? ORDER BY last_covered DESC",
            (learner_id,),
        )

    # --- Session Logging ---

    def start_session(self, learner_id: int) -> int:
        """Create a new session log and return the session ID."""
        cursor = self.db.execute(
            "INSERT INTO session_logs (learner_id) VALUES (?)",
            (learner_id,),
        )
        self.db.commit()
        session_id = cursor.lastrowid
        log.info(f"Session {session_id} started for learner {learner_id}")
        return session_id

    def end_session(
        self,
        session_id: int,
        turns: int,
        topics: list[str],
        summary: str = "",
    ):
        """Close a session with final stats."""
        self.db.execute(
            """UPDATE session_logs
               SET ended_at = ?, turns = ?, topics_covered = ?, summary = ?
               WHERE id = ?""",
            (
                datetime.now().isoformat(),
                turns,
                json.dumps(topics),
                summary,
                session_id,
            ),
        )
        self.db.commit()
        log.info(f"Session {session_id} ended ({turns} turns)")

    def log_interaction(self, session_id: int, data: dict):
        """Log a single interaction within a session."""
        self.db.execute(
            """INSERT INTO interactions
               (session_id, user_text, intent, strategy, model_used,
                response, was_correct)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                data.get("user_text", ""),
                data.get("intent", ""),
                data.get("strategy", ""),
                data.get("model_used", ""),
                data.get("response", ""),
                data.get("was_correct"),
            ),
        )
        self.db.commit()

    def get_session_history(self, learner_id: int, limit: int = 5) -> list[dict]:
        """Get recent session summaries for a learner."""
        return self.db.fetchall(
            """SELECT * FROM session_logs
               WHERE learner_id = ?
               ORDER BY started_at DESC LIMIT ?""",
            (learner_id, limit),
        )

    def get_interaction_count(self, session_id: int) -> int:
        """Get the number of interactions in a session."""
        result = self.db.fetchone(
            "SELECT COUNT(*) as count FROM interactions WHERE session_id = ?",
            (session_id,),
        )
        return result["count"] if result else 0

    def get_session_interactions(self, session_id: int) -> list[dict]:
        """Get ordered transcript entries for a session."""
        return self.db.fetchall(
            """SELECT * FROM interactions
               WHERE session_id = ?
               ORDER BY timestamp ASC""",
            (session_id,),
        )

    def get_model_usage_stats(self, learner_id: int) -> list[dict]:
        """Get model usage counts for the learner across interactions."""
        return self.db.fetchall(
            """SELECT i.model_used as model_used, COUNT(*) as count
               FROM interactions i
               JOIN session_logs s ON i.session_id = s.id
               WHERE s.learner_id = ?
               GROUP BY i.model_used
               ORDER BY count DESC""",
            (learner_id,),
        )

    # --- Study Tools ---

    def save_quiz_attempt(
        self,
        learner_id: int,
        score: float,
        total_questions: int,
        thread_id: int | None = None,
    ):
        """Persist a quiz attempt for learner progress tracking."""
        self.db.execute(
            """INSERT INTO quiz_attempts (learner_id, thread_id, score, total_questions)
               VALUES (?, ?, ?, ?)""",
            (learner_id, thread_id, score, total_questions),
        )
        self.db.commit()

    def get_quiz_stats(self, learner_id: int) -> dict:
        """Get aggregate quiz metrics for dashboard/presentation."""
        row = self.db.fetchone(
            """SELECT
                    COUNT(*) AS attempts,
                    AVG(score) AS avg_score,
                    SUM(total_questions) AS total_questions
               FROM quiz_attempts
               WHERE learner_id = ?""",
            (learner_id,),
        )
        if not row:
            return {"attempts": 0, "avgScore": 0.0, "totalQuestions": 0}
        return {
            "attempts": int(row.get("attempts") or 0),
            "avgScore": float(row.get("avg_score") or 0.0),
            "totalQuestions": int(row.get("total_questions") or 0),
        }
