"""
FIA Database Handler - SQLite setup, migrations, and low-level access.
"""

import sqlite3
from pathlib import Path

import config
from utils.logger import get_logger

log = get_logger("database")


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS learners (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    level TEXT DEFAULT 'beginner',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_session TIMESTAMP
);

CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id INTEGER NOT NULL REFERENCES learners(id),
    topic TEXT NOT NULL,
    confidence REAL DEFAULT 0.0,
    times_covered INTEGER DEFAULT 0,
    last_covered TIMESTAMP,
    UNIQUE(learner_id, topic)
);

CREATE TABLE IF NOT EXISTS session_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id INTEGER NOT NULL REFERENCES learners(id),
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    ended_at TIMESTAMP,
    model_used TEXT,
    turns INTEGER DEFAULT 0,
    topics_covered TEXT,
    summary TEXT
);

CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES session_logs(id),
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    user_text TEXT,
    intent TEXT,
    strategy TEXT,
    model_used TEXT,
    response TEXT,
    was_correct INTEGER
);

CREATE TABLE IF NOT EXISTS quiz_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id INTEGER NOT NULL REFERENCES learners(id),
    thread_id INTEGER,
    score REAL DEFAULT 0.0,
    total_questions INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


class Database:
    """SQLite database handler with connection pooling."""

    def __init__(self, db_path: str | Path = config.DB_PATH):
        self.db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None

    def connect(self):
        """Open database connection and ensure schema exists."""
        if self._conn is not None:
            return

        log.info(f"Connecting to database: {self.db_path}")

        # Ensure parent directory exists
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")   # Better concurrency
        self._conn.execute("PRAGMA foreign_keys=ON")

        # Run schema creation
        self._conn.executescript(SCHEMA_SQL)
        self._conn.executescript(
            """
            DROP TABLE IF EXISTS document_chunks;
            DROP TABLE IF EXISTS documents;
            DROP TABLE IF EXISTS session_threads;
            DROP TABLE IF EXISTS topic_threads;
            """
        )
        self._conn.commit()
        log.info("Database initialized")

    @property
    def conn(self) -> sqlite3.Connection:
        """Get the active connection, connecting if needed."""
        if self._conn is None:
            self.connect()
        return self._conn

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """Execute a SQL statement."""
        return self.conn.execute(sql, params)

    def executemany(self, sql: str, params_list: list[tuple]) -> sqlite3.Cursor:
        """Execute a SQL statement with multiple parameter sets."""
        return self.conn.executemany(sql, params_list)

    def commit(self):
        """Commit the current transaction."""
        if self._conn:
            self._conn.commit()

    def fetchone(self, sql: str, params: tuple = ()) -> dict | None:
        """Execute and fetch one result as dict."""
        cursor = self.execute(sql, params)
        row = cursor.fetchone()
        return dict(row) if row else None

    def fetchall(self, sql: str, params: tuple = ()) -> list[dict]:
        """Execute and fetch all results as list of dicts."""
        cursor = self.execute(sql, params)
        return [dict(row) for row in cursor.fetchall()]

    def close(self):
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
            log.info("Database connection closed")


# Singleton instance
_db: Database | None = None


def get_db() -> Database:
    """Get or create the singleton database instance."""
    global _db
    if _db is None:
        _db = Database()
        _db.connect()
    return _db
