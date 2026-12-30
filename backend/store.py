"""
Database stores for global learning state and per-user personalization state.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Dict, List, Sequence, Tuple
from uuid import uuid4

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


class DatabaseStore:
    """
    Shared database store and schema initialization.
    """

    def __init__(self, database_url: str, db_path: Path | None = None) -> None:
        """
        Initialize the DatabaseStore and create the database schema.

        :param database_url: SQLAlchemy-compatible database connection URL.
        :param db_path: Optional filesystem path used to auto-build a sqlite URL
            and to ensure the parent directory exists before connecting.
        :raises ValueError: If no database URL can be resolved.
        """
        if not database_url and db_path is not None:
            database_url = f"sqlite:///{db_path}"
        if not database_url:
            raise ValueError("DATABASE_URL is required")

        if database_url.startswith("sqlite:///") and db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)

        self.engine: Engine = create_engine(database_url, future=True)
        self.write_lock = Lock()
        self.segment_decay_lambda = self._load_segment_decay_lambda()
        self._init_db()

    def _load_segment_decay_lambda(self) -> float:
        """
        Load the segment decay lambda from the environment.

        Reads the ``SEGMENT_DECAY_LAMBDA`` environment variable and returns it
        as a non-negative float, falling back to ``0.08`` on parse errors.

        :return: The segment decay lambda value.
        """
        raw_value = os.getenv("SEGMENT_DECAY_LAMBDA", "0.08")
        try:
            value = float(raw_value)
            return max(0.0, value)
        except (TypeError, ValueError):
            return 0.08

    def _init_db(self) -> None:
        """
        Execute the DDL statements that create all required tables if they do
        not already exist.
        """
        schema_statements = [
            """
            CREATE TABLE IF NOT EXISTS global_feedback_events (
                id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                true_category TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS global_conversion_affinity (
                category TEXT PRIMARY KEY,
                score REAL NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS global_model_registry (
                model_version TEXT PRIMARY KEY,
                artifact_uri TEXT NOT NULL,
                trained_at TEXT NOT NULL,
                metrics_json TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS user_search_events (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                query TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                probabilities_json TEXT NOT NULL,
                intent_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS user_feedback_events (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                query TEXT NOT NULL,
                true_category TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS user_category_totals (
                user_id TEXT NOT NULL,
                category TEXT NOT NULL,
                score REAL NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, category)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS user_tag_totals (
                user_id TEXT NOT NULL,
                tag TEXT NOT NULL,
                category TEXT NOT NULL,
                score REAL NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, tag, category)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS user_embedding (
                user_id TEXT PRIMARY KEY,
                vector_json TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS user_conversion_affinity (
                user_id TEXT NOT NULL,
                category TEXT NOT NULL,
                score REAL NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, category)
            )
            """,
            # /history reads one user's newest searches and looks up the
            # latest feedback for each query.
            """
            CREATE INDEX IF NOT EXISTS ix_user_search_events_user_created
            ON user_search_events (user_id, created_at)
            """,
            """
            CREATE INDEX IF NOT EXISTS ix_user_feedback_events_user_query
            ON user_feedback_events (user_id, query, created_at)
            """,
        ]

        with self.engine.begin() as connection:
            for statement in schema_statements:
                connection.execute(text(statement))


class UserEventStore:
    """
    Store for private, per-user history and personalization state.
    """

    def __init__(self, db: DatabaseStore) -> None:
        """
        Initialize the UserEventStore.

        :param db: Shared :class:`DatabaseStore` providing the engine and write lock.
        """
        self.db = db

    def _now(self) -> str:
        """
        Return the current UTC timestamp as an ISO-8601 string.

        :return: Current UTC time in ISO-8601 format.
        """
        return datetime.now(timezone.utc).isoformat()

    def _decay_factor(self, updated_at: str, now: str) -> float:
        """
        Return the weight left on a segment score last written at ``updated_at``.

        :param updated_at: ISO-8601 timestamp the stored score refers to.
        :param now: ISO-8601 timestamp to decay to.
        :return: ``exp(-SEGMENT_DECAY_LAMBDA * age_in_days)``, or ``1.0`` when
            the stored timestamp is unusable.
        """
        try:
            then = datetime.fromisoformat(updated_at)
            if then.tzinfo is None:
                then = then.replace(tzinfo=timezone.utc)
            age = datetime.fromisoformat(now) - then
        except (TypeError, ValueError):
            return 1.0
        age_days = max(0.0, age.total_seconds() / 86400.0)
        return math.exp(-self.db.segment_decay_lambda * age_days)

    def record_search(
        self,
        user_id: str,
        query: str,
        predicted_category: str,
        probabilities: Dict[str, float],
        intent_probabilities: Dict[str, float],
        tag_updates: Sequence[Tuple[str, str, float]],
    ) -> None:
        """
        Persist a search event and update the user's category and tag aggregates.

        :param user_id: Identifier of the user who submitted the query.
        :param query: The raw search query string.
        :param predicted_category: The top-predicted taxonomy category.
        :param probabilities: Full probability distribution over all categories.
        :param intent_probabilities: Predicted intent probability distribution.
        :param tag_updates: Sequence of ``(tag, category, weight)`` tuples to
            accumulate into ``user_tag_totals``.
        """
        timestamp = self._now()

        with self.db.write_lock:
            with self.db.engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO user_search_events (
                            id, user_id, query, predicted_category, probabilities_json, intent_json, created_at
                        )
                        VALUES (
                            :id, :user_id, :query, :predicted_category, :probabilities_json, :intent_json, :created_at
                        )
                        """
                    ),
                    {
                        "id": str(uuid4()),
                        "user_id": user_id,
                        "query": query,
                        "predicted_category": predicted_category,
                        "probabilities_json": json.dumps(probabilities),
                        "intent_json": json.dumps(intent_probabilities),
                        "created_at": timestamp,
                    },
                )

                # Every search touches every category, so the old scores have
                # to be decayed here: once updated_at moves, their age is lost.
                stored = connection.execute(
                    text(
                        "SELECT category, updated_at FROM user_category_totals WHERE user_id = :user_id"),
                    {"user_id": user_id},
                ).mappings().all()
                decay = {row["category"]: self._decay_factor(row["updated_at"], timestamp)
                         for row in stored}
                if probabilities:
                    connection.execute(
                        text(
                            """
                            INSERT INTO user_category_totals (user_id, category, score, updated_at)
                            VALUES (:user_id, :category, :score, :updated_at)
                            ON CONFLICT(user_id, category) DO UPDATE SET
                                score = user_category_totals.score * :decay + excluded.score,
                                updated_at = excluded.updated_at
                            """
                        ),
                        [
                            {
                                "user_id": user_id,
                                "category": category,
                                "score": float(score),
                                "decay": decay.get(category, 1.0),
                                "updated_at": timestamp,
                            }
                            for category, score in probabilities.items()
                        ],
                    )

                if tag_updates:
                    connection.execute(
                        text(
                            """
                            INSERT INTO user_tag_totals (user_id, tag, category, score)
                            VALUES (:user_id, :tag, :category, :score)
                            ON CONFLICT(user_id, tag, category) DO UPDATE SET
                                score = user_tag_totals.score + excluded.score
                            """
                        ),
                        [
                            {
                                "user_id": user_id,
                                "tag": tag,
                                "category": category,
                                "score": float(weight),
                            }
                            for tag, category, weight in tag_updates
                        ],
                    )

    def record_feedback(self, user_id: str, query: str, true_category: str, confidence: float) -> None:
        """
        Persist an explicit feedback event for a user query.

        :param user_id: Identifier of the user providing feedback.
        :param query: The search query that received feedback.
        :param true_category: The category selected by the user.
        :param confidence: Confidence weight supplied with the feedback (0.1–2.0).
        """
        with self.db.write_lock:
            with self.db.engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO user_feedback_events (id, user_id, query, true_category, confidence, created_at)
                        VALUES (:id, :user_id, :query, :true_category, :confidence, :created_at)
                        """
                    ),
                    {
                        "id": str(uuid4()),
                        "user_id": user_id,
                        "query": query,
                        "true_category": true_category,
                        "confidence": float(confidence),
                        "created_at": self._now(),
                    },
                )

    def clear_all(self, user_id: str) -> None:
        """
        Delete all per-user rows from every user-scoped table.

        Global tables are not affected.

        :param user_id: Identifier of the user whose data should be removed.
        """
        with self.db.write_lock:
            with self.db.engine.begin() as connection:
                connection.execute(text(
                    "DELETE FROM user_feedback_events WHERE user_id = :user_id"), {"user_id": user_id})
                connection.execute(text(
                    "DELETE FROM user_search_events WHERE user_id = :user_id"), {"user_id": user_id})
                connection.execute(text(
                    "DELETE FROM user_category_totals WHERE user_id = :user_id"), {"user_id": user_id})
                connection.execute(text("DELETE FROM user_tag_totals WHERE user_id = :user_id"), {
                                   "user_id": user_id})
                connection.execute(text("DELETE FROM user_embedding WHERE user_id = :user_id"), {
                                   "user_id": user_id})
                connection.execute(text(
                    "DELETE FROM user_conversion_affinity WHERE user_id = :user_id"), {"user_id": user_id})

    def increment_conversion_affinity(self, user_id: str, category: str, amount: float) -> None:
        """
        Add to the conversion-affinity score for a user and category.

        Non-positive increments are silently ignored.

        :param user_id: Identifier of the user.
        :param category: The taxonomy category receiving the affinity increment.
        :param amount: Amount to add to the current score.
        """
        increment = max(0.0, float(amount))
        if increment <= 0.0:
            return

        with self.db.write_lock:
            with self.db.engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO user_conversion_affinity (user_id, category, score, updated_at)
                        VALUES (:user_id, :category, :score, :updated_at)
                        ON CONFLICT(user_id, category) DO UPDATE SET
                            score = user_conversion_affinity.score + excluded.score,
                            updated_at = excluded.updated_at
                        """
                    ),
                    {
                        "user_id": user_id,
                        "category": category,
                        "score": increment,
                        "updated_at": self._now(),
                    },
                )

    def get_conversion_affinity(self, user_id: str, categories: Sequence[str]) -> Dict[str, float]:
        """
        Retrieve the conversion-affinity scores for a user across the requested categories.

        Categories with no stored score are returned as ``0.0``.

        :param user_id: Identifier of the user.
        :param categories: Ordered sequence of category keys to query.
        :return: A dictionary mapping each requested category to its affinity score.
        """
        requested = [str(category) for category in categories]
        if not requested:
            return {}

        with self.db.engine.begin() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT category, score
                    FROM user_conversion_affinity
                    WHERE user_id = :user_id
                    """
                ),
                {"user_id": user_id},
            ).mappings().all()

        loaded = {str(row["category"]): max(
            0.0, float(row["score"])) for row in rows}
        return {category: loaded.get(category, 0.0) for category in requested}

    def get_user_embedding(self, user_id: str, dimensions: int) -> List[float]:
        """
        Load the persisted user embedding vector, padding or truncating as needed.

        Returns an all-zeros vector if no embedding has been stored yet.

        :param user_id: Identifier of the user.
        :param dimensions: Expected length of the returned vector.
        :return: A list of floats of length ``dimensions``.
        """
        safe_dimensions = max(1, int(dimensions))

        with self.db.engine.begin() as connection:
            row = connection.execute(
                text(
                    """
                    SELECT vector_json
                    FROM user_embedding
                    WHERE user_id = :user_id
                    """
                ),
                {"user_id": user_id},
            ).mappings().first()

        if row is None:
            return [0.0] * safe_dimensions

        try:
            vector = json.loads(row["vector_json"])
            if not isinstance(vector, list):
                return [0.0] * safe_dimensions
            normalized = [float(value) for value in vector[:safe_dimensions]]
            if len(normalized) < safe_dimensions:
                normalized.extend([0.0] * (safe_dimensions - len(normalized)))
            return normalized
        except (TypeError, ValueError, json.JSONDecodeError):
            return [0.0] * safe_dimensions

    def set_user_embedding(self, user_id: str, vector: Sequence[float]) -> None:
        """
        Persist (upsert) the user embedding vector.

        :param user_id: Identifier of the user.
        :param vector: The embedding vector to store.
        """
        serialized = json.dumps([float(value) for value in vector])

        with self.db.write_lock:
            with self.db.engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO user_embedding (user_id, vector_json)
                        VALUES (:user_id, :vector_json)
                        ON CONFLICT(user_id) DO UPDATE SET vector_json = excluded.vector_json
                        """
                    ),
                    {
                        "user_id": user_id,
                        "vector_json": serialized,
                    },
                )

    def get_top_segments(self, user_id: str, limit: int = 6) -> List[Dict[str, float]]:
        """
        Return the user's top audience segments with time-decayed scores.

        Scores are weighted by an exponential decay keyed to the age of the
        last update, using the configured ``SEGMENT_DECAY_LAMBDA``.

        :param user_id: Identifier of the user.
        :param limit: Maximum number of segments to return.
        :return: A list of dicts with ``category``, ``score``, and ``probability`` keys.
        """
        with self.db.engine.begin() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT category, score, updated_at
                    FROM user_category_totals
                    WHERE user_id = :user_id
                    """
                ),
                {"user_id": user_id},
            ).mappings().all()

        now = self._now()
        decayed_rows = [
            {
                "category": row["category"],
                "adjusted_score": float(row["score"]) * self._decay_factor(row["updated_at"], now),
            }
            for row in rows
        ]
        decayed_rows.sort(key=lambda item: item["adjusted_score"], reverse=True)
        decayed_rows = decayed_rows[:limit]

        total = sum(item["adjusted_score"] for item in decayed_rows) or 1.0
        return [
            {
                "category": item["category"],
                "score": float(item["adjusted_score"]),
                "probability": float(item["adjusted_score"] / total),
            }
            for item in decayed_rows
        ]

    def get_cloud_words(self, user_id: str, limit: int = 180) -> List[Dict[str, float]]:
        """
        Return the top weighted tags for the user's word cloud.

        :param user_id: Identifier of the user.
        :param limit: Maximum number of tag entries to return.
        :return: A list of dicts with ``tag``, ``category``, and ``weight`` keys.
        """
        with self.db.engine.begin() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT tag, category, score
                    FROM user_tag_totals
                    WHERE user_id = :user_id
                    ORDER BY score DESC
                    LIMIT :limit
                    """
                ),
                {"user_id": user_id, "limit": limit},
            ).mappings().all()

        return [
            {
                "tag": row["tag"],
                "category": row["category"],
                "weight": float(row["score"]),
            }
            for row in rows
        ]

    def get_recent_searches(self, user_id: str, limit: int = 20) -> List[Dict[str, object]]:
        """
        Return the user's most recent search events, joined with any feedback.

        :param user_id: Identifier of the user.
        :param limit: Maximum number of search events to return (capped at 200).
        :return: A list of dicts containing event details, top categories, top
            intents, and optional feedback information.
        """
        safe_limit = max(1, min(limit, 200))

        with self.db.engine.begin() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT
                        se.id,
                        se.query,
                        se.predicted_category,
                        se.probabilities_json,
                        se.intent_json,
                        se.created_at,
                        fe.true_category AS feedback_category,
                        fe.confidence AS feedback_confidence,
                        fe.created_at AS feedback_created_at
                    FROM (
                        SELECT *
                        FROM user_search_events
                        WHERE user_id = :user_id
                        ORDER BY created_at DESC
                        LIMIT :limit
                    ) se
                    LEFT JOIN user_feedback_events fe
                        ON fe.id = (
                            SELECT f.id
                            FROM user_feedback_events f
                            WHERE f.user_id = se.user_id
                              AND f.query = se.query
                            ORDER BY f.created_at DESC
                            LIMIT 1
                        )
                    ORDER BY se.created_at DESC
                    """
                ),
                {"user_id": user_id, "limit": safe_limit},
            ).mappings().all()

        output: List[Dict[str, object]] = []
        for row in rows:
            probabilities = json.loads(row["probabilities_json"])
            intent_probabilities = json.loads(row["intent_json"] or "{}")
            ranked = sorted(probabilities.items(),
                            key=lambda item: item[1], reverse=True)
            ranked_intents = sorted(
                intent_probabilities.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            output.append(
                {
                    "id": str(row["id"]),
                    "query": row["query"],
                    "predicted_category": row["predicted_category"],
                    "created_at": row["created_at"],
                    "top_intents": [
                        {"intent": intent, "probability": float(probability)}
                        for intent, probability in ranked_intents[:3]
                    ],
                    "top_categories": [
                        {"category": category,
                            "probability": float(probability)}
                        for category, probability in ranked[:3]
                    ],
                    "feedback": {
                        "category": row["feedback_category"],
                        "confidence": float(row["feedback_confidence"]) if row["feedback_confidence"] is not None else None,
                        "created_at": row["feedback_created_at"],
                    }
                    if row["feedback_category"]
                    else None,
                }
            )

        return output


class GlobalLearningStore:
    """
    Store for hidden global learning state shared across all users.
    """

    def __init__(self, db: DatabaseStore) -> None:
        """
        Initialize the GlobalLearningStore.

        :param db: Shared :class:`DatabaseStore` providing the engine and write lock.
        """
        self.db = db

    def _now(self) -> str:
        """
        Return the current UTC timestamp as an ISO-8601 string.

        :return: Current UTC time in ISO-8601 format.
        """
        return datetime.now(timezone.utc).isoformat()

    def record_feedback(self, query: str, true_category: str, confidence: float) -> None:
        """
        Persist a feedback event in the global feedback log.

        :param query: The search query that received feedback.
        :param true_category: The confirmed correct taxonomy category.
        :param confidence: Confidence weight of the feedback signal.
        """
        with self.db.write_lock:
            with self.db.engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO global_feedback_events (id, query, true_category, confidence, created_at)
                        VALUES (:id, :query, :true_category, :confidence, :created_at)
                        """
                    ),
                    {
                        "id": str(uuid4()),
                        "query": query,
                        "true_category": true_category,
                        "confidence": float(confidence),
                        "created_at": self._now(),
                    },
                )

    def increment_conversion_affinity(self, category: str, amount: float) -> None:
        """
        Add to the global conversion-affinity score for a category.

        Non-positive increments are silently ignored.

        :param category: The taxonomy category receiving the affinity increment.
        :param amount: Amount to add to the stored score.
        """
        increment = max(0.0, float(amount))
        if increment <= 0.0:
            return

        with self.db.write_lock:
            with self.db.engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO global_conversion_affinity (category, score, updated_at)
                        VALUES (:category, :score, :updated_at)
                        ON CONFLICT(category) DO UPDATE SET
                            score = global_conversion_affinity.score + excluded.score,
                            updated_at = excluded.updated_at
                        """
                    ),
                    {
                        "category": category,
                        "score": increment,
                        "updated_at": self._now(),
                    },
                )

    def get_conversion_affinity(self, categories: Sequence[str]) -> Dict[str, float]:
        """
        Retrieve the global conversion-affinity scores for the requested categories.

        Categories with no stored score are returned as ``0.0``.

        :param categories: Ordered sequence of category keys to query.
        :return: A dictionary mapping each requested category to its affinity score.
        """
        requested = [str(category) for category in categories]
        if not requested:
            return {}

        with self.db.engine.begin() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT category, score
                    FROM global_conversion_affinity
                    """
                )
            ).mappings().all()

        loaded = {str(row["category"]): max(
            0.0, float(row["score"])) for row in rows}
        return {category: loaded.get(category, 0.0) for category in requested}

    def get_feedback_examples(self) -> List[Tuple[str, str, float]]:
        """
        Retrieve all stored global feedback examples.

        :return: A list of ``(query, true_category, confidence)`` tuples.
        """
        with self.db.engine.begin() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT query, true_category, confidence
                    FROM global_feedback_events
                    ORDER BY created_at ASC
                    """
                )
            ).mappings().all()

        return [(row["query"], row["true_category"], float(row["confidence"])) for row in rows]
