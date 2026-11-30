"""Persistent record of predictions and human review labels.

SQLite-backed so that prediction ids issued before a restart can still be
labelled afterwards and confusion-matrix counts stay queryable.  The service
is a single asyncio process, but SQLite access happens inside helper threads
and lifespan shutdown, so every write is serialised with an in-process lock
in addition to SQLite's own transaction guarantees.

Review semantics (revision number supplied with every human label):

* a revision older than the one currently stored is ignored (idempotent);
* the same revision with the same label is a retry and is ignored;
* the same revision with a different label is a conflict;
* a newer revision replaces the stored label.

Only the *latest* review per prediction is retained; confusion matrices count
each prediction once, using that latest label against the prediction label.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)


class ReviewError(RuntimeError):
    """Base class for review submission failures."""

    def __init__(self, code: str, message: str, status_code: int):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class PredictionNotFound(ReviewError):
    def __init__(self, prediction_id: str):
        super().__init__(
            "prediction_not_found",
            f"unknown prediction id {prediction_id!r}; ids only remain valid "
            "for the datastore they were registered in",
            404,
        )


class ReviewConflict(ReviewError):
    def __init__(self, revision: int, stored_label: int, incoming_label: int):
        super().__init__(
            "revision_conflict",
            f"revision {revision} already carries label {stored_label}; "
            f"cannot overwrite it with label {incoming_label} under the same "
            "revision",
            409,
        )
        self.revision = revision
        self.stored_label = stored_label
        self.incoming_label = incoming_label


def new_prediction_id() -> str:
    return "pred_" + uuid.uuid4().hex


class PredictionRegistry:
    """SQLite-backed predictions + latest-review store."""

    def __init__(self, db_path: str | Path):
        self._db_path = str(db_path)
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # check_same_thread=False: the RLock above serialises all access.
        self._conn = sqlite3.connect(
            self._db_path, check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._create_schema()
        logger.info("prediction registry open at %s", self._db_path)

    def _configure(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")

    def _create_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    batch_id      TEXT NOT NULL,
                    adapter       TEXT NOT NULL,
                    weight_version TEXT NOT NULL,
                    label         INTEGER NOT NULL,
                    label_name    TEXT NOT NULL,
                    row_index     INTEGER NOT NULL,
                    external_id   TEXT,
                    created_at    REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    prediction_id TEXT PRIMARY KEY,
                    revision      INTEGER NOT NULL,
                    label         INTEGER NOT NULL,
                    reviewed_at   REAL NOT NULL,
                    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id)
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_adapter_version
                    ON predictions(adapter, weight_version);
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
        logger.info("prediction registry closed")

    # -------------------------------------------------------------- writes

    def register_predictions(self, rows: list[dict]) -> None:
        """Atomically register every row of one successful batch."""
        if not rows:
            return
        payload = [
            (
                row["prediction_id"],
                row["batch_id"],
                row["adapter"],
                row["weight_version"],
                int(row["label"]),
                row["label_name"],
                int(row["index"]),
                row.get("external_id"),
                row["created_at"],
            )
            for row in rows
        ]
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO predictions (
                    prediction_id, batch_id, adapter, weight_version, label,
                    label_name, row_index, external_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )

    def apply_review(
        self, prediction_id: str, revision: int, review_label: int
    ) -> dict:
        """Store a human label under a revision number.

        Returns a status dict describing what happened ("stored" / "ignored").
        Raises :class:`PredictionNotFound` / :class:`ReviewConflict`.
        """
        with self._lock, self._conn:
            prediction = self._conn.execute(
                "SELECT prediction_id, label FROM predictions "
                "WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if prediction is None:
                raise PredictionNotFound(prediction_id)

            stored = self._conn.execute(
                "SELECT revision, label FROM reviews WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()

            if stored is not None:
                if revision < stored["revision"]:
                    # Older revision: the newer human decision wins; ignore.
                    return {
                        "status": "ignored",
                        "reason": "stale_revision",
                        "stored_revision": stored["revision"],
                        "stored_label": stored["label"],
                    }
                if revision == stored["revision"]:
                    if review_label == stored["label"]:
                        # Same revision, same label: retried delivery, ignore.
                        return {
                            "status": "ignored",
                            "reason": "duplicate_retry",
                            "stored_revision": stored["revision"],
                            "stored_label": stored["label"],
                        }
                    raise ReviewConflict(
                        revision, stored["label"], review_label
                    )

            self._conn.execute(
                """
                INSERT INTO reviews (prediction_id, revision, label, reviewed_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(prediction_id) DO UPDATE SET
                    revision = excluded.revision,
                    label = excluded.label,
                    reviewed_at = excluded.reviewed_at
                """,
                (prediction_id, revision, int(review_label), _now()),
            )
            return {"status": "stored", "reason": None}

    # --------------------------------------------------------------- reads

    def get_prediction(self, prediction_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT p.prediction_id, p.batch_id, p.adapter,
                       p.weight_version, p.label, p.label_name, p.row_index,
                       p.external_id, p.created_at,
                       r.revision AS review_revision,
                       r.label AS review_label
                FROM predictions p
                LEFT JOIN reviews r ON r.prediction_id = p.prediction_id
                WHERE p.prediction_id = ?
                """,
                (prediction_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def confusion_matrix(
        self, adapter: str, weight_version: str, n_classes: int
    ) -> dict | None:
        """One-count-per-prediction confusion matrix for one adapter version.

        Rows index the model's predicted label, columns the latest human
        review label.  Returns ``None`` when the adapter/version pair has no
        registered predictions at all.
        """
        with self._lock:
            totals = self._conn.execute(
                "SELECT COUNT(*) AS n FROM predictions "
                "WHERE adapter = ? AND weight_version = ?",
                (adapter, weight_version),
            ).fetchone()["n"]
            if totals == 0:
                return None

            cells = self._conn.execute(
                """
                SELECT p.label AS predicted, r.label AS reviewed,
                       COUNT(*) AS n
                FROM predictions p
                JOIN reviews r ON r.prediction_id = p.prediction_id
                WHERE p.adapter = ? AND p.weight_version = ?
                GROUP BY p.label, r.label
                """,
                (adapter, weight_version),
            ).fetchall()

        matrix = [[0] * n_classes for _ in range(n_classes)]
        reviewed = 0
        for cell in cells:
            predicted, reviewed_label, count = (
                cell["predicted"],
                cell["reviewed"],
                cell["n"],
            )
            if 0 <= predicted < n_classes and 0 <= reviewed_label < n_classes:
                matrix[predicted][reviewed_label] += count
                reviewed += count

        return {
            "adapter": adapter,
            "weight_version": weight_version,
            "matrix": matrix,
            "predictions_total": totals,
            "reviewed_total": reviewed,
            "unreviewed_total": totals - reviewed,
        }


def _now() -> float:
    import time

    return time.time()
