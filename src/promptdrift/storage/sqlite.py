"""Local SQLite storage for runs, captures, and scenarios."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from promptdrift.errors import ConfigError, PromptDriftError
from promptdrift.models import RegressionReport
from promptdrift.models.capture import Interaction


def _get_db(path: Path | None = None) -> sqlite3.Connection:
    db_path = path or (Path.home() / ".promptdrift" / "promptdrift.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    _migrate_db(conn)
    return conn


def _migrate_db(db: sqlite3.Connection) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            created_at TEXT,
            provider TEXT,
            model TEXT,
            report_json TEXT
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS interactions (
            id TEXT PRIMARY KEY,
            timestamp TEXT,
            provider TEXT,
            model TEXT,
            prompt TEXT,
            system_prompt TEXT,
            input TEXT,
            variables_json TEXT,
            output TEXT,
            latency_ms REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            estimated_cost_usd REAL,
            tags_json TEXT,
            source TEXT
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS scenarios (
            id TEXT PRIMARY KEY,
            prompt TEXT,
            input TEXT,
            variables_json TEXT,
            category TEXT,
            tags_json TEXT,
            source TEXT,
            status TEXT,
            assertions_json TEXT,
            thresholds_json TEXT,
            created_at TEXT
        )
    """)
    db.commit()


def record_report(
    report: RegressionReport,
    path: Path | None = None,
    *,
    store_raw_output: bool = False,
    retention_limit: int = 1000,
) -> None:
    """Persist local history with configurable retention.

    Raw prompts and outputs are suppressed by default.
    Older records are pruned atomically after inserting a new run.
    """

    if retention_limit < 1:
        raise ValueError("retention_limit must be at least 1")

    try:
        stored = report.model_copy(deep=True)

        if not store_raw_output:
            for test in stored.tests:
                test.input = "[suppressed]"
                test.output = "[suppressed]"

                for turn in test.turns:
                    turn.output = "[suppressed]"
                    for evaluation in turn.evaluations:
                        evaluation.expected = None
                        evaluation.actual = None
                        evaluation.reason = (
                            "Passed." if evaluation.passed else "Contract not satisfied."
                        )

                for evaluation in test.evaluations:
                    evaluation.expected = None
                    evaluation.actual = None
                    evaluation.reason = (
                        "Passed." if evaluation.passed else "Contract not satisfied."
                    )

        # Insertion and retention pruning share one transaction.
        with _get_db(path) as db:
            db.execute(
                """
                INSERT INTO runs
                VALUES (?, ?, ?, ?)
                """,
                (
                    report.generated_at.isoformat(),
                    report.provider,
                    report.model,
                    stored.model_dump_json(),
                ),
            )

            # Retain only the latest N inserted records.
            db.execute(
                """
                DELETE FROM runs
                WHERE rowid NOT IN (
                    SELECT rowid
                    FROM runs
                    ORDER BY rowid DESC
                    LIMIT ?
                )
                """,
                (retention_limit,),
            )

    except sqlite3.OperationalError as exc:
        message = str(exc).lower()

        if "locked" in message or "busy" in message:
            raise PromptDriftError(
                "SQLite history database is locked. Close other PromptDrift processes and retry."
            ) from exc

        # Preserve existing behavior for unrelated storage failures.
        return

    except sqlite3.DatabaseError as exc:
        message = str(exc).lower()

        if "malformed" in message or "corrupt" in message or "not a database" in message:
            raise PromptDriftError(
                "SQLite history database appears corrupted. "
                "Back up the database, then rename or remove it "
                "before rerunning PromptDrift."
            ) from exc

        return

    except OSError:
        # Preserve backward compatibility with existing tests.
        return


def record_interaction(interaction: Interaction, path: Path | None = None) -> None:
    """Persist a captured interaction."""
    try:
        with _get_db(path) as db:
            db.execute(
                """
                INSERT OR REPLACE INTO interactions (
                    id, timestamp, provider, model, prompt, system_prompt, input,
                    variables_json, output, latency_ms, input_tokens, output_tokens,
                    estimated_cost_usd, tags_json, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    interaction.id,
                    interaction.timestamp.isoformat(),
                    interaction.provider,
                    interaction.model,
                    interaction.prompt,
                    interaction.system_prompt,
                    interaction.input,
                    json.dumps(interaction.variables),
                    interaction.output,
                    interaction.latency_ms,
                    interaction.input_tokens,
                    interaction.output_tokens,
                    interaction.estimated_cost_usd,
                    json.dumps(interaction.tags),
                    interaction.source,
                ),
            )
    except (sqlite3.Error, OSError):
        pass


def get_interactions(
    limit: int = 1000,
    path: Path | None = None,
    *,
    strict: bool = False,
) -> list[Interaction]:
    """Retrieve captured interactions, optionally rejecting incomplete history."""
    try:
        with _get_db(path) as db:
            cursor = db.execute(
                """
                SELECT id, timestamp, provider, model, prompt, system_prompt, input,
                       variables_json, output, latency_ms, input_tokens, output_tokens,
                       estimated_cost_usd, tags_json, source
                FROM interactions ORDER BY timestamp DESC LIMIT ?
                """,
                (limit,),
            )
            interactions = []
            for row in cursor.fetchall():
                observation_id = row[0] if isinstance(row[0], str) and row[0] else "<unknown>"
                if strict:
                    required_fields = {
                        "id": row[0],
                        "timestamp": row[1],
                        "provider": row[2],
                        "model": row[3],
                        "prompt": row[4],
                        "source": row[14],
                    }
                    missing_fields = [
                        field
                        for field, value in required_fields.items()
                        if not isinstance(value, str) or not value.strip()
                    ]
                    if missing_fields:
                        raise ConfigError(
                            f"Historical observation '{observation_id}' is missing required "
                            f"metadata: {', '.join(missing_fields)}. Repair or recapture this "
                            "interaction before learning scenarios."
                        )

                try:
                    variables = json.loads(row[7]) if row[7] else {}
                except (ValueError, TypeError) as exc:
                    if strict:
                        raise ConfigError(
                            f"Historical observation '{observation_id}' has invalid variables "
                            "JSON. Repair or recapture this interaction before learning scenarios."
                        ) from exc
                    raise

                try:
                    tags = json.loads(row[13]) if row[13] else []
                except (ValueError, TypeError) as exc:
                    if strict:
                        raise ConfigError(
                            f"Historical observation '{observation_id}' has invalid tags JSON. "
                            "Repair or recapture this interaction before learning scenarios."
                        ) from exc
                    raise

                try:
                    timestamp = datetime.fromisoformat(row[1]) if row[1] else datetime.now(UTC)
                except (ValueError, TypeError) as exc:
                    if strict:
                        raise ConfigError(
                            f"Historical observation '{observation_id}' has an invalid timestamp. "
                            "Repair or recapture this interaction before learning scenarios."
                        ) from exc
                    raise

                if strict and timestamp.utcoffset() is None:
                    raise ConfigError(
                        f"Historical observation '{observation_id}' has a timestamp without a "
                        "timezone. Repair or recapture this interaction before learning scenarios."
                    )

                try:
                    interaction = Interaction(
                        id=row[0],
                        timestamp=timestamp,
                        provider=row[2],
                        model=row[3],
                        prompt=row[4],
                        system_prompt=row[5],
                        input=row[6],
                        variables=variables,
                        output=row[8],
                        latency_ms=row[9] or 0.0,
                        input_tokens=row[10],
                        output_tokens=row[11],
                        estimated_cost_usd=row[12],
                        tags=tags,
                        source=row[14] or "capture",
                    )
                except ValidationError as exc:
                    if strict:
                        invalid_fields = sorted(
                            {
                                ".".join(str(part) for part in error["loc"])
                                for error in exc.errors(include_input=False)
                            }
                        )
                        raise ConfigError(
                            f"Historical observation '{observation_id}' is malformed or "
                            f"unsupported (invalid fields: {', '.join(invalid_fields)}). Repair "
                            "or recapture this interaction before learning scenarios."
                        ) from exc
                    raise

                interactions.append(interaction)
            return interactions
    except ConfigError:
        raise
    except (sqlite3.Error, OSError) as exc:
        if strict:
            raise ConfigError(
                "Historical observations could not be read from local SQLite storage. "
                "Check that the capture database is accessible and its schema is valid."
            ) from exc
        return []


def purge_storage(path: Path | None = None) -> bool:
    """Clear all local SQLite storage (interactions, runs, scenarios)."""
    try:
        with _get_db(path) as db:
            db.execute("DELETE FROM interactions")
            db.execute("DELETE FROM runs")
            db.execute("DELETE FROM scenarios")
            db.commit()
        return True
    except (sqlite3.Error, OSError):
        return False


def count_interactions(path: Path | None = None) -> int:
    """Return the number of captured interactions."""
    try:
        with _get_db(path) as db:
            row = db.execute("SELECT COUNT(*) FROM interactions").fetchone()
            return row[0] if row else 0
    except (sqlite3.Error, OSError):
        return 0


def purge_oldest_interactions(count: int, path: Path | None = None) -> int:
    """Delete the *count* oldest interactions (rolling retention).

    Returns the number of rows actually deleted.
    """
    if count <= 0:
        return 0
    try:
        with _get_db(path) as db:
            db.execute(
                """
                DELETE FROM interactions WHERE id IN (
                    SELECT id FROM interactions ORDER BY timestamp ASC LIMIT ?
                )
                """,
                (count,),
            )
            db.commit()
            return count
    except (sqlite3.Error, OSError):
        return 0


def purge_old_interactions(days: int, path: Path | None = None) -> int:
    """Delete interactions older than *days* days.

    Returns the number of rows deleted.
    """
    if days <= 0:
        return 0
    try:
        cutoff = datetime.now(UTC).isoformat()
        # Compute cutoff by subtracting days
        from datetime import timedelta

        cutoff_dt = datetime.now(UTC) - timedelta(days=days)
        cutoff = cutoff_dt.isoformat()
        with _get_db(path) as db:
            cursor = db.execute(
                "DELETE FROM interactions WHERE timestamp < ?",
                (cutoff,),
            )
            db.commit()
            return cursor.rowcount
    except (sqlite3.Error, OSError):
        return 0
