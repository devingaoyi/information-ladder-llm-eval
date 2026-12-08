"""Thread-safe immutable append-only JSONL audit logger with checkpoint/resume support."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import GLOBAL_REDACTOR, OUTPUTS_DIR

TERMINAL_UNIT_STATUSES = {
    "OK",
    "PREREQUISITE_FAILURE",
    "TRUNCATION_ERROR",
    "SKIPPED",
    "EVAL_OK",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def new_experiment_id(prefix: str = "EXP") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:8]
    return f"{prefix}_{ts}_{short}"


class AuditLogger:
    """Thread-safe append-only JSONL writer with secret redaction and resume index."""

    def __init__(self, batch_id: str, output_dir: Path = OUTPUTS_DIR) -> None:
        self.batch_id = batch_id
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / f"{batch_id}_raw_runs.jsonl"
        self._lock = threading.Lock()

    def append_record(self, record: dict[str, Any]) -> str:
        """Scrub secrets and atomically append a single immutable JSON line."""
        record = dict(record)
        record.setdefault("experiment_id", new_experiment_id())
        record.setdefault("timestamp", utc_now_iso())
        record.setdefault("batch_id", self.batch_id)

        sanitized = GLOBAL_REDACTOR.redact_obj(record)
        line = json.dumps(sanitized, ensure_ascii=False)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
        return str(record["experiment_id"])

    def load_completed_units(self) -> dict[str, dict[str, Any]]:
        """Rebuild checkpoint index of completed unit_key -> latest terminal record.

        Transient ERROR records (and EVAL SKIPPED records caused by parent ERROR) are
        deliberately excluded so restarting resumes and retries them cleanly.
        """
        completed: dict[str, dict[str, Any]] = {}
        for rec in self.read_records(self.log_path):
            uk = rec.get("unit_key")
            st = rec.get("status")
            if not uk:
                continue
            if st == "RETRY_REQUESTED":
                completed.pop(str(uk), None)
                continue
            if st == "SKIPPED" and "ERROR" in str(rec.get("skip_reason") or ""):
                continue
            if st in TERMINAL_UNIT_STATUSES:
                completed[str(uk)] = rec
        return completed

    def all_records(self) -> list[dict[str, Any]]:
        return self.read_records(self.log_path)

    @staticmethod
    def read_records(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    records.append(json.loads(s))
        return records
