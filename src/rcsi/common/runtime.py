"""Pipeline run context: run IDs, structured logging and task-level run tracking.

Every task execution is recorded in ``monitoring.pipeline_runs`` (one row per task)
so the app's Monitoring page shows *actual* recorded executions.
"""
from __future__ import annotations

import logging
import os
import time
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from .config import Config
from .storage import TableStore

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=os.environ.get("RCSI_LOG_LEVEL", "INFO"), format=LOG_FORMAT)
    return logging.getLogger(name)


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def new_run_id(prefix: str = "run") -> str:
    # Databricks job runs pass their own run id through RCSI_RUN_ID / job parameters.
    return os.environ.get("RCSI_RUN_ID") or f"{prefix}-{utcnow():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"


@dataclass
class TaskResult:
    rows_in: int = 0
    rows_out: int = 0
    message: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class RunContext:
    cfg: Config
    store: TableStore
    run_id: str
    job_name: str = "adhoc"

    @property
    def log(self) -> logging.Logger:
        return get_logger(f"rcsi.{self.job_name}")

    @contextmanager
    def task(self, task_name: str):
        """Context manager that times a task and records it in monitoring.pipeline_runs."""
        result = TaskResult()
        start = utcnow()
        t0 = time.perf_counter()
        status, error = "SUCCEEDED", ""
        self.log.info("[%s] task=%s started", self.run_id, task_name)
        try:
            yield result
        except Exception as exc:  # recorded, then re-raised so the orchestrator sees failure
            status = "FAILED"
            error = f"{type(exc).__name__}: {exc}"
            self.log.error("[%s] task=%s failed: %s\n%s", self.run_id, task_name, error,
                           traceback.format_exc())
            raise
        finally:
            duration = time.perf_counter() - t0
            row = pd.DataFrame([{
                "run_id": self.run_id, "job_name": self.job_name, "task_name": task_name,
                "environment": self.cfg.environment, "status": status,
                "started_at": start, "ended_at": utcnow(), "duration_seconds": round(duration, 3),
                "rows_in": int(result.rows_in), "rows_out": int(result.rows_out),
                "message": (result.message or "")[:1000], "error": error[:2000],
            }])
            try:
                self.store.write(row, "monitoring", "pipeline_runs", mode="append")
            except Exception as log_exc:  # never mask the real failure
                self.log.warning("Could not record pipeline run: %s", log_exc)
            self.log.info("[%s] task=%s %s in %.2fs (in=%s out=%s) %s", self.run_id, task_name,
                          status, duration, result.rows_in, result.rows_out, result.message)
