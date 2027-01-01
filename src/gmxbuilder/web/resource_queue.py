"""Disk-backed FIFO tickets. Queued operations own no worker or scientific System."""

from __future__ import annotations

import heapq
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

# Only the oldest queued ticket of a project may start, and only after
# the project's running operation has finished. Use the same order in the UI.
_READY = """
    FROM operations q
    WHERE q.status='queued'
      AND NOT EXISTS (SELECT 1 FROM operations r
        WHERE r.task_id=q.task_id AND r.status='running')
      AND NOT EXISTS (SELECT 1 FROM operations p
        WHERE p.task_id=q.task_id AND p.status='queued'
          AND (p.enqueued,p.id)<(q.enqueued,q.id))
"""
_BEFORE = " AND (q.enqueued,q.id)<(?,?)"
_ORDER = " ORDER BY q.enqueued,q.id"


def _estimate(db, active, slots, ahead, key, now):
    if ahead < slots - len(active):
        return 0
    # Bound optional prediction work even on a large anonymous queue.
    if ahead > 128:
        return None
    # Dependencies ahead can become runnable on a future release. Until
    # then, their execution order and the resulting numeric ETA are unknown.
    earlier = db.execute(
        "SELECT COUNT(*) FROM operations q WHERE q.status='queued'" + _BEFORE, key
    ).fetchone()[0]
    if earlier != ahead:
        return None
    durations = {}

    def duration(kind):
        if kind not in durations:
            samples = sorted(
                r[0]
                for r in db.execute(
                    "SELECT finished-started FROM operations WHERE kind=? AND status='completed' "
                    "AND finished>started ORDER BY finished DESC,enqueued,rowid LIMIT 30",
                    (kind,),
                )
            )
            durations[kind] = samples[len(samples) // 2] if len(samples) >= 3 else None
        return durations[kind]

    lanes = [0.0] * max(0, slots - len(active))
    for op in active:
        typical = duration(op["kind"])
        if typical is None or op["started"] is None:
            return None
        remaining = typical - max(0, now - op["started"])
        if remaining <= 0:
            return None
        lanes.append(remaining)
    heapq.heapify(lanes)
    for (kind,) in db.execute("SELECT q.kind " + _READY + _BEFORE + _ORDER, key):
        typical = duration(kind)
        if typical is None:
            return None
        heapq.heapreplace(lanes, lanes[0] + typical)
    return round(lanes[0])


class ResourceQueue:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA auto_vacuum=INCREMENTAL;
                CREATE TABLE IF NOT EXISTS operations (
                    id TEXT PRIMARY KEY, task_id TEXT NOT NULL, digest TEXT NOT NULL,
                    kind TEXT NOT NULL, enqueued REAL NOT NULL, expires REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued', started REAL, finished REAL,
                    unit TEXT, error TEXT, threads INTEGER, progress TEXT
                );
                CREATE INDEX IF NOT EXISTS fifo ON operations(status, enqueued);
                CREATE INDEX IF NOT EXISTS task_status ON operations(task_id, status);
                CREATE INDEX IF NOT EXISTS queued_by_task
                    ON operations(task_id, enqueued, id) WHERE status='queued';
                CREATE INDEX IF NOT EXISTS expiry ON operations(expires, status);
                CREATE INDEX IF NOT EXISTS completed_duration
                    ON operations(kind, finished DESC, enqueued)
                    WHERE status='completed' AND finished>started;
                CREATE UNIQUE INDEX IF NOT EXISTS pending_input
                    ON operations(task_id, digest) WHERE status IN ('queued','running');
            """)
        path.chmod(0o600)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def enqueue(self, task_id, digest, kind, expires, *, operation_id=None, now=None):
        operation_id = operation_id or uuid.uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO operations "
                "(id,task_id,digest,kind,enqueued,expires) VALUES(?,?,?,?,?,?)",
                (operation_id, task_id, digest, kind, now or time.time(), expires),
            )
            return dict(
                db.execute(
                    "SELECT * FROM operations WHERE task_id=? AND digest=? "
                    "AND status IN ('queued','running')",
                    (task_id, digest),
                ).fetchone()
            )

    def get(self, operation_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM operations WHERE id=?", (operation_id,)).fetchone()
            return dict(row) if row else None

    def latest_build(self, task_id):
        """Find an attempt that failed before it could publish its own task state."""
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM operations WHERE task_id=? AND kind IN ('build','upload-pdb') "
                "AND started IS NOT NULL ORDER BY started DESC, rowid DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            return dict(row) if row and row["kind"] == "build" else None

    def update(self, operation_id, *, expected=None, **values):
        allowed = {
            "status",
            "started",
            "finished",
            "unit",
            "error",
            "threads",
            "progress",
            "expires",
        }
        if not values or set(values) - allowed:
            raise ValueError("Invalid queue update")
        if isinstance(values.get("progress"), dict):
            values["progress"] = json.dumps(values["progress"])
        with self.connect() as db:
            fields = ",".join(f"{key}=?" for key in values)
            predicate = "id=?" if expected is None else "id=? AND status=?"
            params = [*values.values(), operation_id]
            if expected is not None:
                params.append(expected)
            return db.execute(f"UPDATE operations SET {fields} WHERE {predicate}", params).rowcount

    def reconcile_deadlines(self, deadlines, now):
        """Refresh stored policy and expire *only* tickets still waiting at update time."""
        with self.connect() as db:
            changed = []
            due = []
            for task_id, expires in db.execute("SELECT DISTINCT task_id, expires FROM operations"):
                deadline = deadlines.get(task_id, (None, 0))[1]
                if not deadline:
                    continue
                if deadline != expires:
                    changed.append((deadline, task_id))
                if deadline <= now:
                    due.append((now, task_id))
            db.executemany("UPDATE operations SET expires=? WHERE task_id=?", changed)
            return db.executemany(
                "UPDATE operations SET status='cancelled',finished=?,"
                "error='Task expired before this operation started.' "
                "WHERE task_id=? AND status='queued'",
                due,
            ).rowcount

    def active(self):
        with self.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM operations WHERE status='running' ORDER BY enqueued,id"
                )
            ]

    def counts(self):
        with self.connect() as db:
            return {
                row[0]: row[1]
                for row in db.execute(
                    "SELECT status,COUNT(*) FROM operations WHERE status IN ('running','queued') "
                    "GROUP BY status"
                )
            }

    def ready(self, limit):
        with self.connect() as db:
            return [
                dict(row)
                for row in db.execute("SELECT q.* " + _READY + _ORDER + " LIMIT ?", (limit,))
            ]

    def next(self):
        rows = self.ready(1)
        return rows[0] if rows else None

    def task_active(self, task_id):
        with self.connect() as db:
            return (
                db.execute(
                    "SELECT 1 FROM operations WHERE task_id=? AND status='running' LIMIT 1",
                    (task_id,),
                ).fetchone()
                is not None
            )

    def pending_task_ids(self):
        with self.connect() as db:
            return {
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT task_id FROM operations WHERE status IN ('queued','running')"
                )
            }

    def snapshot(self, operation_id, *, now=None, pause_reason=None, slots=1):
        now = time.time() if now is None else now
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM operations WHERE id=?", (operation_id,)).fetchone()
            if row is None:
                return None
            waiting = db.execute("SELECT COUNT(*) FROM operations WHERE status='queued'")
            total = waiting.fetchone()[0]
            active = db.execute(
                "SELECT kind,started FROM operations WHERE status='running'"
            ).fetchall()
            running_count = len(active)
            ahead = 0
            estimate = None
            reason = None
            if row["status"] == "queued":
                key = (row["enqueued"], row["id"])
                if row["expires"] <= now:
                    reason = "expired"
                elif db.execute(
                    "SELECT 1 FROM operations WHERE task_id=? AND (status='running' OR "
                    "(status='queued' AND (enqueued,id)<(?,?))) LIMIT 1",
                    (row["task_id"], *key),
                ).fetchone():
                    reason = "dependency"
                else:
                    ahead = db.execute("SELECT COUNT(*) " + _READY + _BEFORE, key).fetchone()[0]
                    if pause_reason:
                        reason = "resources"
                    else:
                        reason = "dispatch" if ahead < slots - running_count else "capacity"
                        estimate = _estimate(db, active, slots, ahead, key, now)
            return {
                "operation_id": row["id"],
                "task_id": row["task_id"],
                "status": row["status"],
                "queue_position": (ahead + 1 if reason not in {"dependency", "expired"} else None)
                if reason
                else 0,
                "wait_reason": reason,
                "queue_length": total,
                "ahead": None if reason in {"dependency", "expired"} else ahead,
                "running": running_count,
                "waited_seconds": max(0, round((row["started"] or now) - row["enqueued"])),
                "estimated_wait_seconds": estimate,
                "expires_at": row["expires"],
                "pause_reason": pause_reason,
                "error": row["error"],
                "progress": json.loads(row["progress"]) if row["progress"] else None,
            }

    def forget_task(self, task_id):
        with self.connect() as db:
            db.execute("DELETE FROM operations WHERE task_id=?", (task_id,))

    def prune(self, now=None):
        with self.connect() as db:
            db.execute(
                "DELETE FROM operations WHERE expires<? AND status NOT IN ('running','queued')",
                (now or time.time(),),
            )
            db.execute("PRAGMA incremental_vacuum(64)")
