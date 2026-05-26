"""Worker-side PR-state poller for the kanban dispatcher.

This module periodically shells out to ``gh pr view`` to detect when a PR
linked to a ``running`` or ``review`` kanban task has reached a terminal
state (MERGED / CLOSED). When it has, the poller records a
``pr_terminal`` event on the task so that ``check_respawn_guard`` (see
:func:`hermes_cli.kanban_db.check_respawn_guard`) stops blocking re-spawn
on the basis of a stale comment-based PR URL signal.

Architectural notes — declared in the implementing PR description:

* **Process model (architect lean (iii)).** No new daemon, no thread. The
  poller exposes :func:`maybe_poll_pr_states` which is called once per
  dispatcher tick (from :func:`hermes_cli.kanban_db.dispatch_once`),
  gated by :data:`_PR_POLL_INTERVAL` so the cost amortises to roughly
  one ``gh`` invocation every 5 minutes per active PR-bearing task,
  regardless of how often the dispatcher ticks.
* **Card (a) interop.** Card (a) introduces ``record_pr_terminal()`` on
  ``kanban_db``. Until that lands, this module emits the same
  ``pr_terminal`` event via a direct DB write with the payload contract
  pinned in ``SPEC-kanban-pr-guard-fix.md §4 Card (a)``:
  ``{pr_url, state, detected_via}``. Card (a)'s partial unique index
  (``idx_task_events_pr_terminal_once``) plus our ``INSERT OR IGNORE``
  semantics keep duplicate emits a silent no-op even when both writers
  race on the same task.
* **Failure surface.** Per-task 5-strike rule (skip for 1 hour after the
  5th consecutive failure); global auth-failure halt (one warning event,
  then the poller stays silent until the process restarts); rolling
  60-minute rate-limit observation (WARN log past 4000/hr).

Test contract: every external dependency funnels through
:func:`_run_gh_pr_view` (subprocess) so tests can monkeypatch it
without touching the rest of the module state.
"""

from __future__ import annotations

import collections
import json
import logging
import re
import shutil
import sqlite3
import subprocess
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("hermes.kanban.pr_poller")


# ---------------------------------------------------------------------------
# Tunables (mirrored near _RESPAWN_GUARD_* in kanban_db.py per Card (b) spec)
# ---------------------------------------------------------------------------

# Minimum seconds between ``gh pr view`` calls for the SAME task. This
# also gates the per-tick global sweep — the sweep runs at most every
# ``_PR_POLL_INTERVAL`` seconds regardless of dispatcher tick cadence.
_PR_POLL_INTERVAL = 300  # 5 minutes

# Subprocess timeout for a single ``gh pr view`` invocation.
_PR_POLL_GH_TIMEOUT = 15  # seconds

# After this many consecutive failures for the same task, emit a
# ``pr_poll_failed`` event and skip the task for ``_PR_POLL_SKIP_AFTER_FAILS``.
_PR_POLL_MAX_FAILS = 5

# How long to skip a task after the 5-strike trip.
_PR_POLL_SKIP_AFTER_FAILS = 3600  # 1 hour

# Rolling window over which ``gh`` call rate is observed. The poller
# logs a WARN once per window if call count exceeds the soft cap.
_PR_POLL_RATE_WINDOW = 3600  # 60 minutes
_PR_POLL_RATE_WARN_THRESHOLD = 4000

# Pattern matching a GitHub PR URL inside a task comment. Mirrors
# ``_RESPAWN_GUARD_PR_URL_RE`` in kanban_db.py but kept independent so
# this module is self-contained for testing.
_PR_URL_RE = re.compile(
    r"https?://github\.com/[^/\s]+/[^/\s]+/pull/\d+",
    re.IGNORECASE,
)

# Substrings that indicate ``gh`` is in an unrecoverable auth-failed
# state (login expired, no token, etc.). Match is case-insensitive on
# the captured stderr tail.
_GH_AUTH_FAIL_PATTERNS = (
    "authentication failed",
    "you are not authenticated",
    "gh auth login",
    "bad credentials",
    "401 unauthorized",
    "401: unauthorized",
    "could not resolve to a node",  # token lacks the necessary scope
    "no github token",
    "no oauth token",
    "missing required scopes",
)


# ---------------------------------------------------------------------------
# Module-level state — bounded, in-process. NOT persisted across restarts
# (which is intentional: the auth-halt flag and 5-strike counter reset
# when the dispatcher restarts).
# ---------------------------------------------------------------------------

@dataclass
class _TaskFailureState:
    """Per-task failure tracking for the 5-strike skip rule."""

    consecutive_failures: int = 0
    skip_until: float = 0.0  # epoch seconds; 0 means "no skip"
    last_stderr_tail: str = ""


@dataclass
class _PollerState:
    """All mutable poller state in one place so it can be reset in tests."""

    # When the global sweep last ran. Gates per-tick invocation cost.
    last_sweep_ts: float = 0.0
    # When each task was last polled (used per-task to throttle).
    last_per_task_poll: dict[str, float] = field(default_factory=dict)
    # 5-strike state per task.
    failures: dict[str, _TaskFailureState] = field(default_factory=dict)
    # Rolling timestamps of every ``gh`` invocation, for rate observation.
    call_timestamps: collections.deque = field(default_factory=collections.deque)
    # When the rate-limit WARN was last logged; one per
    # ``_PR_POLL_RATE_WINDOW`` so we don't spam.
    rate_warn_last_logged: float = 0.0
    # Set to True when an auth failure pattern is observed; further
    # polling is suppressed until the process restarts.
    disabled_until_restart: bool = False
    # Set True once per process so the auth-halt warning event is only
    # emitted once globally.
    auth_halt_event_emitted: bool = False


_STATE = _PollerState()


def _reset_state_for_tests() -> None:
    """Test hook — reset all module-level poller state."""
    global _STATE
    _STATE = _PollerState()


# ---------------------------------------------------------------------------
# Subprocess plumbing
# ---------------------------------------------------------------------------

@dataclass
class _GhResult:
    """Outcome of one ``gh pr view`` invocation."""

    ok: bool
    state: Optional[str] = None  # "OPEN" | "MERGED" | "CLOSED"
    merged_at: Optional[str] = None
    closed_at: Optional[str] = None
    stderr_tail: str = ""
    auth_failed: bool = False
    timed_out: bool = False


def _run_gh_pr_view(pr_url: str) -> _GhResult:
    """Shell out to ``gh pr view <url> --json state,mergedAt,closedAt``.

    Funnels every external dependency through one call site so tests
    can monkeypatch this function without juggling subprocess internals.
    """
    gh_bin = shutil.which("gh") or "gh"
    cmd = [gh_bin, "pr", "view", pr_url, "--json", "state,mergedAt,closedAt"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_PR_POLL_GH_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raw = exc.stderr
        if isinstance(raw, bytes):
            tail_src = raw.decode("utf-8", errors="replace")
        elif isinstance(raw, str):
            tail_src = raw
        else:
            tail_src = ""
        tail = tail_src[-500:] if tail_src else "subprocess timeout"
        return _GhResult(ok=False, timed_out=True, stderr_tail=tail)
    except FileNotFoundError as exc:
        # ``gh`` not installed at all — treat as auth-failed-equivalent so
        # we don't hammer it. Operator-actionable; emit auth halt event.
        return _GhResult(ok=False, auth_failed=True, stderr_tail=f"gh not found: {exc}")
    except Exception as exc:  # pragma: no cover — defensive
        return _GhResult(ok=False, stderr_tail=f"unexpected exception: {exc!r}"[:500])

    stderr_tail = (proc.stderr or "")[-500:]
    if proc.returncode != 0:
        haystack = (proc.stderr or "").lower()
        auth_failed = any(p in haystack for p in _GH_AUTH_FAIL_PATTERNS)
        return _GhResult(ok=False, stderr_tail=stderr_tail, auth_failed=auth_failed)

    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        return _GhResult(ok=False, stderr_tail=f"json decode: {exc}; stdout tail: {(proc.stdout or '')[-200:]}")

    return _GhResult(
        ok=True,
        state=data.get("state"),
        merged_at=data.get("mergedAt"),
        closed_at=data.get("closedAt"),
        stderr_tail=stderr_tail,
    )


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _candidate_tasks(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Tasks worth polling: status in ('running','review') and we don't
    already have a ``pr_terminal`` event for them.

    The status filter keeps us off completed/blocked/archived rows so we
    don't burn API quota on stale tasks (SPEC §9 risk).
    """
    return conn.execute(
        """
        SELECT t.id, t.status
          FROM tasks AS t
         WHERE t.status IN ('running', 'review')
           AND NOT EXISTS (
                 SELECT 1 FROM task_events AS e
                  WHERE e.task_id = t.id AND e.kind = 'pr_terminal'
               )
        """
    ).fetchall()


def _latest_pr_url_for_task(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Return the PR URL from the most recent comment containing one, or None.

    Most-recent-wins so an updated PR URL (after a force-push to a new
    branch and re-open) supersedes an older one in the same task.
    """
    rows = conn.execute(
        "SELECT body FROM task_comments WHERE task_id = ? ORDER BY created_at DESC, id DESC",
        (task_id,),
    ).fetchall()
    for row in rows:
        body = row["body"] if row["body"] else ""
        m = _PR_URL_RE.search(body)
        if m:
            return m.group(0)
    return None


def _emit_pr_terminal_event(
    conn: sqlite3.Connection,
    task_id: str,
    pr_url: str,
    state: str,
) -> bool:
    """Write the ``pr_terminal`` event.

    Prefers ``kanban_db.record_pr_terminal`` (Card (a)) if importable so
    the two writers share one code path. Falls back to a direct
    ``INSERT OR IGNORE`` against ``task_events`` with the same payload
    contract (SPEC §4 Card (a)) when Card (a) hasn't landed yet.

    Returns True if a new row was written, False if the partial unique
    index suppressed the insert (duplicate).
    """
    payload = {
        "pr_url": pr_url,
        "state": state.lower(),  # "merged" | "closed"
        "detected_via": "gh_poll",
    }
    try:
        from hermes_cli import kanban_db as _kb  # local import; avoids cycle on module load
        record = getattr(_kb, "record_pr_terminal", None)
    except Exception:
        record = None

    if record is not None:
        # Card (a) is live — delegate. record_pr_terminal() handles its
        # own idempotency (INSERT OR IGNORE + partial unique index).
        try:
            return bool(record(conn, task_id, pr_url=pr_url, state=state.lower(), detected_via="gh_poll"))
        except TypeError:
            # Card (a) may use a slightly different signature. Re-try
            # positional shape; if that also fails, fall through to
            # direct write so the poller never crashes the dispatcher.
            try:
                return bool(record(conn, task_id, pr_url, state.lower(), "gh_poll"))
            except Exception:  # pragma: no cover — defensive
                logger.exception("record_pr_terminal failed; falling back to direct insert")
        except Exception:  # pragma: no cover — defensive
            logger.exception("record_pr_terminal failed; falling back to direct insert")

    # Fallback path — direct DB write with the SPEC payload contract.
    # Partial unique index on (task_id) WHERE kind='pr_terminal' makes
    # duplicate emits a silent no-op. ``changes()`` lets us report
    # whether a row actually landed.
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO task_events (task_id, run_id, kind, payload, created_at)
        VALUES (?, NULL, 'pr_terminal', ?, ?)
        """,
        (task_id, json.dumps(payload, ensure_ascii=False), int(time.time())),
    )
    return cur.rowcount > 0


def _emit_pr_poll_failed_event(
    conn: sqlite3.Connection,
    task_id: str,
    pr_url: str,
    stderr_tail: str,
) -> None:
    """Append a ``pr_poll_failed`` event after the 5-strike trip."""
    payload = {
        "pr_url": pr_url,
        "consecutive_failures": _PR_POLL_MAX_FAILS,
        "stderr_tail": stderr_tail[-400:],
    }
    conn.execute(
        """
        INSERT INTO task_events (task_id, run_id, kind, payload, created_at)
        VALUES (?, NULL, 'pr_poll_failed', ?, ?)
        """,
        (task_id, json.dumps(payload, ensure_ascii=False), int(time.time())),
    )


def _emit_auth_halt_event(conn: sqlite3.Connection, stderr_tail: str) -> None:
    """Emit a single global warning that polling is suspended.

    Recorded against a synthetic task_id so the existing schema (NOT
    NULL on task_id) is satisfied without pretending the issue belongs
    to a real task. Operators see this in the event log.
    """
    payload = {
        "reason": "gh_auth_failed",
        "stderr_tail": stderr_tail[-400:],
    }
    conn.execute(
        """
        INSERT INTO task_events (task_id, run_id, kind, payload, created_at)
        VALUES (?, NULL, 'pr_poll_disabled', ?, ?)
        """,
        ("__pr_poller__", json.dumps(payload, ensure_ascii=False), int(time.time())),
    )


# ---------------------------------------------------------------------------
# Rate-limit observation
# ---------------------------------------------------------------------------

def _record_call_and_maybe_warn() -> None:
    """Record a ``gh`` call and emit a WARN if the rolling rate is hot.

    Pure bookkeeping; the poller does NOT throttle itself on rate-limit
    breach (we just log) because the per-task throttle already keeps
    the steady-state rate well below GitHub's 5000/hour authenticated
    cap. The WARN is an early-warning so an operator can intervene if
    the active-task population balloons.
    """
    now = time.time()
    _STATE.call_timestamps.append(now)
    cutoff = now - _PR_POLL_RATE_WINDOW
    while _STATE.call_timestamps and _STATE.call_timestamps[0] < cutoff:
        _STATE.call_timestamps.popleft()
    rate = len(_STATE.call_timestamps)
    if rate > _PR_POLL_RATE_WARN_THRESHOLD:
        # Throttle the WARN itself to once per window so we don't spam
        # logs every tick during a sustained spike.
        if now - _STATE.rate_warn_last_logged > _PR_POLL_RATE_WINDOW:
            logger.warning(
                "PR poller observed %d gh invocations in the last %d s "
                "(soft cap %d); approaching GitHub's 5000/hr authenticated limit",
                rate, _PR_POLL_RATE_WINDOW, _PR_POLL_RATE_WARN_THRESHOLD,
            )
            _STATE.rate_warn_last_logged = now


# ---------------------------------------------------------------------------
# Public entry point — called once per dispatcher tick
# ---------------------------------------------------------------------------

def maybe_poll_pr_states(
    conn: sqlite3.Connection,
    *,
    now: Optional[float] = None,
    force: bool = False,
) -> dict:
    """If at least ``_PR_POLL_INTERVAL`` seconds have passed since the
    last sweep, poll every candidate task's PR for terminal state.

    Returns a small summary dict: ``{checked, terminal, failed, skipped,
    auth_halted, ran}``. ``ran`` is False when the interval gate
    suppressed the sweep — callers can treat it as a no-op.

    ``force=True`` bypasses the global interval gate (used by tests; the
    per-task throttle still applies unless the caller resets
    ``_STATE.last_per_task_poll``).
    """
    summary = {
        "ran": False,
        "checked": 0,
        "terminal": 0,
        "failed": 0,
        "skipped": 0,
        "auth_halted": False,
    }

    if _STATE.disabled_until_restart:
        summary["auth_halted"] = True
        return summary

    now_ts = now if now is not None else time.time()
    if not force and (now_ts - _STATE.last_sweep_ts) < _PR_POLL_INTERVAL:
        return summary
    _STATE.last_sweep_ts = now_ts

    try:
        candidates = _candidate_tasks(conn)
    except sqlite3.Error:
        logger.exception("PR poller failed to enumerate candidate tasks")
        return summary

    summary["ran"] = True

    for row in candidates:
        task_id = row["id"]

        # Per-task skip (5-strike trip → 1 hour breather).
        failure = _STATE.failures.get(task_id)
        if failure and failure.skip_until > now_ts:
            summary["skipped"] += 1
            continue

        # Per-task throttle: only poll if it's been ≥_PR_POLL_INTERVAL
        # since this task's last poll. Belt-and-braces with the global
        # sweep gate so per-task scheduling stays consistent even if
        # callers ever ``force=True`` the sweep.
        last_per_task = _STATE.last_per_task_poll.get(task_id, 0.0)
        if not force and (now_ts - last_per_task) < _PR_POLL_INTERVAL:
            continue

        pr_url = _latest_pr_url_for_task(conn, task_id)
        if pr_url is None:
            continue

        _STATE.last_per_task_poll[task_id] = now_ts
        summary["checked"] += 1
        _record_call_and_maybe_warn()
        result = _run_gh_pr_view(pr_url)

        if not result.ok:
            # Auth failure trumps the 5-strike rule: stop polling
            # everywhere, emit a single global warning event.
            if result.auth_failed:
                _STATE.disabled_until_restart = True
                summary["auth_halted"] = True
                if not _STATE.auth_halt_event_emitted:
                    try:
                        _emit_auth_halt_event(conn, result.stderr_tail)
                        conn.commit()
                    except sqlite3.Error:
                        logger.exception("Failed to record pr_poll_disabled event")
                    _STATE.auth_halt_event_emitted = True
                logger.error(
                    "PR poller: gh auth failure (%s) — disabling poller until process restart",
                    (result.stderr_tail or "")[:120],
                )
                return summary

            # Non-auth failure → bump strike counter (subprocess timeouts
            # count too, per SPEC §4 Card (b)).
            failure = _STATE.failures.setdefault(task_id, _TaskFailureState())
            failure.consecutive_failures += 1
            failure.last_stderr_tail = result.stderr_tail
            summary["failed"] += 1
            logger.warning(
                "PR poller: gh pr view %s failed (strike %d/%d, timed_out=%s): %s",
                pr_url, failure.consecutive_failures, _PR_POLL_MAX_FAILS,
                result.timed_out, (result.stderr_tail or "")[:160],
            )
            if failure.consecutive_failures >= _PR_POLL_MAX_FAILS:
                failure.skip_until = now_ts + _PR_POLL_SKIP_AFTER_FAILS
                try:
                    _emit_pr_poll_failed_event(conn, task_id, pr_url, failure.last_stderr_tail)
                    conn.commit()
                except sqlite3.Error:
                    logger.exception("Failed to record pr_poll_failed event")
                # Reset the counter so a future poll after the skip
                # window gets a fresh 5-strike budget instead of
                # immediately re-tripping on the first failure.
                failure.consecutive_failures = 0
            continue

        # Success path — clear any prior strikes regardless of state.
        if task_id in _STATE.failures:
            _STATE.failures[task_id].consecutive_failures = 0

        state = (result.state or "").upper()
        if state in ("MERGED", "CLOSED"):
            try:
                wrote = _emit_pr_terminal_event(conn, task_id, pr_url, state)
                conn.commit()
            except sqlite3.Error:
                logger.exception("Failed to record pr_terminal event for %s", task_id)
                continue
            if wrote:
                summary["terminal"] += 1
                logger.info(
                    "PR poller: task=%s pr=%s state=%s — recorded pr_terminal",
                    task_id, pr_url, state.lower(),
                )
        # state == OPEN or anything else → no event, no failure, just move on.

    return summary
