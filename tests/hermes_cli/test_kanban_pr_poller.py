"""Tests for the worker-side PR-state poller (SPEC-kanban-pr-guard-fix Card (b)).

The poller funnels all external work through :func:`hermes_cli.kanban_pr_poller._run_gh_pr_view`,
so these tests monkeypatch that one seam to simulate ``gh`` behavior
without touching real GitHub or a real subprocess.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_pr_poller as pr_poller


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB.

    Mirrors the fixture in :mod:`tests.hermes_cli.test_kanban_db` so we
    pick up the same schema / migration behavior.
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    # SPEC §6: Card (a) adds the partial unique index on task_events. The
    # poller's idempotency guarantees rest on this index, so we ensure
    # it exists here regardless of whether Card (a) has landed in
    # kb.init_db() yet — this test suite is for Card (b), independent of
    # (a)'s merge order.
    with kb.connect() as conn:
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_task_events_pr_terminal_once "
            "ON task_events(task_id) WHERE kind = 'pr_terminal'"
        )
        conn.commit()
    # Module state leaks across tests because the poller is process-wide;
    # always start each test from a clean slate.
    pr_poller._reset_state_for_tests()
    return home


def _make_running_task_with_pr(conn: sqlite3.Connection, pr_url: str) -> str:
    """Create a task in status='running' with a PR URL in a comment."""
    t = kb.create_task(conn, title="task with PR", assignee="alice")
    # Manually promote to running — the test doesn't need a real claim.
    conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (t,))
    kb.add_comment(conn, t, "worker", f"PR opened: {pr_url}")
    return t


def _patch_gh(monkeypatch, *, results, calls=None):
    """Install a fake _run_gh_pr_view that yields ``results`` in order.

    ``calls``, if provided, is a list onto which each call's pr_url is
    appended for assertions.
    """
    queue = list(results)

    def _fake(pr_url: str):
        if calls is not None:
            calls.append(pr_url)
        if queue:
            return queue.pop(0)
        # Default tail behavior — keep returning OPEN if test asks for
        # more polls than it set up.
        return pr_poller._GhResult(ok=True, state="OPEN")

    monkeypatch.setattr(pr_poller, "_run_gh_pr_view", _fake)


# ---------------------------------------------------------------------------
# §7 Card (b) tests
# ---------------------------------------------------------------------------

def test_poll_merged_state_records_pr_terminal(kanban_home, monkeypatch):
    """gh returns MERGED → record_pr_terminal is called (event written)."""
    pr_url = "https://github.com/foo/bar/pull/42"
    calls: list[str] = []
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=True, state="MERGED", merged_at="2026-05-26T12:00:00Z"),
    ], calls=calls)

    with kb.connect() as conn:
        t = _make_running_task_with_pr(conn, pr_url)
        summary = pr_poller.maybe_poll_pr_states(conn, force=True)

    assert calls == [pr_url]
    assert summary["ran"] is True
    assert summary["checked"] == 1
    assert summary["terminal"] == 1
    assert summary["failed"] == 0

    with kb.connect() as conn:
        rows = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? AND kind = 'pr_terminal'",
            (t,),
        ).fetchall()
    assert len(rows) == 1
    payload = json.loads(rows[0]["payload"])
    assert payload == {"pr_url": pr_url, "state": "merged", "detected_via": "gh_poll"}


def test_poll_open_state_writes_no_event(kanban_home, monkeypatch):
    """gh returns OPEN → no event written; task remains eligible next sweep."""
    pr_url = "https://github.com/foo/bar/pull/7"
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=True, state="OPEN"),
    ])

    with kb.connect() as conn:
        t = _make_running_task_with_pr(conn, pr_url)
        summary = pr_poller.maybe_poll_pr_states(conn, force=True)

    assert summary["terminal"] == 0
    assert summary["checked"] == 1

    with kb.connect() as conn:
        rows = conn.execute(
            "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'pr_terminal'",
            (t,),
        ).fetchall()
    assert rows == []


def test_poll_gh_failure_increments_counter_without_crash(kanban_home, monkeypatch):
    """gh exit non-zero → strike counter bumps, no crash, no event."""
    pr_url = "https://github.com/foo/bar/pull/9"
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=False, stderr_tail="server error 502"),
    ])

    with kb.connect() as conn:
        t = _make_running_task_with_pr(conn, pr_url)
        summary = pr_poller.maybe_poll_pr_states(conn, force=True)

    assert summary["failed"] == 1
    assert summary["terminal"] == 0
    assert pr_poller._STATE.failures[t].consecutive_failures == 1
    # No pr_poll_failed event yet (we're at 1/5).
    with kb.connect() as conn:
        rows = conn.execute(
            "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'pr_poll_failed'",
            (t,),
        ).fetchall()
    assert rows == []


def test_five_consecutive_failures_trip_skip_and_emit_pr_poll_failed(
    kanban_home, monkeypatch,
):
    """5 strikes → pr_poll_failed event emitted, task skipped for 1 hour."""
    pr_url = "https://github.com/foo/bar/pull/11"
    fail = pr_poller._GhResult(ok=False, stderr_tail="boom")
    _patch_gh(monkeypatch, results=[fail] * 6)

    with kb.connect() as conn:
        t = _make_running_task_with_pr(conn, pr_url)
        # Five forced polls — each bypasses the per-task throttle by also
        # resetting the per-task last-poll timestamp.
        for _ in range(5):
            pr_poller._STATE.last_per_task_poll.pop(t, None)
            pr_poller.maybe_poll_pr_states(conn, force=True)

        # 5th call should have written pr_poll_failed and set skip_until.
        rows = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'pr_poll_failed'",
            (t,),
        ).fetchall()
    assert len(rows) == 1
    payload = json.loads(rows[0]["payload"])
    assert payload["consecutive_failures"] == pr_poller._PR_POLL_MAX_FAILS
    assert "boom" in payload["stderr_tail"]
    assert pr_poller._STATE.failures[t].skip_until > time.time()

    # Sixth attempt within the skip window must report skipped, not failed.
    with kb.connect() as conn:
        pr_poller._STATE.last_per_task_poll.pop(t, None)
        summary = pr_poller.maybe_poll_pr_states(conn, force=True)
    assert summary["skipped"] == 1
    assert summary["failed"] == 0


def test_subprocess_timeout_counts_toward_strike_rule(kanban_home, monkeypatch):
    """A timed-out gh call (timed_out=True) counts as a failure strike."""
    pr_url = "https://github.com/foo/bar/pull/22"
    timeout_result = pr_poller._GhResult(
        ok=False, timed_out=True, stderr_tail="subprocess timeout",
    )
    _patch_gh(monkeypatch, results=[timeout_result] * 5)

    with kb.connect() as conn:
        t = _make_running_task_with_pr(conn, pr_url)
        for _ in range(5):
            pr_poller._STATE.last_per_task_poll.pop(t, None)
            pr_poller.maybe_poll_pr_states(conn, force=True)
        rows = conn.execute(
            "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'pr_poll_failed'",
            (t,),
        ).fetchall()
    assert len(rows) == 1


# ---------------------------------------------------------------------------
# Additional coverage — beyond the 5 §7 tests but small enough to keep here.
# ---------------------------------------------------------------------------

def test_auth_failure_halts_polling_globally(kanban_home, monkeypatch):
    """gh auth-failed pattern → global halt + one pr_poll_disabled event."""
    pr_url = "https://github.com/foo/bar/pull/55"
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=False, auth_failed=True, stderr_tail="bad credentials"),
    ])

    with kb.connect() as conn:
        t = _make_running_task_with_pr(conn, pr_url)
        summary = pr_poller.maybe_poll_pr_states(conn, force=True)

    assert summary["auth_halted"] is True
    assert pr_poller._STATE.disabled_until_restart is True

    with kb.connect() as conn:
        rows = conn.execute(
            "SELECT payload FROM task_events WHERE kind = 'pr_poll_disabled'",
        ).fetchall()
    assert len(rows) == 1
    assert json.loads(rows[0]["payload"])["reason"] == "gh_auth_failed"

    # A subsequent sweep must be a complete no-op (no gh calls, no events).
    calls: list[str] = []

    def _should_not_be_called(pr_url):
        calls.append(pr_url)
        raise AssertionError("poller called gh after auth halt")

    monkeypatch.setattr(pr_poller, "_run_gh_pr_view", _should_not_be_called)
    with kb.connect() as conn:
        pr_poller._STATE.last_per_task_poll.pop(t, None)
        summary2 = pr_poller.maybe_poll_pr_states(conn, force=True)
    assert summary2["auth_halted"] is True
    assert calls == []


def test_idempotency_duplicate_pr_terminal_inserts_are_silent(kanban_home, monkeypatch):
    """Calling the poller twice with MERGED → only one pr_terminal row.

    Validates the partial-unique-index contract that Card (a) installs.
    """
    pr_url = "https://github.com/foo/bar/pull/77"
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=True, state="MERGED"),
        # Second call should never be made (candidate_tasks filter rules
        # the task out after the first pr_terminal event lands), but
        # provide a result in case the order ever changes.
        pr_poller._GhResult(ok=True, state="MERGED"),
    ])

    with kb.connect() as conn:
        t = _make_running_task_with_pr(conn, pr_url)
        pr_poller.maybe_poll_pr_states(conn, force=True)
        # Second sweep — _candidate_tasks now excludes tasks with a
        # pr_terminal event, so the row count must stay at 1.
        pr_poller._STATE.last_per_task_poll.pop(t, None)
        pr_poller.maybe_poll_pr_states(conn, force=True)
        rows = conn.execute(
            "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'pr_terminal'",
            (t,),
        ).fetchall()
    assert len(rows) == 1


def test_idempotency_direct_double_write_is_silent(kanban_home):
    """Two direct ``_emit_pr_terminal_event`` calls → unique index keeps one row.

    Belt-and-braces test for the partial unique index in case a future
    writer bypasses the candidate filter.
    """
    pr_url = "https://github.com/foo/bar/pull/88"
    with kb.connect() as conn:
        t = _make_running_task_with_pr(conn, pr_url)
        wrote1 = pr_poller._emit_pr_terminal_event(conn, t, pr_url, "MERGED")
        wrote2 = pr_poller._emit_pr_terminal_event(conn, t, pr_url, "MERGED")
        conn.commit()
        rows = conn.execute(
            "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'pr_terminal'",
            (t,),
        ).fetchall()
    assert wrote1 is True
    assert wrote2 is False
    assert len(rows) == 1


def test_candidate_filter_excludes_non_running_states(kanban_home, monkeypatch):
    """Tasks in todo/done/blocked/ready are not polled even with a PR URL.

    Prevents the SPEC §9 risk: \"stale tasks burning API quota\".
    """
    pr_url = "https://github.com/foo/bar/pull/99"
    calls: list[str] = []
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=True, state="MERGED"),
    ], calls=calls)

    with kb.connect() as conn:
        t_done = kb.create_task(conn, title="done task", assignee="alice")
        kb.add_comment(conn, t_done, "worker", f"PR: {pr_url}")
        conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (t_done,))

        t_todo = kb.create_task(conn, title="todo task", assignee="alice")
        kb.add_comment(conn, t_todo, "worker", f"PR: {pr_url}")
        # create_task defaults to ready/todo — leave as is to test the filter.

        summary = pr_poller.maybe_poll_pr_states(conn, force=True)

    assert calls == []  # poller never invoked gh
    assert summary["checked"] == 0


def test_candidate_filter_includes_review_status(kanban_home, monkeypatch):
    """Tasks in status='review' are polled (SPEC §4: 'claimed or in_review')."""
    pr_url = "https://github.com/foo/bar/pull/101"
    calls: list[str] = []
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=True, state="MERGED"),
    ], calls=calls)

    with kb.connect() as conn:
        t = kb.create_task(conn, title="review-task", assignee="alice")
        kb.add_comment(conn, t, "worker", f"PR: {pr_url}")
        conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (t,))
        summary = pr_poller.maybe_poll_pr_states(conn, force=True)

    assert calls == [pr_url]
    assert summary["terminal"] == 1


def test_latest_pr_url_picks_most_recent_comment(kanban_home, monkeypatch):
    """When a task has multiple PR URLs, the most recent comment wins."""
    older = "https://github.com/foo/bar/pull/1"
    newer = "https://github.com/foo/bar/pull/2"
    calls: list[str] = []
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=True, state="OPEN"),
    ], calls=calls)

    with kb.connect() as conn:
        t = kb.create_task(conn, title="t", assignee="alice")
        conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (t,))
        kb.add_comment(conn, t, "worker", f"first PR: {older}")
        time.sleep(0.01)  # ensure created_at ordering
        kb.add_comment(conn, t, "worker", f"replacement PR: {newer}")
        pr_poller.maybe_poll_pr_states(conn, force=True)

    assert calls == [newer]


def test_global_interval_gate_suppresses_repeat_sweeps(kanban_home, monkeypatch):
    """Two ``maybe_poll_pr_states`` calls within _PR_POLL_INTERVAL → second is no-op."""
    pr_url = "https://github.com/foo/bar/pull/202"
    calls: list[str] = []
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=True, state="OPEN"),
    ] * 2, calls=calls)

    with kb.connect() as conn:
        _make_running_task_with_pr(conn, pr_url)
        s1 = pr_poller.maybe_poll_pr_states(conn)  # first call: not forced
        s2 = pr_poller.maybe_poll_pr_states(conn)  # immediately again

    # First call runs (last_sweep_ts was 0); second is gated.
    assert s1["ran"] is True
    assert s2["ran"] is False
    assert len(calls) == 1


def test_rate_limit_warn_threshold(kanban_home, monkeypatch, caplog):
    """Exceeding the rolling rate threshold logs a WARN once per window."""
    import logging
    caplog.set_level(logging.WARNING, logger=pr_poller.logger.name)
    # Pre-fill the rolling deque just over the threshold.
    now = time.time()
    pr_poller._STATE.call_timestamps.extend(
        [now - 1] * (pr_poller._PR_POLL_RATE_WARN_THRESHOLD + 5)
    )
    pr_poller._record_call_and_maybe_warn()

    warn_messages = [r for r in caplog.records if "PR poller observed" in r.getMessage()]
    assert len(warn_messages) == 1


def test_pr_url_pattern_ignores_non_pr_urls(kanban_home, monkeypatch):
    """A comment with only an issue URL (no /pull/) is not polled."""
    issue_url = "https://github.com/foo/bar/issues/42"
    calls: list[str] = []
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=True, state="MERGED"),
    ], calls=calls)

    with kb.connect() as conn:
        t = kb.create_task(conn, title="issue-only", assignee="alice")
        conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (t,))
        kb.add_comment(conn, t, "worker", f"see {issue_url}")
        summary = pr_poller.maybe_poll_pr_states(conn, force=True)

    assert calls == []
    assert summary["checked"] == 0


# ---------------------------------------------------------------------------
# Integration: dispatch_once invokes the poller
# ---------------------------------------------------------------------------

def test_dispatch_once_invokes_pr_poller(kanban_home, monkeypatch):
    """dispatch_once should call maybe_poll_pr_states at end of tick."""
    pr_url = "https://github.com/foo/bar/pull/303"
    _patch_gh(monkeypatch, results=[
        pr_poller._GhResult(ok=True, state="MERGED"),
    ])

    with kb.connect() as conn:
        t = _make_running_task_with_pr(conn, pr_url)
        # Force the sweep gate by zeroing last_sweep_ts (default 0 anyway).
        pr_poller._STATE.last_sweep_ts = 0.0
        kb.dispatch_once(conn, dry_run=True)
        rows = conn.execute(
            "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'pr_terminal'",
            (t,),
        ).fetchall()
    assert len(rows) == 1
