"""Tests for the per-profile history cap in agent/loop.py. No running
llama-server required: llm_json is monkeypatched to a stub that immediately
finishes the task, so we only observe the cap logic and its "capped" flag.
"""
import hashlib

import config
from agent import loop as l
from agent import tools as t


def _fake_llm_json_sequence(*plans):
    """Returns a callable(*a, **k) that yields `plans` in order on
    successive calls, then repeats {"done": True} forever.
    """
    state = {"n": 0}

    def _fake(*a, **k):
        i = state["n"]
        state["n"] += 1
        if i < len(plans):
            return plans[i]
        return {"done": True, "answer": "ok"}

    return _fake


def _fake_run_task_sequence(*results):
    """Returns a callable(task, max_steps=14) that yields `results` in order
    on successive calls, then repeats the last one forever.
    """
    state = {"n": 0}

    def _fake(task, max_steps=14):
        i = state["n"]
        state["n"] += 1
        return results[min(i, len(results) - 1)]

    return _fake


def _stub_llm_json_factory(n_calls_before_done=0):
    calls = {"n": 0}

    def _stub(port, system, user, temp=0.1, max_tokens=900):
        calls["n"] += 1
        if calls["n"] > n_calls_before_done:
            return {"done": True, "answer": "ok"}
        return {"tool": "list_dir", "args": {"path": "."}}

    return _stub


def test_fast_profile_uses_12000():
    assert l.PROFILE_MAX_HISTORY_CHARS["fast"] == 12000


def test_deep_profile_uses_40000():
    assert l.PROFILE_MAX_HISTORY_CHARS["deep"] == 40000


def test_local_task_defaults_to_config_max_history_chars(monkeypatch):
    seen = {}

    def fake_capped_history(entries, max_history_chars):
        seen["cap"] = max_history_chars
        return "".join(entries), False

    monkeypatch.setattr(l, "_capped_history", fake_capped_history)
    monkeypatch.setattr(l, "llm_json", _stub_llm_json_factory())

    l.local_task("task", max_steps=1)

    assert seen["cap"] == config.MAX_HISTORY_CHARS


def test_explicit_cap_wins_over_default(monkeypatch):
    seen = {}

    def fake_capped_history(entries, max_history_chars):
        seen["cap"] = max_history_chars
        return "".join(entries), False

    monkeypatch.setattr(l, "_capped_history", fake_capped_history)
    monkeypatch.setattr(l, "llm_json", _stub_llm_json_factory())

    l.local_task("task", max_steps=1, max_history_chars=999)

    assert seen["cap"] == 999


def test_local_task_defaults_to_config_planner_max_tokens(monkeypatch):
    seen = {}

    def fake_llm_json(port, system, user, temp=0.1, max_tokens=900):
        seen["max_tokens"] = max_tokens
        return {"done": True, "answer": "ok"}

    monkeypatch.setattr(l, "llm_json", fake_llm_json)

    l.local_task("task", max_steps=1)

    assert seen["max_tokens"] == config.PLANNER_MAX_TOKENS


def test_explicit_max_tokens_wins_over_default(monkeypatch):
    seen = {}

    def fake_llm_json(port, system, user, temp=0.1, max_tokens=900):
        seen["max_tokens"] = max_tokens
        return {"done": True, "answer": "ok"}

    monkeypatch.setattr(l, "llm_json", fake_llm_json)

    l.local_task("task", max_steps=1, max_tokens=1234)

    assert seen["max_tokens"] == 1234


def test_run_task_passes_fast_cap_when_no_escalation(monkeypatch):
    seen = {}

    def fake_local_task(task, max_steps, verbose, max_history_chars):
        seen["cap"] = max_history_chars
        return {"status": "OK", "answer": "ok", "steps": 1, "history_capped": False}

    monkeypatch.setattr(l, "ensure", lambda profile: None)
    monkeypatch.setattr(l, "local_task", fake_local_task)

    result = l.run_task("task", max_steps=14)

    assert seen["cap"] == l.PROFILE_MAX_HISTORY_CHARS["fast"]
    assert result["profile"] == "fast"


def test_run_task_passes_deep_cap_on_escalation(monkeypatch):
    caps_seen = []
    ensured = []

    def fake_local_task(task, max_steps, verbose, max_history_chars):
        caps_seen.append(max_history_chars)
        return {"status": "MAX_STEPS", "answer": "no terminé", "history_capped": False}

    monkeypatch.setattr(l, "ensure", lambda profile: ensured.append(profile))
    monkeypatch.setattr(l, "local_task", fake_local_task)

    result = l.run_task("task", max_steps=14)

    assert caps_seen == [
        l.PROFILE_MAX_HISTORY_CHARS["fast"],
        l.PROFILE_MAX_HISTORY_CHARS["deep"],
    ]
    assert ensured == ["fast", "deep"]
    assert result["profile"] == "deep"
    assert result["escalation_reason"] == "max_steps"


# --- _capped_history truncation marker still fires with a parameterized cap ---

def test_capped_history_marker_fires_when_cap_exceeded():
    entries = ["a" * 100, "b" * 100, "c" * 100]
    history, capped = l._capped_history(entries, max_history_chars=150)
    assert capped is True
    assert "earlier observations omitted" in history


def test_capped_history_no_marker_under_cap():
    entries = ["a" * 100, "b" * 100]
    history, capped = l._capped_history(entries, max_history_chars=12000)
    assert capped is False
    assert "earlier observations omitted" not in history


# --- local_task must not surface raw model text or a failed call as status OK ---

def test_local_task_raw_text_flag_returns_error(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {
        "answer": "some raw thought blob", "raw_text": True,
    })

    result = l.local_task("task", max_steps=3)

    assert result["status"] == "ERROR"
    assert "raw_text" in result["answer"]
    assert "some raw thought blob" in result["answer"]


def test_local_task_call_failed_flag_returns_error(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {
        "call_failed": True, "error": "empty model content", "answer": "ERROR: empty model content",
    })

    result = l.local_task("task", max_steps=3)

    assert result["status"] == "ERROR"
    assert "call_failed" in result["answer"]


def test_local_task_well_formed_done_plan_still_ok(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {"done": True, "answer": "final answer"})

    result = l.local_task("task", max_steps=3)

    assert result["status"] == "OK"
    assert result["answer"] == "final answer"


def test_local_task_well_formed_tool_plan_proceeds_to_tool(monkeypatch):
    calls = {"n": 0}

    def fake_llm_json(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"tool": "fake_tool", "args": {}}
        return {"done": True, "answer": "ok"}

    tool_calls = []
    monkeypatch.setattr(l, "llm_json", fake_llm_json)
    monkeypatch.setattr(l, "TOOLS", {"fake_tool": lambda: tool_calls.append(1) or "observed"})

    result = l.local_task("task", max_steps=3)

    assert tool_calls == [1]
    assert result["status"] == "OK"


def test_local_task_unknown_tool_observation_lists_valid_tool_names(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {"tool": "find", "args": {}})
    monkeypatch.setattr(l, "TOOLS", {"list_dir": lambda **kw: "x", "read_file": lambda **kw: "y"})

    result = l.local_task("task", max_steps=1)

    assert result["status"] == "MAX_STEPS"
    assert "herramienta desconocida: find" in result["history"]
    assert "['list_dir', 'read_file']" in result["history"]


# --- local_task must return "tool_calls" (name + args, no observation) on every path ---

def test_local_task_tool_calls_recorded_on_ok_path(monkeypatch):
    calls = {"n": 0}

    def fake_llm_json(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"tool": "fake_tool", "args": {"path": "."}}
        return {"done": True, "answer": "ok"}

    monkeypatch.setattr(l, "llm_json", fake_llm_json)
    monkeypatch.setattr(l, "TOOLS", {"fake_tool": lambda **kw: "observed"})

    result = l.local_task("task", max_steps=3)

    assert result["status"] == "OK"
    assert result["tool_calls"] == [{"step": 1, "tool": "fake_tool", "args": {"path": "."}}]


def test_local_task_tool_calls_empty_when_no_tool_called(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {"done": True, "answer": "final"})

    result = l.local_task("task", max_steps=3)

    assert result["status"] == "OK"
    assert result["tool_calls"] == []


def test_local_task_tool_calls_recorded_on_max_steps_path(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {"tool": "fake_tool", "args": {}})
    monkeypatch.setattr(l, "TOOLS", {"fake_tool": lambda **kw: "observed"})

    result = l.local_task("task", max_steps=2)

    assert result["status"] == "MAX_STEPS"
    assert result["tool_calls"] == [
        {"step": 1, "tool": "fake_tool", "args": {}},
        {"step": 2, "tool": "fake_tool", "args": {}},
    ]


# --- apply_pending must not be reachable by the planner ---

def test_apply_pending_not_exposed_to_model():
    assert "apply_pending" not in t.SYSTEM
    assert "apply_pending" not in t.TOOLS


# --- local_task: pending capture on dry-run writes ---

def test_local_task_dry_run_write_file_captures_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "write_file", "args": {"path": "new.txt", "content": "hi\n"}},
    ))

    result = l.local_task("task", max_steps=3)

    assert result["pending"] == [
        {"tool": "write_file", "args": {"path": "new.txt", "content": "hi\n"}, "fingerprint": None}
    ]
    assert not (tmp_path / "new.txt").exists()


def test_local_task_dry_run_replace_lines_captures_pending_with_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "replace_lines", "args": {"path": "sample.txt", "start_line": 2, "end_line": 2, "text": "X"}},
    ))

    result = l.local_task("task", max_steps=3)

    assert result["pending"] == [{
        "tool": "replace_lines",
        "args": {"path": "sample.txt", "start_line": 2, "end_line": 2, "text": "X"},
        "fingerprint": hashlib.sha256(b"a\nb\nc\n").hexdigest(),
    }]
    assert f.read_text() == "a\nb\nc\n"


def test_local_task_dry_run_insert_lines_captures_pending_with_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "insert_lines", "args": {"path": "sample.txt", "after_line": 1, "text": "X"}},
    ))

    result = l.local_task("task", max_steps=3)

    assert result["pending"] == [{
        "tool": "insert_lines",
        "args": {"path": "sample.txt", "after_line": 1, "text": "X"},
        "fingerprint": hashlib.sha256(b"a\nb\nc\n").hexdigest(),
    }]
    assert f.read_text() == "a\nb\nc\n"


def test_local_task_real_write_not_added_to_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "write_file", "args": {"path": "new.txt", "content": "hi\n", "dry_run": False}},
    ))

    result = l.local_task("task", max_steps=3)

    assert result["pending"] == []
    assert (tmp_path / "new.txt").read_text() == "hi\n"


def test_local_task_rejected_write_not_added_to_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "write_file", "args": {"path": "bad.py", "content": "def broken(:\n"}},
    ))

    result = l.local_task("task", max_steps=3)

    assert result["pending"] == []


def test_local_task_read_tool_not_added_to_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    (tmp_path / "sample.txt").write_text("a\n")
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "read_file", "args": {"path": "sample.txt"}},
    ))

    result = l.local_task("task", max_steps=3)

    assert result["pending"] == []


# --- pending defaults to [] on every local_task return path ---

def test_pending_defaults_to_empty_list_on_context_error(monkeypatch):
    def raiser(*a, **k):
        raise RuntimeError("context window exceeded")
    monkeypatch.setattr(l, "llm_json", raiser)

    result = l.local_task("task", max_steps=3)

    assert result["status"] == "CONTEXT_ERROR"
    assert result["pending"] == []


def test_pending_defaults_to_empty_list_on_invalid_plan(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: "not a dict")

    result = l.local_task("task", max_steps=3)

    assert result["status"] == "ERROR"
    assert result["pending"] == []


def test_pending_defaults_to_empty_list_on_raw_text_flag(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {"answer": "blob", "raw_text": True})

    result = l.local_task("task", max_steps=3)

    assert result["status"] == "ERROR"
    assert result["pending"] == []


def test_pending_defaults_to_empty_list_on_done(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {"done": True, "answer": "final"})

    result = l.local_task("task", max_steps=3)

    assert result["status"] == "OK"
    assert result["pending"] == []


def test_pending_defaults_to_empty_list_on_max_steps(monkeypatch):
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {"tool": "list_dir", "args": {"path": "."}})
    monkeypatch.setattr(l, "TOOLS", {"list_dir": lambda **kw: "x"})

    result = l.local_task("task", max_steps=1)

    assert result["status"] == "MAX_STEPS"
    assert result["pending"] == []


# --- run_task passes pending through on both of its return paths ---

def test_run_task_passes_pending_through_on_no_escalation(monkeypatch):
    fake_pending = [{"tool": "write_file", "args": {"path": "x"}, "fingerprint": None}]

    def fake_local_task(task, max_steps, verbose, max_history_chars):
        return {"status": "OK", "answer": "ok", "steps": 1, "history_capped": False, "pending": fake_pending}

    monkeypatch.setattr(l, "ensure", lambda profile: None)
    monkeypatch.setattr(l, "local_task", fake_local_task)

    result = l.run_task("task", max_steps=14)

    assert result["pending"] is fake_pending


def test_run_task_passes_pending_through_on_escalation(monkeypatch):
    fake_pending = [{"tool": "replace_lines", "args": {"path": "y"}, "fingerprint": None}]
    calls = {"n": 0}

    def fake_local_task(task, max_steps, verbose, max_history_chars):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"status": "MAX_STEPS", "answer": "no terminé", "history_capped": False, "pending": []}
        return {"status": "OK", "answer": "ok", "steps": 1, "history_capped": False, "pending": fake_pending}

    monkeypatch.setattr(l, "ensure", lambda profile: None)
    monkeypatch.setattr(l, "local_task", fake_local_task)

    result = l.run_task("task", max_steps=14)

    assert result["pending"] is fake_pending


# --- apply_pending: end-to-end, the assertion that matters ---
# The whole feature exists so that approved bytes and written bytes are the
# same object: capture a dry-run replace_lines via a real local_task run,
# then replay it with apply_pending, and check the file matches the
# captured text at the captured range exactly.

def test_apply_pending_end_to_end_byte_identical(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\nd\n")
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "replace_lines", "args": {"path": "sample.txt", "start_line": 2, "end_line": 3, "text": "X\nY\nZ"}},
    ))

    result = l.local_task("task", max_steps=3)
    assert f.read_text() == "a\nb\nc\nd\n"  # dry run must not have written

    applied = l.apply_pending(result["pending"])

    assert f.read_text() == "a\nX\nY\nZ\nd\n"
    assert applied == [{
        "tool": "replace_lines", "path": "sample.txt", "applied": True,
        "result": applied[0]["result"],
    }]
    assert "X" in applied[0]["result"]
    assert result["pending"] == []  # consumed


def test_apply_pending_refuses_when_file_changed_since_dry_run(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\nd\n")
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "replace_lines", "args": {"path": "sample.txt", "start_line": 2, "end_line": 3, "text": "X"}},
    ))

    result = l.local_task("task", max_steps=3)
    f.write_text("a\nb\nc\nCHANGED\n")  # modify the file behind apply_pending's back

    applied = l.apply_pending(result["pending"])

    assert applied == [{
        "tool": "replace_lines", "path": "sample.txt", "applied": False,
        "result": applied[0]["result"],
    }]
    assert "REFUSED" in applied[0]["result"]
    assert f.read_text() == "a\nb\nc\nCHANGED\n"  # nothing written
    assert result["pending"] == []  # still consumed -- can't be retried blind


def test_apply_pending_bottom_up_multi_edit_same_file(tmp_path, monkeypatch):
    """Two range edits on the same file, captured in the same dry-run batch:
    a naive ascending or per-item-staleness-checked apply would either shift
    the second edit's target lines or falsely refuse it. Applied correctly
    (grouped fingerprint check + descending order), both land correctly.
    """
    monkeypatch.setattr(t, "ROOT", tmp_path)
    f = tmp_path / "sample.txt"
    f.write_text("1\n2\n3\n4\n5\n")
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "replace_lines", "args": {"path": "sample.txt", "start_line": 2, "end_line": 2, "text": "TWO\nTWO_B"}},
        {"tool": "replace_lines", "args": {"path": "sample.txt", "start_line": 4, "end_line": 4, "text": "FOUR"}},
    ))

    result = l.local_task("task", max_steps=3)
    assert len(result["pending"]) == 2

    applied = l.apply_pending(result["pending"])

    assert all(a["applied"] for a in applied)
    assert f.read_text() == "1\nTWO\nTWO_B\n3\nFOUR\n5\n"


def test_apply_pending_write_file_conflict_with_range_edit_on_same_file(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    pending = [
        {"tool": "write_file", "args": {"path": "sample.txt", "content": "whole new file\n"}, "fingerprint": t._fingerprint("sample.txt")},
        {"tool": "replace_lines", "args": {"path": "sample.txt", "start_line": 2, "end_line": 2, "text": "X"}, "fingerprint": t._fingerprint("sample.txt")},
    ]

    applied = l.apply_pending(pending)

    assert all(not a["applied"] for a in applied)
    assert all("REFUSED" in a["result"] for a in applied)
    assert f.read_text() == "a\nb\nc\n"  # nothing written
    assert pending == []


# --- apply_pending: insert_lines round trip ---

def test_apply_pending_insert_lines_end_to_end_byte_identical(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "insert_lines", "args": {"path": "sample.txt", "after_line": 1, "text": "X\nY"}},
    ))

    result = l.local_task("task", max_steps=3)
    assert f.read_text() == "a\nb\nc\n"  # dry run must not have written

    applied = l.apply_pending(result["pending"])

    assert f.read_text() == "a\nX\nY\nb\nc\n"
    assert applied == [{
        "tool": "insert_lines", "path": "sample.txt", "applied": True,
        "result": applied[0]["result"],
    }]
    assert result["pending"] == []


def test_apply_pending_insert_lines_and_replace_lines_bottom_up_ordering(tmp_path, monkeypatch):
    """insert_lines(after_line=4) and replace_lines(start_line=2, end_line=2) on
    the same file: applying the insert first (higher anchor) leaves the
    replace's captured line numbers valid; applying the replace first would
    shift line 4 before the insert runs against it.
    """
    monkeypatch.setattr(t, "ROOT", tmp_path)
    f = tmp_path / "sample.txt"
    f.write_text("1\n2\n3\n4\n5\n")
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "replace_lines", "args": {"path": "sample.txt", "start_line": 2, "end_line": 2, "text": "TWO\nTWO_B"}},
        {"tool": "insert_lines", "args": {"path": "sample.txt", "after_line": 4, "text": "INSERTED"}},
    ))

    result = l.local_task("task", max_steps=3)
    assert len(result["pending"]) == 2

    applied = l.apply_pending(result["pending"])

    assert all(a["applied"] for a in applied)
    assert f.read_text() == "1\nTWO\nTWO_B\n3\n4\nINSERTED\n5\n"


def test_insert_lines_not_exposed_via_apply_pending_bypass():
    assert "apply_pending" not in t.SYSTEM
    assert "apply_pending" not in t.TOOLS
    assert "insert_lines" in t.SYSTEM
    assert "insert_lines" in t.TOOLS


# --- solve: verification-and-retry layer over run_task ---

_BASE_RUN_TASK_RESULT = {
    "status": "OK", "answer": "42", "steps": 2, "history_capped": False,
    "tool_calls": [], "pending": [], "profile": "fast",
}


def test_solve_verdict_supported_no_retry(monkeypatch):
    monkeypatch.setattr(l, "run_task", _fake_run_task_sequence(_BASE_RUN_TASK_RESULT))
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "read_file", "args": {"path": "x.txt"}},
        {"done": True, "answer": "SUPPORTED"},
    ))
    monkeypatch.setattr(l, "TOOLS", {"read_file": lambda **kw: "file contents"})

    result = l.solve("task")

    assert result["verification"] == {
        "attempted": True, "tool": "read_file", "args": {"path": "x.txt"},
        "output": "file contents", "verdict": "supported", "error": None,
    }
    assert result["retried"] is False
    assert result["first_attempt"] is None
    for k, v in _BASE_RUN_TASK_RESULT.items():
        assert result[k] == v


def test_solve_verdict_unsupported_retry_fires(monkeypatch):
    retry_result = {
        "status": "OK", "answer": "corrected", "steps": 3, "history_capped": False,
        "tool_calls": [], "pending": [], "profile": "fast",
    }
    monkeypatch.setattr(l, "run_task", _fake_run_task_sequence(_BASE_RUN_TASK_RESULT, retry_result))
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "read_file", "args": {"path": "x.txt"}},
        {"done": True, "answer": "UNSUPPORTED"},
    ))
    monkeypatch.setattr(l, "TOOLS", {"read_file": lambda **kw: "contradicting content"})

    result = l.solve("task")

    assert result["answer"] == "corrected"
    assert result["status"] == "OK"
    assert result["steps"] == 3
    assert result["verification"]["verdict"] == "unsupported"
    assert result["verification"]["output"] == "contradicting content"
    assert result["retried"] is True
    assert result["first_attempt"] == _BASE_RUN_TASK_RESULT


def test_solve_verification_tool_call_errors(monkeypatch):
    monkeypatch.setattr(l, "run_task", _fake_run_task_sequence(_BASE_RUN_TASK_RESULT))
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "read_file", "args": {"path": "missing.txt"}},
        {"done": True, "answer": "SUPPORTED"},
    ))

    def _raise(**kw):
        raise ValueError("no existe: missing.txt")

    monkeypatch.setattr(l, "TOOLS", {"read_file": _raise})

    result = l.solve("task")

    assert result["verification"]["output"] == "ERROR: no existe: missing.txt"
    assert result["verification"]["verdict"] == "supported"
    assert result["retried"] is False
    assert result["status"] == "OK"


def test_solve_retry_itself_failing(monkeypatch):
    failed_retry = {
        "status": "MAX_STEPS", "answer": "no terminé en los pasos permitidos",
        "history": "...", "history_capped": False, "tool_calls": [], "pending": [], "profile": "fast",
    }
    monkeypatch.setattr(l, "run_task", _fake_run_task_sequence(_BASE_RUN_TASK_RESULT, failed_retry))
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "read_file", "args": {"path": "x.txt"}},
        {"done": True, "answer": "UNSUPPORTED"},
    ))
    monkeypatch.setattr(l, "TOOLS", {"read_file": lambda **kw: "contradicting"})

    result = l.solve("task")

    assert result["status"] == "MAX_STEPS"
    assert result["answer"] == "no terminé en los pasos permitidos"
    assert result["retried"] is True
    assert result["first_attempt"] == _BASE_RUN_TASK_RESULT
    assert result["verification"]["verdict"] == "unsupported"
    assert "history" in result  # forwarded from the failed retry
    assert "steps" not in result  # MAX_STEPS never sets steps -- pre-existing local_task behavior


def test_solve_skips_verification_when_first_run_not_ok(monkeypatch):
    not_ok_result = {
        "status": "MAX_STEPS", "answer": "no terminé en los pasos permitidos",
        "history": "...", "history_capped": False, "tool_calls": [], "pending": [], "profile": "fast",
    }
    calls = {"n": 0}

    def _fake_run_task(task, max_steps=14):
        calls["n"] += 1
        return not_ok_result

    def _fail_llm_json(*a, **k):
        raise AssertionError("llm_json must not be called when the first run did not finish OK")

    monkeypatch.setattr(l, "run_task", _fake_run_task)
    monkeypatch.setattr(l, "llm_json", _fail_llm_json)

    result = l.solve("task")

    assert calls["n"] == 1
    assert result["status"] == "MAX_STEPS"
    assert result["verification"] == {
        "attempted": False, "tool": None, "args": None, "output": None,
        "verdict": "not_attempted", "error": None,
    }
    assert result["retried"] is False
    assert result["first_attempt"] is None


def test_solve_malformed_verification_proposal_yields_unknown_verdict(monkeypatch):
    monkeypatch.setattr(l, "run_task", _fake_run_task_sequence(_BASE_RUN_TASK_RESULT))
    monkeypatch.setattr(l, "llm_json", lambda *a, **k: {"answer": "some raw thought blob", "raw_text": True})

    result = l.solve("task")

    assert result["verification"]["verdict"] == "unknown"
    assert result["verification"]["error"] is not None
    assert result["retried"] is False
    assert result["first_attempt"] is None
    assert result["answer"] == "42"


def test_solve_verification_runtime_error_yields_unknown_verdict(monkeypatch):
    monkeypatch.setattr(l, "run_task", _fake_run_task_sequence(_BASE_RUN_TASK_RESULT))

    def _raise(*a, **k):
        raise RuntimeError("llama-server unreachable")

    monkeypatch.setattr(l, "llm_json", _raise)

    result = l.solve("task")

    assert result["verification"]["verdict"] == "unknown"
    assert "llama-server unreachable" in result["verification"]["error"]
    assert result["retried"] is False
    assert result["answer"] == "42"


def test_solve_unknown_verification_tool_proposed(monkeypatch):
    monkeypatch.setattr(l, "run_task", _fake_run_task_sequence(_BASE_RUN_TASK_RESULT))
    monkeypatch.setattr(l, "llm_json", _fake_llm_json_sequence(
        {"tool": "nonexistent_tool", "args": {}},
        {"done": True, "answer": "SUPPORTED"},
    ))
    monkeypatch.setattr(l, "TOOLS", {"read_file": lambda **kw: "x"})

    result = l.solve("task")

    assert "herramienta desconocida" in result["verification"]["output"]
    assert result["verification"]["verdict"] == "supported"
    assert result["retried"] is False
