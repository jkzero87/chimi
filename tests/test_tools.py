"""Tests for agent/tools.py. No running llama-server required. Every test's
ROOT is monkeypatched to pytest's tmp_path, so nothing is written outside it.
"""
import pytest

from agent import tools as t


@pytest.fixture(autouse=True)
def sandbox_root(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    monkeypatch.setattr(t, "MAX_CHARS", 4000)
    monkeypatch.setattr(t, "GREP_MAX_MATCHES", 200)
    monkeypatch.setattr(t, "DELETE_REVIEW_MAX_LINES", 50)


# --- security: run_safe_bash ---

def test_ls_allowed():
    result = t.run_safe_bash("ls")
    assert result.startswith("exit=0")


def test_semicolon_separator_rejected():
    result = t.run_safe_bash("ls; echo PWNED")
    assert result.startswith("RECHAZADO")


def test_and_rm_rejected():
    result = t.run_safe_bash("ls && rm -rf /tmp/x")
    assert result.startswith("RECHAZADO")


def test_redirection_rejected():
    result = t.run_safe_bash("cat foo > bar")
    assert result.startswith("RECHAZADO")


def test_substitution_rejected():
    result = t.run_safe_bash("echo $(whoami)")
    assert result.startswith("RECHAZADO")


def test_stderr_to_devnull_allowed(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    result = t.run_safe_bash("find . -name '*.py' 2>/dev/null")
    assert not result.startswith("RECHAZADO")
    assert result.startswith("exit=")


def test_stderr_to_stdout_allowed():
    result = t.run_safe_bash("ls 2>&1")
    assert not result.startswith("RECHAZADO")
    assert result.startswith("exit=")


def test_redirection_to_file_still_rejected():
    result = t.run_safe_bash("ls > /tmp/x")
    assert result.startswith("RECHAZADO")


def test_pipe_of_two_safe_commands_allowed(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    result = t.run_safe_bash("find . -name '*.py' | head -3")
    assert not result.startswith("RECHAZADO")
    assert result.startswith("exit=")


# --- security: per-command restrictions on find/git/docker/systemctl ---

def test_find_exec_rejected():
    result = t.run_safe_bash("find . -exec sh -c 'rm -rf /' \\;")
    assert result.startswith("RECHAZADO")


def test_find_execdir_rejected():
    result = t.run_safe_bash("find . -execdir sh -c 'echo pwned' \\;")
    assert result.startswith("RECHAZADO")


def test_find_ok_rejected():
    result = t.run_safe_bash("find . -ok rm {} \\;")
    assert result.startswith("RECHAZADO")


def test_find_okdir_rejected():
    result = t.run_safe_bash("find . -okdir rm {} \\;")
    assert result.startswith("RECHAZADO")


def test_find_delete_rejected():
    result = t.run_safe_bash("find . -name '*.txt' -delete")
    assert result.startswith("RECHAZADO")


def test_find_fprintf_rejected():
    result = t.run_safe_bash("find . -fprintf /tmp/out '%p\\n'")
    assert result.startswith("RECHAZADO")


def test_find_legitimate_use_allowed(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    result = t.run_safe_bash("find . -name '*.py'")
    assert not result.startswith("RECHAZADO")


def test_git_dash_c_rejected(tmp_path):
    result = t.run_safe_bash("git -c core.pager='sh -c whoami' log")
    assert result.startswith("RECHAZADO")


def test_git_exec_path_rejected(tmp_path):
    result = t.run_safe_bash("git --exec-path=/tmp/evil status")
    assert result.startswith("RECHAZADO")


def test_git_unlisted_subcommand_rejected(tmp_path):
    result = t.run_safe_bash("git push origin main")
    assert result.startswith("RECHAZADO")


def test_git_log_allowed(tmp_path):
    result = t.run_safe_bash("git log --oneline")
    assert not result.startswith("RECHAZADO")


def test_git_global_flag_before_subcommand_allowed(tmp_path):
    result = t.run_safe_bash("git --no-pager log --oneline")
    assert not result.startswith("RECHAZADO")


def test_git_global_flag_before_unlisted_subcommand_rejected(tmp_path):
    result = t.run_safe_bash("git --no-pager push")
    assert result.startswith("RECHAZADO")


def test_git_dash_c_rejected_even_with_global_flag(tmp_path):
    result = t.run_safe_bash("git -c core.pager=sh --no-pager log")
    assert result.startswith("RECHAZADO")


def test_docker_run_bind_mount_rejected():
    result = t.run_safe_bash("docker run -v /:/host busybox sh")
    assert result.startswith("RECHAZADO")


def test_docker_ps_allowed():
    result = t.run_safe_bash("docker ps")
    assert not result.startswith("RECHAZADO")


def test_systemctl_start_rejected():
    result = t.run_safe_bash("systemctl start suach-executor")
    assert result.startswith("RECHAZADO")


def test_systemctl_stop_rejected():
    result = t.run_safe_bash("systemctl stop suach-executor")
    assert result.startswith("RECHAZADO")


def test_systemctl_restart_rejected():
    result = t.run_safe_bash("systemctl restart suach-executor")
    assert result.startswith("RECHAZADO")


def test_systemctl_enable_rejected():
    result = t.run_safe_bash("systemctl enable suach-executor")
    assert result.startswith("RECHAZADO")


def test_systemctl_disable_rejected():
    result = t.run_safe_bash("systemctl disable suach-executor")
    assert result.startswith("RECHAZADO")


def test_systemctl_status_allowed():
    result = t.run_safe_bash("systemctl status suach-executor")
    assert not result.startswith("RECHAZADO")


def test_systemctl_is_active_allowed():
    result = t.run_safe_bash("systemctl is-active suach-executor")
    assert not result.startswith("RECHAZADO")


# --- sandbox: _safe ---

def test_safe_outside_root_raises():
    with pytest.raises(ValueError, match="fuera del sandbox"):
        t._safe("/")


def test_safe_nonexistent_raises_and_mentions_root(tmp_path):
    with pytest.raises(ValueError) as exc:
        t._safe("no_existo_123.txt")
    assert str(tmp_path) in str(exc.value)


# --- tool contracts ---

def test_read_file_line_range(tmp_path):
    (tmp_path / "sample.txt").write_text("\n".join(f"line{i}" for i in range(1, 11)) + "\n")
    result = t.read_file("sample.txt", start_line=3, end_line=5)
    assert result == "3: line3\n4: line4\n5: line5"


def test_read_file_truncation_notice(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "MAX_CHARS", 50)
    (tmp_path / "big.txt").write_text("x" * 500)
    result = t.read_file("big.txt")
    assert result.endswith("\n[TRUNCADO en 4000 chars. Usa start_line y end_line para leer un rango]")
    assert len(result.split("\n[TRUNCADO")[0]) == 50


def test_grep_files_truncation_notice(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "GREP_MAX_MATCHES", 3)
    (tmp_path / "many.txt").write_text("\n".join(f"needle {i}" for i in range(10)) + "\n")
    result = t.grep_files("needle", ".")
    assert result.endswith("\n[RESULTADO TRUNCADO: puede haber mas coincidencias]")


# --- write_file ---

def test_write_file_dry_run_does_not_create(tmp_path):
    result = t.write_file("new.txt", "hello\n", dry_run=True)
    assert not (tmp_path / "new.txt").exists()
    assert "hello" in result


def test_write_file_dry_run_false_creates_and_backs_up(tmp_path):
    existing = tmp_path / "existing.txt"
    existing.write_text("old\n")
    result = t.write_file("existing.txt", "new\n", dry_run=False)
    assert existing.read_text() == "new\n"
    backups = list(tmp_path.glob("existing.txt.bak_*"))
    assert len(backups) == 1
    assert backups[0].read_text() == "old\n"
    assert "[backup:" in result


def test_write_file_refuses_invalid_python(tmp_path):
    result = t.write_file("bad.py", "def broken(:\n", dry_run=False)
    assert result.startswith("RECHAZADO")
    assert not (tmp_path / "bad.py").exists()


def test_write_file_outside_root_raises():
    with pytest.raises(ValueError, match="fuera del sandbox"):
        t.write_file("/etc/pwned.txt", "x", dry_run=True)


# --- delete_lines ---

def test_delete_lines_dry_run_does_not_modify(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\nd\n")
    result = t.delete_lines("sample.txt", 2, 3, dry_run=True)
    assert f.read_text() == "a\nb\nc\nd\n"
    assert "b" in result


def test_delete_lines_out_of_range_names_line_count(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    n = len(f.read_text().split("\n"))
    result = t.delete_lines("sample.txt", 1, 99, dry_run=True)
    assert result.startswith("RECHAZADO")
    assert str(n) in result


def test_delete_lines_refuses_invalid_python_result(tmp_path):
    f = tmp_path / "bad.py"
    f.write_text("def foo():\n    return 1\n")
    result = t.delete_lines("bad.py", 2, 2, dry_run=False)
    assert result.startswith("RECHAZADO")
    assert f.read_text() == "def foo():\n    return 1\n"


def test_delete_lines_dry_run_false_removes_range_and_backs_up(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\nd\n")
    t.delete_lines("sample.txt", 2, 3, dry_run=False)
    assert f.read_text() == "a\nd\n"
    backups = list(tmp_path.glob("sample.txt.bak_*"))
    assert len(backups) == 1
    assert backups[0].read_text() == "a\nb\nc\nd\n"


# --- delete_lines: escalation policy (backlog item 5) ---

def test_delete_lines_clean_single_function_still_applies(tmp_path):
    f = tmp_path / "clean.py"
    f.write_text("def foo():\n    return 1\nx = 2\n")
    result = t.delete_lines("clean.py", 1, 2, dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == "x = 2\n"
    assert list(tmp_path.glob("clean.py.bak_*"))


def test_delete_lines_range_spanning_def_and_assignment_refused(tmp_path):
    f = tmp_path / "spans.py"
    original = "def foo():\n    return 1\nx = 2\n"
    f.write_text(original)
    result = t.delete_lines("spans.py", 1, 3, dry_run=False)
    assert result.startswith("RECHAZADO")
    assert f.read_text() == original
    assert not list(tmp_path.glob("spans.py.bak_*"))


def test_delete_lines_partial_function_coverage_refused(tmp_path):
    f = tmp_path / "partial.py"
    original = "def foo():\n    a = 1\n    b = 2\n    return a + b\n"
    f.write_text(original)
    result = t.delete_lines("partial.py", 2, 3, dry_run=False)
    assert result.startswith("RECHAZADO")
    assert f.read_text() == original
    assert not list(tmp_path.glob("partial.py.bak_*"))


def test_delete_lines_oversized_but_structurally_clean_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "DELETE_REVIEW_MAX_LINES", 3)
    f = tmp_path / "big.py"
    original = "def foo():\n    a = 1\n    b = 2\n    return a + b\n"
    f.write_text(original)
    result = t.delete_lines("big.py", 1, 4, dry_run=False)
    assert result.startswith("RECHAZADO")
    assert f.read_text() == original
    assert not list(tmp_path.glob("big.py.bak_*"))


def test_delete_lines_override_allows_refused_deletion(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "DELETE_REVIEW_MAX_LINES", 3)
    f = tmp_path / "big.py"
    f.write_text("def foo():\n    a = 1\n    b = 2\n    return a + b\n")
    result = t.delete_lines("big.py", 1, 4, dry_run=False, override=True)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == ""
    assert list(tmp_path.glob("big.py.bak_*"))


def test_delete_lines_oversized_non_python_file_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "DELETE_REVIEW_MAX_LINES", 3)
    f = tmp_path / "big.txt"
    original = "a\nb\nc\nd\ne\n"
    f.write_text(original)
    result = t.delete_lines("big.txt", 1, 4, dry_run=False)
    assert result.startswith("RECHAZADO")
    assert f.read_text() == original
    assert not list(tmp_path.glob("big.txt.bak_*"))


def test_delete_lines_dry_run_unaffected_by_escalation_policy(tmp_path):
    f = tmp_path / "spans.py"
    original = "def foo():\n    return 1\nx = 2\n"
    f.write_text(original)
    result = t.delete_lines("spans.py", 1, 3, dry_run=True)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == original


def test_delete_lines_override_not_exposed_to_model():
    assert "override" not in t.SYSTEM
    assert "delete_lines(path, start_line, end_line, dry_run)" in t.SYSTEM


# --- replace_lines ---

def test_replace_lines_mid_file_leaves_rest_untouched(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\nd\ne\n")
    result = t.replace_lines("sample.txt", 2, 3, "X\nY\nZ", dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == "a\nX\nY\nZ\nd\ne\n"
    backups = list(tmp_path.glob("sample.txt.bak_*"))
    assert len(backups) == 1
    assert backups[0].read_text() == "a\nb\nc\nd\ne\n"


def test_replace_lines_empty_text_deletes_range(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\nd\n")
    result = t.replace_lines("sample.txt", 2, 3, "", dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == "a\nd\n"


def test_replace_lines_dry_run_returns_diff_and_writes_nothing(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\nd\n")
    result = t.replace_lines("sample.txt", 2, 3, "X", dry_run=True)
    assert f.read_text() == "a\nb\nc\nd\n"
    assert "X" in result
    assert not list(tmp_path.glob("sample.txt.bak_*"))


def test_replace_lines_refuses_invalid_python_result(tmp_path):
    f = tmp_path / "bad.py"
    f.write_text("def foo():\n    return 1\n")
    result = t.replace_lines("bad.py", 2, 2, "    return (", dry_run=False)
    assert result.startswith("RECHAZADO")
    assert f.read_text() == "def foo():\n    return 1\n"


def test_replace_lines_oversized_removal_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "DELETE_REVIEW_MAX_LINES", 3)
    f = tmp_path / "big.txt"
    original = "a\nb\nc\nd\ne\n"
    f.write_text(original)
    result = t.replace_lines("big.txt", 1, 4, "X", dry_run=False)
    assert result.startswith("RECHAZADO")
    assert f.read_text() == original
    assert not list(tmp_path.glob("big.txt.bak_*"))


def test_replace_lines_out_of_range_names_line_count(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    n = len(f.read_text().split("\n"))
    result = t.replace_lines("sample.txt", 1, 99, "X", dry_run=True)
    assert result.startswith("RECHAZADO")
    assert str(n) in result


def test_replace_lines_trailing_newline_does_not_insert_blank_line(tmp_path):
    f = tmp_path / "ten.txt"
    original = "".join(f"L{i}\n" for i in range(1, 11))  # L1..L10, 10 lines
    f.write_text(original)
    result = t.replace_lines("ten.txt", 4, 5, "NUEVA A\nNUEVA B\n", dry_run=False)
    assert not result.startswith("RECHAZADO")
    expected = "L1\nL2\nL3\nNUEVA A\nNUEVA B\nL6\nL7\nL8\nL9\nL10\n"
    assert f.read_text() == expected
    assert len(f.read_text().split("\n")) == len(original.split("\n"))


def test_replace_lines_no_trailing_newline_same_result_as_with_one(tmp_path):
    f = tmp_path / "ten.txt"
    original = "".join(f"L{i}\n" for i in range(1, 11))
    f.write_text(original)
    result = t.replace_lines("ten.txt", 4, 5, "NUEVA A\nNUEVA B", dry_run=False)
    assert not result.startswith("RECHAZADO")
    expected = "L1\nL2\nL3\nNUEVA A\nNUEVA B\nL6\nL7\nL8\nL9\nL10\n"
    assert f.read_text() == expected


def test_replace_lines_empty_string_leaves_no_blank_line(tmp_path):
    f = tmp_path / "ten.txt"
    original = "".join(f"L{i}\n" for i in range(1, 11))
    f.write_text(original)
    result = t.replace_lines("ten.txt", 4, 5, "", dry_run=False)
    assert not result.startswith("RECHAZADO")
    expected = "L1\nL2\nL3\nL6\nL7\nL8\nL9\nL10\n"
    assert f.read_text() == expected


def test_replace_lines_single_line_replacement_keeps_file_length(tmp_path):
    f = tmp_path / "three.txt"
    original = "a\nb\nc\n"
    f.write_text(original)
    result = t.replace_lines("three.txt", 2, 2, "X\n", dry_run=False)
    assert not result.startswith("RECHAZADO")
    expected = "a\nX\nc\n"
    assert f.read_text() == expected
    assert len(f.read_text().split("\n")) == len(original.split("\n"))


def test_replace_lines_partial_function_replacement_allowed(tmp_path):
    """No structural single-def gate: unlike delete_lines, a range covering
    only part of a function body is allowed.
    """
    f = tmp_path / "partial.py"
    original = "def foo():\n    a = 1\n    b = 2\n    return a + b\n"
    f.write_text(original)
    result = t.replace_lines("partial.py", 2, 3, "    a = 10\n    b = 20", dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == "def foo():\n    a = 10\n    b = 20\n    return a + b\n"


def test_replace_lines_registered_in_system_prompt():
    assert "replace_lines(path, start_line, end_line, text, dry_run)" in t.SYSTEM


# --- insert_lines ---

def test_insert_lines_at_top(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    result = t.insert_lines("sample.txt", 0, "X\nY", dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == "X\nY\na\nb\nc\n"
    backups = list(tmp_path.glob("sample.txt.bak_*"))
    assert len(backups) == 1
    assert backups[0].read_text() == "a\nb\nc\n"


def test_insert_lines_at_end_of_file(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    result = t.insert_lines("sample.txt", 3, "X\nY", dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == "a\nb\nc\nX\nY\n"


def test_insert_lines_mid_file(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\nd\n")
    result = t.insert_lines("sample.txt", 2, "X\nY", dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == "a\nb\nX\nY\nc\nd\n"


def test_insert_lines_deletes_nothing(tmp_path):
    f = tmp_path / "sample.txt"
    original = "a\nb\nc\nd\n"
    f.write_text(original)
    t.insert_lines("sample.txt", 2, "X", dry_run=False)
    result = f.read_text()
    for line in original.split("\n"):
        if line:
            assert line in result


def test_insert_lines_trailing_newline_does_not_insert_blank_line(tmp_path):
    f = tmp_path / "ten.txt"
    original = "".join(f"L{i}\n" for i in range(1, 6))  # L1..L5
    f.write_text(original)
    result = t.insert_lines("ten.txt", 2, "NUEVA A\nNUEVA B\n", dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == "L1\nL2\nNUEVA A\nNUEVA B\nL3\nL4\nL5\n"


def test_insert_lines_no_trailing_newline_same_result_as_with_one(tmp_path):
    f = tmp_path / "ten.txt"
    original = "".join(f"L{i}\n" for i in range(1, 6))
    f.write_text(original)
    result = t.insert_lines("ten.txt", 2, "NUEVA A\nNUEVA B", dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == "L1\nL2\nNUEVA A\nNUEVA B\nL3\nL4\nL5\n"


def test_insert_lines_empty_text_is_a_no_op_on_content(tmp_path):
    f = tmp_path / "sample.txt"
    original = "a\nb\nc\n"
    f.write_text(original)
    result = t.insert_lines("sample.txt", 1, "", dry_run=False)
    assert not result.startswith("RECHAZADO")
    assert f.read_text() == original


def test_insert_lines_dry_run_does_not_write(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    result = t.insert_lines("sample.txt", 1, "X", dry_run=True)
    assert f.read_text() == "a\nb\nc\n"
    assert "X" in result
    assert not list(tmp_path.glob("sample.txt.bak_*"))


def test_insert_lines_out_of_range_names_line_count(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a\nb\nc\n")
    n = len(f.read_text().split("\n"))
    result = t.insert_lines("sample.txt", 99, "X", dry_run=True)
    assert result.startswith("RECHAZADO")
    assert str(n) in result


def test_insert_lines_refuses_invalid_python_result(tmp_path):
    f = tmp_path / "bad.py"
    f.write_text("def foo():\n    return 1\n")
    result = t.insert_lines("bad.py", 1, "    def broken(:", dry_run=False)
    assert result.startswith("RECHAZADO")
    assert f.read_text() == "def foo():\n    return 1\n"


def test_insert_lines_oversized_insertion_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "DELETE_REVIEW_MAX_LINES", 3)
    f = tmp_path / "sample.txt"
    original = "a\nb\n"
    f.write_text(original)
    result = t.insert_lines("sample.txt", 1, "X\nY\nZ\nW", dry_run=False)
    assert result.startswith("RECHAZADO")
    assert f.read_text() == original
    assert not list(tmp_path.glob("sample.txt.bak_*"))


def test_insert_lines_registered_in_system_prompt():
    assert "insert_lines(path, after_line, text, dry_run)" in t.SYSTEM


# --- edit-region notes: blank-run / zero-gap (shared by insert_lines and
# replace_lines via _diff_result/_edit_notes) ---

def test_insert_lines_note_on_blank_run_dry_run(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("def foo():\n    return 1\n\n\ndef bar():\n    return 2\n")
    result = t.insert_lines("sample.py", 4, "\n\ndef baz():\n    return 3\n\n\n", dry_run=True)
    assert "note: 4 consecutive blank lines at 3-6" in result
    assert f.read_text() == "def foo():\n    return 1\n\n\ndef bar():\n    return 2\n"


def test_insert_lines_note_on_blank_run_applied(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("def foo():\n    return 1\n\n\ndef bar():\n    return 2\n")
    result = t.insert_lines("sample.py", 4, "\n\ndef baz():\n    return 3\n\n\n", dry_run=False)
    assert "note: 4 consecutive blank lines at 3-6" in result
    assert f.read_text() == (
        "def foo():\n    return 1\n\n\n\n\ndef baz():\n    return 3\n\n\ndef bar():\n    return 2\n"
    )


def test_replace_lines_note_on_blank_run_dry_run(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("def foo():\n    pass\n\ndef bar():\n    pass\n")
    result = t.replace_lines("sample.py", 2, 2, "    pass\n\n\n", dry_run=True)
    assert "note: 3 consecutive blank lines at 3-5" in result
    assert f.read_text() == "def foo():\n    pass\n\ndef bar():\n    pass\n"


def test_replace_lines_note_on_blank_run_applied(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("def foo():\n    pass\n\ndef bar():\n    pass\n")
    result = t.replace_lines("sample.py", 2, 2, "    pass\n\n\n", dry_run=False)
    assert "note: 3 consecutive blank lines at 3-5" in result
    assert f.read_text() == "def foo():\n    pass\n\n\n\ndef bar():\n    pass\n"


def test_insert_lines_boundary_exactly_two_blanks_no_note(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("def foo():\n    return 1\n\n\ndef bar():\n    return 2\n")
    result = t.insert_lines("sample.py", 2, "\n\ndef baz():\n    return 3", dry_run=True)
    assert "note:" not in result
    assert f.read_text() == "def foo():\n    return 1\n\n\ndef bar():\n    return 2\n"


def test_replace_lines_boundary_exactly_two_blanks_no_note(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("def foo():\n    return 1\n\n\ndef bar():\n    return 2\n")
    result = t.replace_lines("sample.py", 1, 2, "def foo():\n    return 100", dry_run=True)
    assert "note:" not in result
    assert f.read_text() == "def foo():\n    return 1\n\n\ndef bar():\n    return 2\n"


def test_insert_lines_note_on_zero_gap(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("def foo():\n    return 1\n\n\ndef bar():\n    return 2\n")
    result = t.insert_lines("sample.py", 4, "def baz():\n    return 3", dry_run=True)
    assert "note: no blank line between defs at 6 and 7" in result


def test_replace_lines_note_on_zero_gap(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("def foo():\n    return 1\n\ndef bar():\n    return 2\n")
    result = t.replace_lines("sample.py", 3, 3, "", dry_run=True)
    assert "note: no blank line between defs at 2 and 3" in result


def test_zero_gap_note_not_triggered_for_nested_defs(tmp_path):
    """Methods inside a class are not module-level; sitting zero blank lines
    apart is not the bug this note targets, so it must stay silent even when
    the edit directly borders that (nested) boundary.
    """
    f = tmp_path / "nested.py"
    f.write_text("class C:\n    def a(self):\n        return 1\n    def b(self):\n        return 2\n")
    result = t.replace_lines("nested.py", 3, 3, "        return 100", dry_run=True)
    assert "note:" not in result


def test_zero_gap_note_windowed_to_edit(tmp_path):
    """A pre-existing zero-gap elsewhere in the file must not be attributed
    to an unrelated edit far away from it.
    """
    f = tmp_path / "far.py"
    f.write_text(
        "def a():\n    return 1\ndef b():\n    return 2\n\n\n"
        "def c():\n    return 3\n\n\ndef d():\n    return 4\n"
    )
    result = t.replace_lines("far.py", 12, 12, "    return 400", dry_run=True)
    assert "note:" not in result


def test_blank_run_note_applies_to_non_python_files_zero_gap_does_not(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("alpha\nbeta\n\n\ndef looks_like_code():\n    pass\n")
    result = t.insert_lines("notes.txt", 2, "\n\n", dry_run=True)
    assert "note: 4 consecutive blank lines at 3-6" in result
    assert "blank line between defs" not in result


# --- check_syntax ---

def test_check_syntax_valid(tmp_path):
    (tmp_path / "ok.py").write_text("x = 1\ny = 2\n")
    result = t.check_syntax("ok.py")
    assert result.startswith("OK")


def test_check_syntax_invalid_reports_line(tmp_path):
    (tmp_path / "bad.py").write_text("def broken(:\n    pass\n")
    result = t.check_syntax("bad.py")
    assert "line 1" in result


def test_check_syntax_non_python_refused(tmp_path):
    (tmp_path / "notes.txt").write_text("hello\n")
    result = t.check_syntax("notes.txt")
    assert "not a .py file" in result


# --- function_ranges ---

_FUNCTION_RANGES_FIXTURE = "\n".join([
    "def thing():",              # 1
    "    return 1",              # 2
    "",                          # 3
    "",                          # 4
    "@decorator",                # 5
    "def thing():",              # 6
    "    return 2",              # 7
    "",                          # 8
    "",                          # 9
    "_orig_thing = thing",       # 10
    "",                          # 11
    "",                          # 12
    "def thing():",              # 13
    "    return _orig_thing() + 1",  # 14
    "",                          # 15
    "",                          # 16
    "class Foo:",                # 17
    "    def thing(self):",      # 18
    "        return 99",         # 19
    "",                          # 20
    "",                          # 21
    "def outer():",              # 22
    "    def thing():",          # 23
    "        return 100",        # 24
    "    return thing",          # 25
]) + "\n"


def _entry_line(result, range_marker):
    for line in result.splitlines():
        if range_marker in line:
            return line
    raise AssertionError(f"no line containing {range_marker!r} in:\n{result}")


def test_function_ranges_three_definitions_in_file_order(tmp_path):
    (tmp_path / "fixture.py").write_text(_FUNCTION_RANGES_FIXTURE)
    result = t.function_ranges("fixture.py", "thing")

    first = _entry_line(result, "1-2")
    second = _entry_line(result, "5-7")
    third = _entry_line(result, "13-14")

    assert result.index(first) < result.index(second) < result.index(third)


def test_function_ranges_only_last_is_live(tmp_path):
    (tmp_path / "fixture.py").write_text(_FUNCTION_RANGES_FIXTURE)
    result = t.function_ranges("fixture.py", "thing")

    assert "live=False" in _entry_line(result, "1-2")
    assert "live=False" in _entry_line(result, "5-7")
    assert "live=True" in _entry_line(result, "13-14")


def test_function_ranges_decorated_start_is_decorator_line(tmp_path):
    (tmp_path / "fixture.py").write_text(_FUNCTION_RANGES_FIXTURE)
    result = t.function_ranges("fixture.py", "thing")
    # decorator is on line 5, def on line 6 -- start_line must be 5, not 6
    assert "5-7" in result
    assert "6-7" not in result


def test_function_ranges_calls_orig(tmp_path):
    (tmp_path / "fixture.py").write_text(_FUNCTION_RANGES_FIXTURE)
    result = t.function_ranges("fixture.py", "thing")

    assert "_orig_thing" in _entry_line(result, "13-14")
    assert "_orig_thing" not in _entry_line(result, "1-2")
    assert "_orig_thing" not in _entry_line(result, "5-7")


def test_function_ranges_orig_assignment_line(tmp_path):
    (tmp_path / "fixture.py").write_text(_FUNCTION_RANGES_FIXTURE)
    result = t.function_ranges("fixture.py", "thing")
    assert "line 10" in result
    assert "_orig_thing = thing" in result


def test_function_ranges_ignores_nested_definitions(tmp_path):
    (tmp_path / "fixture.py").write_text(_FUNCTION_RANGES_FIXTURE)
    result = t.function_ranges("fixture.py", "thing")
    # class Foo's thing (18-19) and outer()'s nested thing (23-24) are not module-level
    assert "18-19" not in result
    assert "23-24" not in result
    assert result.count("live=") == 3


def test_function_ranges_no_such_name(tmp_path):
    (tmp_path / "fixture.py").write_text(_FUNCTION_RANGES_FIXTURE)
    result = t.function_ranges("fixture.py", "nonexistent")
    assert "no module-level definition" in result


def test_function_ranges_still_detects_orig_prefixed_alias(tmp_path):
    (tmp_path / "fixture.py").write_text(_FUNCTION_RANGES_FIXTURE)
    result = t.function_ranges("fixture.py", "thing")
    assert "_orig_thing" in _entry_line(result, "13-14")


# --- function_ranges: structural (non-name-based) alias detection ---

_ALIAS_FIXTURE = "\n".join([
    "def target():",              # 1
    "    return 1",               # 2
    "",                           # 3
    "old_f = target",             # 4
    "",                           # 5
    "SOME_CONSTANT = 42",         # 6
    "X = SOME_CONSTANT",          # 7
    "",                           # 8
    "def wrapper():",             # 9
    "    return old_f() + X()",   # 10
    "",                           # 11
    "def lonely():",              # 12
    "    return 2",               # 13
]) + "\n"


def test_function_ranges_detects_non_underscore_alias(tmp_path):
    (tmp_path / "fixture.py").write_text(_ALIAS_FIXTURE)

    calls = t.function_ranges("fixture.py", "wrapper")
    assert "old_f" in _entry_line(calls, "calls_aliases")

    assignment = t.function_ranges("fixture.py", "target")
    assert "line 4: old_f = target" in assignment


def test_function_ranges_constant_alias_not_reported(tmp_path):
    (tmp_path / "fixture.py").write_text(_ALIAS_FIXTURE)
    result = t.function_ranges("fixture.py", "wrapper")
    assert "X" not in _entry_line(result, "calls_aliases")


def test_function_ranges_no_aliases_reports_cleanly(tmp_path):
    (tmp_path / "fixture.py").write_text(_ALIAS_FIXTURE)
    result = t.function_ranges("fixture.py", "lonely")
    assert "calls_aliases=[]" in result
    assert "no module-level assignment found for 'lonely'" in result


# --- allowlist: cp, diff added; interpreters still rejected ---

def test_cp_allowed(tmp_path):
    (tmp_path / "a.txt").write_text("hi\n")
    result = t.run_safe_bash("cp a.txt b.txt")
    assert not result.startswith("RECHAZADO")
    assert (tmp_path / "b.txt").read_text() == "hi\n"


def test_diff_allowed(tmp_path):
    (tmp_path / "a.txt").write_text("hi\n")
    (tmp_path / "b.txt").write_text("hi\n")
    result = t.run_safe_bash("diff a.txt b.txt")
    assert not result.startswith("RECHAZADO")


def test_python3_still_rejected():
    result = t.run_safe_bash("python3 -c 'x'")
    assert result.startswith("RECHAZADO")


# --- allowlist: pip added, restricted to read-only subcommands ---

def test_pip_show_allowed():
    result = t.run_safe_bash("pip show pandas")
    assert not result.startswith("RECHAZADO")


def test_pip_list_allowed():
    result = t.run_safe_bash("pip list")
    assert not result.startswith("RECHAZADO")


def test_pip_install_rejected():
    result = t.run_safe_bash("pip install requests")
    assert result.startswith("RECHAZADO")


def test_pip_uninstall_rejected():
    result = t.run_safe_bash("pip uninstall requests")
    assert result.startswith("RECHAZADO")


def test_pip_download_rejected():
    result = t.run_safe_bash("pip download requests")
    assert result.startswith("RECHAZADO")


def test_pip_wheel_rejected():
    result = t.run_safe_bash("pip wheel requests")
    assert result.startswith("RECHAZADO")


# --- fetch_url: network gate (no real network; requests/socket monkeypatched) ---

class _FakeResponse:
    def __init__(self, status_code=200, headers=None, chunks=None, encoding="utf-8"):
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = chunks or []
        self.encoding = encoding
        self.closed = False

    def iter_content(self, chunk_size=8192):
        for c in self._chunks:
            yield c

    def close(self):
        self.closed = True


def _public_getaddrinfo_for(hostname, addr="93.184.216.34"):
    """Real getaddrinfo resolves numeric-literal hosts (127.0.0.1, 10.x, ...)
    locally without any network I/O, so only `hostname` needs faking.
    """
    real = t.socket.getaddrinfo

    def fake(host, *a, **k):
        if host == hostname:
            return [(t.socket.AF_INET, t.socket.SOCK_STREAM, 6, "", (addr, 0))]
        return real(host, *a, **k)

    return fake


def test_fetch_url_rejects_non_http_scheme():
    result = t.fetch_url("ftp://example.com/file")
    assert result.startswith("RECHAZADO")


def test_fetch_url_rejects_loopback_literal(monkeypatch):
    calls = []
    monkeypatch.setattr(t.requests, "get", lambda *a, **k: calls.append(1))
    result = t.fetch_url("http://127.0.0.1/secret")
    assert result.startswith("RECHAZADO")
    assert calls == []


def test_fetch_url_rejects_localhost_hostname(monkeypatch):
    calls = []
    monkeypatch.setattr(t.requests, "get", lambda *a, **k: calls.append(1))
    result = t.fetch_url("http://localhost/secret")
    assert result.startswith("RECHAZADO")
    assert calls == []


def test_fetch_url_rejects_private_10_range(monkeypatch):
    calls = []
    monkeypatch.setattr(t.requests, "get", lambda *a, **k: calls.append(1))
    result = t.fetch_url("http://10.1.2.3/internal")
    assert result.startswith("RECHAZADO")
    assert calls == []


def test_fetch_url_rejects_private_192_168_range(monkeypatch):
    calls = []
    monkeypatch.setattr(t.requests, "get", lambda *a, **k: calls.append(1))
    result = t.fetch_url("http://192.168.1.1/internal")
    assert result.startswith("RECHAZADO")
    assert calls == []


def test_fetch_url_rejects_link_local_range(monkeypatch):
    calls = []
    monkeypatch.setattr(t.requests, "get", lambda *a, **k: calls.append(1))
    result = t.fetch_url("http://169.254.169.254/latest/meta-data")
    assert result.startswith("RECHAZADO")
    assert calls == []


def test_fetch_url_rejects_redirect_to_loopback(monkeypatch):
    monkeypatch.setattr(t.socket, "getaddrinfo", _public_getaddrinfo_for("example.com"))

    def fake_get(url, **kwargs):
        assert kwargs.get("allow_redirects") is False
        return _FakeResponse(302, headers={"Location": "http://127.0.0.1/evil"})

    monkeypatch.setattr(t.requests, "get", fake_get)
    result = t.fetch_url("https://example.com/start")
    assert result.startswith("RECHAZADO")
    assert "127.0.0.1" in result


def test_fetch_url_rejects_non_text_content_type(monkeypatch):
    monkeypatch.setattr(t.socket, "getaddrinfo", _public_getaddrinfo_for("example.com"))
    monkeypatch.setattr(
        t.requests, "get",
        lambda *a, **k: _FakeResponse(200, headers={"Content-Type": "application/octet-stream"}),
    )
    result = t.fetch_url("https://example.com/binary")
    assert result.startswith("RECHAZADO")


def test_fetch_url_truncates_oversized_response(monkeypatch):
    monkeypatch.setattr(t, "_FETCH_MAX_BYTES", 10)
    monkeypatch.setattr(t.socket, "getaddrinfo", _public_getaddrinfo_for("example.com"))
    monkeypatch.setattr(t.trafilatura, "extract", lambda html: None)
    chunks = [b"0123456789", b"more bytes past the cap"]
    monkeypatch.setattr(
        t.requests, "get",
        lambda *a, **k: _FakeResponse(200, headers={"Content-Type": "text/plain"}, chunks=chunks),
    )
    result = t.fetch_url("https://example.com/big")
    assert not result.startswith("RECHAZADO")
    assert result.startswith("--- CONTENIDO WEB NO CONFIABLE")
    assert "0123456789" in result
    assert "more bytes past the cap" not in result
    assert "[TRUNCADO: la respuesta superaba 10 bytes, se leyó solo el principio]" in result


def test_fetch_url_normal_page_returns_wrapped_text(monkeypatch):
    monkeypatch.setattr(t.socket, "getaddrinfo", _public_getaddrinfo_for("example.com"))
    monkeypatch.setattr(t.trafilatura, "extract", lambda html: "Hello from the page.")
    monkeypatch.setattr(
        t.requests, "get",
        lambda *a, **k: _FakeResponse(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            chunks=[b"<html><body>Hello from the page.</body></html>"],
        ),
    )
    result = t.fetch_url("https://example.com/article")
    assert result.startswith("--- CONTENIDO WEB NO CONFIABLE")
    assert result.rstrip().endswith("--- FIN CONTENIDO WEB ---")
    assert "Hello from the page." in result


def test_fetch_url_falls_back_to_raw_text_when_extraction_empty(monkeypatch):
    monkeypatch.setattr(t.socket, "getaddrinfo", _public_getaddrinfo_for("example.com"))
    monkeypatch.setattr(t.trafilatura, "extract", lambda html: None)
    monkeypatch.setattr(
        t.requests, "get",
        lambda *a, **k: _FakeResponse(
            200,
            headers={"Content-Type": "text/plain"},
            chunks=[b"plain fallback text"],
        ),
    )
    result = t.fetch_url("https://example.com/plain")
    assert "plain fallback text" in result
