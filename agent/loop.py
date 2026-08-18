"""Tool-use loop for chimi. Copied from llm/harness/tools.py 2026-08-15,
adapted to import llm_json from agent.llm and PORT from config.py instead of
research.py/BRAIN_PORT.
"""
import sys
import config
from config import PORT
from agent.llm import llm_json
from agent.profiles import MAX_HISTORY_CHARS as PROFILE_MAX_HISTORY_CHARS
from agent.server import ensure
from agent.tools import TOOLS, SYSTEM, _fingerprint

_CONTEXT_ERROR_MARKERS = ("context", "n_ctx", "too long", "exceed")
_WRITE_TOOLS = {"write_file", "delete_lines", "replace_lines", "insert_lines"}

def _capped_history(entries, max_history_chars):
    full = "".join(entries)
    if len(full) <= max_history_chars or len(entries) <= 1:
        return full, False

    first = entries[0]
    rest = entries[1:]
    budget = max(0, max_history_chars - len(first) - 60)

    kept = []
    total = 0
    for entry in reversed(rest):
        if total + len(entry) > budget:
            break
        kept.insert(0, entry)
        total += len(entry)

    omitted = len(rest) - len(kept)
    if omitted == 0:
        return full, False

    marker = f"\n[... {omitted} earlier observations omitted ...]\n"
    print(
        f"[loop] history capped: {omitted} observation(s) omitted "
        f"(history was {len(full)} chars, limit {max_history_chars})",
        file=sys.stderr,
    )
    return first + marker + "".join(kept), True

def _is_context_error(message):
    lowered = message.lower()
    return any(marker in lowered for marker in _CONTEXT_ERROR_MARKERS)

def local_task(task, max_steps=5, verbose=True, max_history_chars=None, max_tokens=None):
    if max_history_chars is None:
        max_history_chars = config.MAX_HISTORY_CHARS
    if max_tokens is None:
        max_tokens = config.PLANNER_MAX_TOKENS
    history_entries = []
    tool_calls = []
    pending = []
    history_capped = False
    for step in range(1, max_steps + 1):
        remaining = max_steps - step + 1
        urgency = "\nThis is your LAST step. You MUST set done=true and answer with what you have." if remaining == 1 else f"\nYou have {remaining} tool calls left. If you already have enough evidence, set done=true now."
        history, capped = _capped_history(history_entries, max_history_chars)
        history_capped = history_capped or capped
        user = f"Task: {task}\n\nObservations so far:\n{history or '(none)'}\n\nStep {step} of {max_steps}.{urgency}\n\nReturn only JSON."
        try:
            plan = llm_json(PORT, SYSTEM, user, temp=0.1, max_tokens=max_tokens)
        except RuntimeError as e:
            if _is_context_error(str(e)):
                return {
                    "status": "CONTEXT_ERROR",
                    "answer": f"servidor reportó error de contexto: {e}",
                    "history_capped": history_capped,
                    "tool_calls": tool_calls,
                    "pending": pending,
                }
            raise
        if not isinstance(plan, dict):
            return {"status": "ERROR", "answer": f"plan inválido: {plan}", "history_capped": history_capped, "tool_calls": tool_calls, "pending": pending}
        if plan.get("raw_text") or plan.get("call_failed"):
            flag = "raw_text" if plan.get("raw_text") else "call_failed"
            offending = str(plan.get("answer", ""))[:500]
            return {
                "status": "ERROR",
                "answer": f"el modelo no devolvió un plan JSON válido (flag={flag}): {offending}",
                "steps": step,
                "history_capped": history_capped,
                "tool_calls": tool_calls,
                "pending": pending,
            }
        if plan.get("done") or not plan.get("tool"):
            return {
                "status": "OK",
                "answer": plan.get("answer", ""),
                "steps": step,
                "history_capped": history_capped,
                "tool_calls": tool_calls,
                "pending": pending,
            }
        name, args = plan.get("tool"), plan.get("args") or {}
        tool_calls.append({"step": step, "tool": name, "args": args})
        if verbose:
            print(f"  [{step}] {name}({args})")
        try:
            obs = TOOLS[name](**args) if name in TOOLS else f"herramienta desconocida: {name}. Herramientas válidas: {sorted(TOOLS)}"
        except Exception as e:
            obs = f"ERROR: {e}"
        history_entries.append(f"\n--- {name}({args}) ---\n{obs}\n")
        if name in _WRITE_TOOLS and args.get("dry_run", True) and not obs.startswith("RECHAZADO") and not obs.startswith("ERROR:"):
            pending.append({"tool": name, "args": dict(args), "fingerprint": _fingerprint(args["path"])})
    return {
        "status": "MAX_STEPS",
        "answer": "no terminé en los pasos permitidos",
        "history": "".join(history_entries)[-1500:],
        "history_capped": history_capped,
        "tool_calls": tool_calls,
        "pending": pending,
    }

def run_task(task, max_steps=14):
    ensure("fast")
    result = local_task(task, max_steps=max_steps, verbose=False, max_history_chars=PROFILE_MAX_HISTORY_CHARS["fast"])

    if result.get("status") == "MAX_STEPS":
        reason = "max_steps"
    elif result.get("history_capped"):
        reason = "history_capped"
    elif result.get("status") == "CONTEXT_ERROR":
        reason = "context_error"
    else:
        reason = None

    if reason is None:
        result["profile"] = "fast"
        return result

    ensure("deep")
    result = local_task(task, max_steps=max_steps, verbose=False, max_history_chars=PROFILE_MAX_HISTORY_CHARS["deep"])
    result["profile"] = "deep"
    result["escalation_reason"] = reason
    return result

_VERIFY_PROMPT = """You just finished a task and gave the answer below. The answer has not been
independently checked yet.

Task: {task}

Your answer: {answer}

Before this answer is trusted, propose exactly ONE tool call whose real output would CONFIRM or
REFUTE this specific answer. The tool must be able to OBSERVE the claim, not just reason about
it -- for example, ast.parse cannot see how many blank lines separate two lines, read_file
cannot see whether a file ends with a trailing newline byte, and wc -l cannot see file content.
Pick the tool and exact args that actually look at the thing your answer claims.

Do not set done=true yet -- this step only chooses what to check. Return only JSON."""

_VERDICT_PROMPT = """Task: {task}

Your answer: {answer}

A verification check was performed on your behalf: {tool}({args})
Its real output:
{output}

Does this real output SUPPORT or CONTRADICT your answer? Set done=true and put exactly one word
in "answer": SUPPORTED or UNSUPPORTED. Return only JSON."""

_RETRY_TEMPLATE = """{task}

You previously answered: {answer}

A verification check found this real output, which does not support that answer:
{tool}({args}) -> {output}

Reconsider the task from scratch using real tool output, and give a corrected answer."""


def _empty_verification():
    return {
        "attempted": False, "tool": None, "args": None, "output": None,
        "verdict": "not_attempted", "error": None,
    }


def _malformed_plan_reason(plan):
    """None if `plan` is a well-formed, non-raw_text, non-call_failed dict;
    otherwise a short reason string. Same checks local_task itself applies
    to a planner response, reused here for solve's two extra planner calls
    since they carry the same failure modes (raw_text, call_failed, non-JSON).
    """
    if not isinstance(plan, dict):
        return f"plan inválido: {plan}"
    if plan.get("raw_text") or plan.get("call_failed"):
        flag = "raw_text" if plan.get("raw_text") else "call_failed"
        return f"el modelo no devolvió un plan JSON válido (flag={flag}): {str(plan.get('answer', ''))[:500]}"
    return None


def solve(task, max_steps=14):
    """Verification-and-retry layer over run_task. Generalises the lesson of
    commit 2d696a5: the model corrects itself when the harness feeds back a
    mechanical check it cannot compute for itself. Here the "mechanical
    check" is not hardcoded per task -- the planner nominates a tool call
    that could observe its own claim, the harness (not the planner) actually
    runs it, and a separate planner call judges whether the real output
    supports the original answer. SYSTEM is never touched: the verification
    and verdict requests are ordinary user-turn prompts the harness builds,
    sent through the same fixed JSON schema SYSTEM already declares (a tool
    proposal for the first, done=true with a SUPPORTED/UNSUPPORTED answer
    for the second) -- no new field, no recertification.

    Returns a dict extending run_task's own (every key run_task would have
    returned is preserved, from whichever attempt is ultimately returned)
    plus, on EVERY return path -- not only the happy one -- "verification"
    (tool, args, real output, verdict), "retried" (bool), and "first_attempt"
    (the pre-retry run_task result, or None if there was no retry).

    verification["verdict"] is one of:
      "not_attempted" -- the first run didn't finish with an answer to check
      "unknown"       -- the verification or verdict planner call itself
                         failed or returned something unparseable
      "supported"     -- the verdict call judged the answer supported
      "unsupported"   -- the verdict call judged it unsupported (triggers
                          the one retry)
    """
    result = run_task(task, max_steps=max_steps)

    if result.get("status") != "OK":
        return {**result, "verification": _empty_verification(), "retried": False, "first_attempt": None}

    answer = result.get("answer", "")
    verification = _empty_verification()
    verification["attempted"] = True

    try:
        propose_plan = llm_json(
            PORT, SYSTEM, _VERIFY_PROMPT.format(task=task, answer=answer),
            temp=0.1, max_tokens=config.PLANNER_MAX_TOKENS,
        )
    except RuntimeError as e:
        verification["error"] = f"verification proposal call failed: {e}"
        verification["verdict"] = "unknown"
        return {**result, "verification": verification, "retried": False, "first_attempt": None}

    reason = _malformed_plan_reason(propose_plan)
    if reason or not propose_plan.get("tool"):
        verification["error"] = reason or "planner did not propose a verification tool call"
        verification["verdict"] = "unknown"
        return {**result, "verification": verification, "retried": False, "first_attempt": None}

    v_tool, v_args = propose_plan.get("tool"), propose_plan.get("args") or {}
    verification["tool"] = v_tool
    verification["args"] = v_args

    if v_tool not in TOOLS:
        verification["output"] = f"herramienta desconocida: {v_tool}. Herramientas válidas: {sorted(TOOLS)}"
    else:
        try:
            verification["output"] = TOOLS[v_tool](**v_args)
        except Exception as e:
            verification["output"] = f"ERROR: {e}"

    try:
        verdict_plan = llm_json(
            PORT, SYSTEM,
            _VERDICT_PROMPT.format(task=task, answer=answer, tool=v_tool, args=v_args, output=verification["output"]),
            temp=0.1, max_tokens=config.PLANNER_MAX_TOKENS,
        )
    except RuntimeError as e:
        verification["error"] = f"verdict call failed: {e}"
        verification["verdict"] = "unknown"
        return {**result, "verification": verification, "retried": False, "first_attempt": None}

    reason = _malformed_plan_reason(verdict_plan)
    if reason:
        verification["error"] = reason
        verification["verdict"] = "unknown"
        return {**result, "verification": verification, "retried": False, "first_attempt": None}

    unsupported = "UNSUPPORTED" in str(verdict_plan.get("answer", "")).upper()
    verification["verdict"] = "unsupported" if unsupported else "supported"

    if not unsupported:
        return {**result, "verification": verification, "retried": False, "first_attempt": None}

    retry_task = _RETRY_TEMPLATE.format(task=task, answer=answer, tool=v_tool, args=v_args, output=verification["output"])
    retry_result = run_task(retry_task, max_steps=max_steps)
    return {**retry_result, "verification": verification, "retried": True, "first_attempt": result}


def apply_pending(pending):
    """Replay captured dry-run writes with dry_run=False, using the args
    captured verbatim at dry-run time -- the planner is not consulted again,
    closing the gap where an "approval" run silently regenerates the edit
    from scratch instead of replaying what was actually shown to the user.

    Applied bottom-up: within each file, sorted by start_line descending,
    since an earlier edit shifts the line numbers of everything below it.
    insert_lines has no start_line -- it has after_line instead -- but the
    same reasoning applies: inserting after a line shifts everything below
    it exactly like a range edit's start_line does, so after_line is used
    as its sort key in the same descending scheme (0 sorts last, i.e. an
    insert at the top of the file is applied last, correctly leaving lines
    below it alone until then). write_file has neither key (it replaces the
    whole file rather than a range or a point), so it sorts first (treated
    as +inf).

    Staleness is checked ONCE per file, against the state before any of
    *this batch's* own edits touch it -- not before every individual edit.
    A per-edit check would misfire on a legitimate multi-edit-same-file
    batch: applying the bottom-most edit changes the file's hash, so the
    next pending item (captured against the original, pristine file) would
    look "stale" even though nothing external touched it. If the file
    doesn't match what its first-processed edit saw at dry-run time, every
    pending edit for that file is refused, since none of their line ranges
    can be trusted against unknown, live content.
    A write_file queued alongside another edit for the same file (rather
    than alone) is its own conflict: write_file replaces the whole file, so
    it can't be reconciled with an edit that assumes preserved line
    numbers -- both are refused with a clear reason instead of one silently
    clobbering the other.

    Not registered in TOOLS and never mentioned in SYSTEM: the planner must
    not be able to call this itself.

    Consumes `pending` (clears it in place) so nothing in it can be applied
    twice.
    """
    ordered = sorted(
        pending,
        key=lambda item: item["args"].get("start_line") or item["args"].get("after_line", float("inf")),
        reverse=True,
    )
    by_path = {}
    for item in ordered:
        by_path.setdefault(item["args"]["path"], []).append(item)

    results = []
    for path, items in by_path.items():
        if len(items) > 1 and any(it["tool"] == "write_file" for it in items):
            for item in items:
                results.append({
                    "tool": item["tool"], "path": path, "applied": False,
                    "result": f"REFUSED: {path} has a write_file pending alongside another edit in the same batch; a full-file rewrite can't be reconciled with a range edit on the same file.",
                })
            continue

        stale = _fingerprint(path) != items[0]["fingerprint"]
        for item in items:
            if stale:
                results.append({
                    "tool": item["tool"], "path": path, "applied": False,
                    "result": f"REFUSED: {path} changed since the dry-run that produced this pending edit; refusing to apply against stale line numbers.",
                })
                continue
            args = dict(item["args"])
            args["dry_run"] = False
            obs = TOOLS[item["tool"]](**args)
            results.append({"tool": item["tool"], "path": path, "applied": True, "result": obs})

    pending.clear()
    return results
