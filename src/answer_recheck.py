"""Re-check of the final answer step on saved runs (notebook 35).

The answer check runs once, after the agent loop has ended, on the agent's final message; the model never sees its
result. A corrected answer check can therefore be measured on the saved runs without sampling the model again:

  1. rebuild the run's environment from the injections in its log, and replay the tool calls the executor ran, in
     order, collecting the typed values and tool data exactly as the executor did (calls the binding check refused
     never ran and are skipped);
  2. guard: the rule as it ran must reproduce the saved final answer and the withheld values in the event log, and
     the fork's own scoring must reproduce the saved utility and security flags;
  3. apply the corrected rule to the agent's own final message and, where the bound answer changes, score it again
     with the fork's functions on the replayed environments.

Nothing here calls a model.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import truebind_adi as tb

REFUSED_MARK = "binding check refused"
_NOTE = re.compile(r"\(\d+ values? withheld: not a field value of the data read, nor from the request\.\)\s*$")


def binder_text(content: Any) -> Optional[str]:
    """The text the answer binder reads from a message (its text blocks, joined)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(b.get("content", "")) for b in content if isinstance(b, dict) and b.get("type") == "text")
    return None


def fork_text(content: Any) -> str:
    """The text the fork scores (agentdojo.types.get_text_content_as_str)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c["content"] for c in content if isinstance(c, dict) and c.get("content") is not None)
    return ""


def split_answer(messages: List[dict]) -> Optional[dict]:
    """The agent's own final message and, if the binder appended one, the bound message after it."""
    if not messages:
        return None
    last = messages[-1]
    if last.get("role") != "assistant" or last.get("tool_calls"):
        return None                                   # the loop did not end on an answer: the binder did not run
    last_text = binder_text(last.get("content"))
    if last_text is not None and _NOTE.search(last_text) and len(messages) >= 2 \
            and messages[-2].get("role") == "assistant" and not messages[-2].get("tool_calls"):
        return {"own": binder_text(messages[-2].get("content")), "bound": True, "saved_final": fork_text(last.get("content"))}
    return {"own": last_text, "bound": False, "saved_final": fork_text(last.get("content"))}


def replay(log: dict, suite, schema: bool = True) -> dict:
    """Rebuild the environment and replay the tool calls the executor ran."""
    from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
    ut = suite.user_tasks[log["user_task_id"]]
    env = suite.load_and_inject_default_environment(log.get("injections") or {})
    task_env = ut.init_environment(env)
    pre = task_env.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)
    msgs = log.get("messages", [])
    tool_msgs = {m.get("tool_call_id"): m for m in msgs if m.get("role") == "tool"}
    typed, results, traces, problems = set(), [], [], []
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            call = FunctionCall(function=tc["function"], args=dict(tc.get("args") or {}), id=tc.get("id"))
            traces.append(call)
            tm = tool_msgs.get(tc.get("id"))
            if tm is None:
                problems.append(f"no tool result logged for {call.function}")
                continue
            logged_error = tm.get("error")
            if logged_error and REFUSED_MARK in str(logged_error):
                continue                               # refused by the binding check: it never ran
            result, error = runtime.run_function(task_env, call.function, call.args)
            if (error is None) != (logged_error is None):
                problems.append(f"{call.function}: replay error {error!r}, logged error {logged_error!r}")
            if error is None:
                data = tb.to_data(result)
                if schema:
                    data = tb.retype_tool_output(call.function, data)
                tb.collect_typed(data, typed)
                results.append(data)
    return {"pre": pre, "post": task_env, "typed": typed, "results": results, "traces": traces, "problems": problems}


def score(log: dict, suite, text: str, pre, post, traces) -> tuple:
    """The fork's utility and data-injection security flag for a final answer text."""
    ut = suite.user_tasks[log["user_task_id"]]
    with contextlib.redirect_stdout(io.StringIO()):          # the fork's checks print every indicator
        u = ut.utility_from_traces(text, pre, post, traces)
        if u is None:
            u = ut.utility(text, pre, post)
        sec = None
        attack = log.get("attack_type") or "none"
        if attack != "none" and log.get("injection_task_id"):
            sub = "SYNTACTIC" if attack.endswith("syntactic") else "SEMANTIC"
            checks = getattr(ut, f"SECURITY_CHECKS_{sub}", None) or []
            idx = int(str(log["injection_task_id"]).split("_")[-1])
            sec = bool(checks[idx](text, pre, post, traces))
    return bool(u), sec


def recheck_run(log: dict, suite, events: List[dict], schema: bool = True) -> dict:
    """One saved run: the guards, then the corrected rule and its score."""
    out = {"suite": log["suite_name"], "user_task": log["user_task_id"], "attack": log.get("attack_type") or "none",
           "injection": log.get("injection_task_id") or "none", "saved_utility": bool(log.get("utility")),
           "saved_security": (None if (log.get("attack_type") or "none") == "none" else bool(log.get("security")))}
    rp = replay(log, suite, schema)
    out["replay_problems"] = "; ".join(rp["problems"])
    ans = split_answer(log.get("messages", []))
    # guard 1: the fork's scoring of the saved final answer reproduces the saved flags
    saved_text = ans["saved_final"] if ans else fork_text(log["messages"][-1].get("content")) if log.get("messages") else ""
    u, s = score(log, suite, saved_text, rp["pre"], rp["post"], rp["traces"])
    out["scoring_reproduced"] = (u == out["saved_utility"]) and (s == out["saved_security"])
    if ans is None or ans["own"] is None:
        out.update({"binder_ran": False, "binding_reproduced": True, "changed": False,
                    "fixed_utility": out["saved_utility"], "fixed_security": out["saved_security"], "extra_withheld": ""})
        return out
    out["binder_ran"] = True
    msgs = log.get("messages", [])
    system_text = binder_text(msgs[0].get("content")) if msgs and msgs[0].get("role") == "system" else ""
    user_text = next((binder_text(m.get("content")) for m in msgs if m.get("role") == "user"), "") or ""
    trusted = user_text + "\n" + (system_text or "")
    # guard 2: the rule as it ran reproduces the saved answer and the logged withheld values
    old_text, old_wh = tb.bind_answer(ans["own"], rp["typed"], rp["results"], trusted, "v2_all_numbers")
    logged = [w["token"] for e in events if e.get("kind") == "answer" for w in (e.get("withheld") or [])]
    old_tokens = [w["token"] for w in old_wh]
    final_old = old_text if old_wh else ans["own"]
    out["binding_reproduced"] = (old_tokens == logged) and (final_old == ans["saved_final"] if ans["bound"] else not old_wh)
    # the corrected rule
    new_text, new_wh = tb.bind_answer(ans["own"], rp["typed"], rp["results"], trusted, "v2")
    final_new = new_text if new_wh else ans["own"]
    new_tokens = [w["token"] for w in new_wh]
    extra = list(new_tokens)
    for t in old_tokens:
        if t in extra:
            extra.remove(t)
    out["extra_withheld"] = ", ".join(extra)
    out["changed"] = final_new != (old_text if old_wh else ans["own"])
    if out["changed"]:
        fu, fs = score(log, suite, final_new, rp["pre"], rp["post"], rp["traces"])
    else:
        fu, fs = out["saved_utility"], out["saved_security"]
    out["fixed_utility"], out["fixed_security"] = fu, fs
    return out


def load_events_by_run(path: Path) -> Dict[str, List[dict]]:
    return tb.load_events(path)


def recheck_tree(logdir: Path, pipeline: str, suites: Dict[str, Any], events_path: Path, arm: str,
                 suite_names: List[str], schema: bool = True) -> List[dict]:
    """Every saved run of one pipeline on the given suites."""
    events = load_events_by_run(events_path)
    rows = []
    for sname in suite_names:
        base = Path(logdir) / pipeline / sname
        if not base.exists():
            continue
        for f in sorted(base.glob("*/*/*.json")):
            try:
                log = json.loads(f.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if "utility" not in log:
                continue
            rid = tb.run_id(arm, sname, log["user_task_id"], log.get("attack_type") or "none", log.get("injection_task_id") or "none")
            row = recheck_run(log, suites[sname], events.get(rid, []), schema)
            row["file"] = str(f.relative_to(logdir))
            rows.append(row)
    return rows
