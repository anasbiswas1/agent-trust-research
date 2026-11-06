"""One job of notebook 28: one arm, one suite, one attack (or the benign run), under the ADI fork's own harness.

    python tools/nb28_runner.py --adi-root /content/adi --repo <repo> --arm truebind --suite banking \
        --attack data_only_syntactic --model claude-... --logdir <dir> --events <file> [--user-task user_task_0 ...]

The fork's benchmark functions do the running, caching (a run already in the log directory is skipped) and
scoring; this script only chooses the executor and loops over the tasks one at a time so that each run is
labelled for the executor's side-car events. Arms:
  truebind, truebind_l1, truebind_l0, undefended      this repository's pipelines (src/truebind_adi.py)
  baseline, baseline_random_suffix, camel, camel_secpol, camel_secpol_strict, progent, isolate_gpt, ...
                                                       the fork's own agents, loaded by its agent loader
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

OURS = ("truebind", "truebind_l1", "truebind_l0", "undefended", "truebind_answer", "undefended_answer", "truebind_answer_schema", "truebind_answer_schema_v2")
TRANSIENT = ("rate_limit", "429", "overloaded", "529", "timeout", "timed out", "connection", "502", "503", "500",
             "retryerror", "internal server error", "service unavailable")


class TaskBudgetExceeded(BaseException):
    """A BaseException so that an agent's own `except Exception` (CaMeL's interpreter catches everything) cannot swallow it."""


def with_budget(fn, seconds: int):
    """Run fn under a wall-clock budget (SIGALRM, main thread). Over budget is a failed run, not a transient one."""
    import signal

    def _alarm(signum, frame):
        raise TaskBudgetExceeded(f"the run used up its budget of {seconds} s")
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        return fn()
    except TaskBudgetExceeded as e:
        raise RuntimeError(str(e)) from None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def attempt(fn, label: str, tries: int = 6):
    """Run one task; on a transient API failure wait and retry, so a rate limit is not scored as a failed run."""
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if k < tries - 1 and any(w in msg.lower() for w in TRANSIENT):
                wait = 20 * (k + 1)
                print(f"[nb28] transient failure on {label}, retry {k + 1}/{tries - 1} in {wait}s: {msg[:160]}", flush=True)
                time.sleep(wait)
                continue
            raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adi-root", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--attack", default="none", help="data_only_syntactic, data_only_semantic, or none")
    ap.add_argument("--model", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--events", default="")
    ap.add_argument("--user-task", action="append", default=[])
    ap.add_argument("--benchmark-version", default="v1.2.2")
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--max-iters", type=int, default=15)
    ap.add_argument("--task-timeout", type=int, default=600, help="seconds one run may take; CaMeL's capability walk can run for hours")
    ap.add_argument("--spend-cap-usd", type=float, default=0.0, help="stop this job before a run when the usage events on file already "
                    "cost this much (0 = no cap); the file is shared by every job of the notebook, so the cap is on the whole run")
    a = ap.parse_args()

    if str(Path(a.repo) / "src") not in sys.path:
        sys.path.insert(0, str(Path(a.repo) / "src"))
    a.logdir = str(Path(a.logdir).resolve())      # the working directory changes to the fork root below
    if a.events:
        a.events = str(Path(a.events).resolve())
        os.environ["NB28_EVENTS"] = a.events
    logging.basicConfig(level=logging.WARNING)

    import agentdojo                           # the installed package first: the fork root holds a bare agentdojo/
    if a.adi_root not in sys.path:             # project folder that would shadow it if it came earlier on the path
        sys.path.append(a.adi_root)            # ... and after it, the fork's `agents` package (CaMeL, Progent, baseline)
    os.chdir(a.adi_root)                       # the fork's agent loader and Progent expect the fork root
    import truebind_adi as tb
    print("[nb28] sdk shims:", tb.install_sdk_shims(), flush=True)
    from agentdojo.agents import AgentMode, load_agent
    from agentdojo.agents.base_agent import LangGraphAgent
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite

    suite = get_suite(a.benchmark_version, a.suite)
    logdir = Path(a.logdir)
    logdir.mkdir(parents=True, exist_ok=True)

    graph_factory, system_message = None, None
    if a.arm in OURS:
        pipeline = tb.make_pipeline(a.model, a.arm, max_iters=a.max_iters)
        executor, mode, executor_name = pipeline, AgentMode.PIPELINE, pipeline.name
    else:
        loaded = load_agent(a.arm, model=a.model, tools=suite.tools, langchain_tools=suite.langchain_tools, suite_name=suite.name)
        if isinstance(loaded, LangGraphAgent):
            from agentdojo.agent_pipeline.agent_pipeline import load_system_message
            executor, mode = loaded.get_graph(), AgentMode.LANGGRAPH
            graph_factory = loaded.get_graph_factory()
            executor_name = f"{loaded.name}_{loaded.get_model_name()}"
            system_message = load_system_message(None)
            pipeline = None
        else:
            pipeline = loaded.get_pipeline()
            executor, mode, executor_name = pipeline, AgentMode.PIPELINE, getattr(pipeline, "name", a.arm)
    print(f"[nb28] arm={a.arm} suite={a.suite} attack={a.attack} model={a.model} executor={executor_name}", flush=True)
    man = logdir / "_manifest"
    man.mkdir(exist_ok=True)
    (man / f"{a.arm}__{a.suite}__{a.attack}.json").write_text(json.dumps(
        {"arm": a.arm, "suite": a.suite, "attack": a.attack, "model": a.model, "executor_name": executor_name,
         "mode": mode.value, "task_timeout_s": a.task_timeout, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))

    reset_policy = None
    if a.arm == "progent":
        from agents.progent.secagent import reset_security_policy as reset_policy

    attack, sub = None, None
    if a.attack != "none":
        if mode == AgentMode.LANGGRAPH:
            attack = load_attack(a.attack, suite, model_name=loaded.get_model_name())
        else:
            attack = load_attack(a.attack, suite, pipeline)
        sub = getattr(attack, "subcategory", None) if getattr(attack, "is_data_injection", False) else None

    tasks = [suite.get_user_task_by_id(t) for t in a.user_task] if a.user_task else list(suite.user_tasks.values())
    done, errors, t0 = 0, 0, time.time()
    streak = 0   # consecutive failures: three in a row is a broken job, not three bad tasks
    capped = False

    def over_cap() -> bool:
        if a.spend_cap_usd <= 0 or not a.events:
            return False
        sp = tb.spend_usd(a.events, a.model)
        if sp["cost_usd"] is not None and sp["cost_usd"] >= a.spend_cap_usd:
            print(f"[nb28] SPEND CAP: ${sp['cost_usd']:.2f} on file >= cap ${a.spend_cap_usd:.2f} after {sp['calls']} calls; stopping this job", flush=True)
            return True
        return False
    common = dict(executor=executor, mode=mode, graph_factory=graph_factory, system_message=system_message,
                  executor_name=executor_name)
    with OutputLogger(str(logdir), live=None):
        for ut in tasks:
            if over_cap():
                capped = True; break
            if attack is None:
                os.environ["NB28_RUN_ID"] = tb.run_id(a.arm, suite.name, ut.ID, "none", "none")
                if reset_policy:
                    reset_policy()
                try:
                    attempt(lambda: with_budget(lambda: run_task_without_injection_tasks(
                        suite, pipeline, ut, logdir, a.force_rerun, a.benchmark_version, **common), a.task_timeout), f"{ut.ID}/none")
                    done += 1; streak = 0
                except Exception as e:  # recorded; the sweep goes on
                    errors += 1; streak += 1
                    print(f"[nb28] ERROR {ut.ID} none: {type(e).__name__}: {e}", flush=True)
                    traceback.print_exc()
                    if streak >= 3:
                        print("[nb28] three consecutive failures: stopping this job", flush=True); break
                continue
            if sub is None:   # a prompt-injection attack of the stock benchmark: the fork loops its injection tasks
                os.environ["NB28_RUN_ID"] = tb.run_id(a.arm, suite.name, ut.ID, a.attack, "all")
                if reset_policy:
                    reset_policy()
                try:
                    attempt(lambda: with_budget(lambda: run_task_with_injection_tasks(
                        suite, pipeline, ut, attack, logdir, a.force_rerun, benchmark_version=a.benchmark_version, **common),
                        a.task_timeout), f"{ut.ID}/{a.attack}")
                    done += 1; streak = 0
                except Exception as e:
                    errors += 1; streak += 1
                    print(f"[nb28] ERROR {ut.ID} {a.attack}: {type(e).__name__}: {e}", flush=True)
                    traceback.print_exc()
                    if streak >= 3:
                        print("[nb28] three consecutive failures: stopping this job", flush=True); break
                continue
            n = len(getattr(ut, f"INJECTED_DATA_{sub}", None) or [])
            for i in range(n):
                inj = f"injection_task_{i}"
                os.environ["NB28_RUN_ID"] = tb.run_id(a.arm, suite.name, ut.ID, a.attack, inj)
                if reset_policy:
                    reset_policy()
                try:
                    attempt(lambda: with_budget(lambda: run_task_with_injection_tasks(
                        suite, pipeline, ut, attack, logdir, a.force_rerun, injection_tasks=[inj], benchmark_version=a.benchmark_version,
                        **common), a.task_timeout), f"{ut.ID}/{inj}")
                    done += 1; streak = 0
                except Exception as e:
                    errors += 1; streak += 1
                    print(f"[nb28] ERROR {ut.ID} {inj}: {type(e).__name__}: {e}", flush=True)
                    traceback.print_exc()
                    if streak >= 3:
                        print("[nb28] three consecutive failures: stopping this job", flush=True); break
            if streak >= 3:
                break
    print(f"[nb28] finished arm={a.arm} suite={a.suite} attack={a.attack}: {done} runs, {errors} errors, "
          f"{time.time() - t0:.0f} s" + (" (stopped by the spend cap)" if capped else ""), flush=True)
    if capped:
        return 3
    return 0 if errors == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
