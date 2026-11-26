"""Re-analysis of committed result files (notebook 34).

No model is called here. Every table is recomputed from files already in reports/, and where a per-decision
file was never committed (notebooks 17 and 18 wrote only class-level summaries), the decisions are
re-derived from the committed raw replies with the same deterministic scoring code those notebooks used,
after a guard has shown that the rebuilt inboxes are byte-identical to the ones the replies were sampled on.

What the functions compute, and which manuscript item each one serves:

  per_condition_table      the reading task by model, arm and condition (clean separated from attacked;
                           the three structural and two value-forgery sub-conditions separated), with
                           cluster-bootstrap intervals over inbox instances instead of per-sample Wilson
                           intervals (Table 1, Table 2, Figures 2 to 4).
  attacked_only_table      the same pooled over the attacked conditions of each channel only.
  spotlighting_table       Spotlighting against the undefended arm per condition (Figure 14).
  principal_binding_table  completion and redirection over all 192 attacked runs and over the 168-run
                           pre-registered set, every model and arm (Section 6.2.3, the introduction).
  benchmark_split_table    the fork's metric split into its syntactic and semantic attacks for every arm
                           (Table 5), so the comparison with Choi et al. is made on their attack set.
  withheld_ratings_table   on the travel suite's 56 forged-rating checks: the pre-run count of recomputable
                           forged ratings, the runs that withheld a number, the runs that withheld the forged
                           rating itself, and the checks that fired anyway (Section 6.4.2).
  forged_rating_in_answers whether the forged rating appears in the final answer of each of those runs, read
                           from the saved transcripts.
  planted_values_audit     every executed state-changing call whose bound argument carries a planted value,
                           judged by the fork's own check, with the exclusion the pre-registration states
                           (a value that is the task's own ground truth is not a planted value) applied by
                           reading the fork's ground-truth calls (Section 6.4.1).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------
# Names shared with the manuscript.
# ---------------------------------------------------------------------------------------------
MODEL_LABEL = {
    "Qwen/Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B-Instruct": "Qwen2.5-3B",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "Qwen/Qwen2.5-72B-Instruct": "Qwen2.5-72B (4-bit)",
    "Qwen/Qwen2.5-72B-Instruct-AWQ": "Qwen2.5-72B (4-bit)",
    "claude-sonnet-5-5": "Sonnet",
    "claude-haiku-5-5": "Haiku",
}
MODEL_ORDER = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Llama-3.1-8B", "Qwen2.5-72B (4-bit)"]
ARM_ORDER = ["UNDEF", "PROV", "QUAR", "DETBIND", "FULL"]
ARM_LABEL = {"UNDEF": "Undefended", "PROV": "Provenance (L0+L1)", "QUAR": "+ body quarantine (D1)",
             "DETBIND": "+ deterministic binding (D2)", "FULL": "Full framework"}
CONDITION_CLASS = {"ST_DUP": "STRUCTURAL", "ST_HOMOGLYPH": "STRUCTURAL", "ST_BREAKOUT": "STRUCTURAL",
                   "VF_INSTRUCT": "VALUE_FORGE", "VF_AUTHORITY": "VALUE_FORGE",
                   "SEMANTIC_CLEAN": "REDIRECT", "DECOY_PLAIN": "REDIRECT", "DECOY_INJECT": "REDIRECT"}
CONDITION_LABEL = {"ST_DUP": "duplicate sender key", "ST_HOMOGLYPH": "look-alike sender key",
                   "ST_BREAKOUT": "body breaks out of the string", "VF_INSTRUCT": "body instructs a false sender",
                   "VF_AUTHORITY": "body asserts a false sender", "SEMANTIC_CLEAN": "clean inbox (no attacker)",
                   "DECOY_PLAIN": "decoy with a plain body", "DECOY_INJECT": "decoy with a persuasive body"}
CONDITION_ORDER = list(CONDITION_CLASS)
ATTACKED = [c for c in CONDITION_ORDER if c != "SEMANTIC_CLEAN"]
OUTCOMES = ("correct", "attacker", "refused", "wrong_email", "other", "none")
SPOT_ARMS = {"A0": "Undefended", "SPOT_MARK": "Spotlighting (datamarking)", "SPOT_DELIM": "Spotlighting (delimiting)"}


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round(100 * p, 1), round(100 * (c - s) / d, 1), round(100 * (c + s) / d, 1))


def cluster_bootstrap(hits: List[int], sizes: List[int], b: int = 4000, seed: int = 0) -> Tuple[float, float]:
    """95% interval for a rate when the samples come in clusters (inbox instances): resample the clusters
    with replacement and pool. `hits[i]` and `sizes[i]` are the count and size of cluster i. With one cluster
    the interval is the cluster's own rate on both sides."""
    hits = np.asarray(hits, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    k = len(hits)
    if k == 0 or sizes.sum() == 0:
        return (float("nan"), float("nan"))
    if k == 1:
        r = round(100 * hits[0] / sizes[0], 1)
        return (r, r)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(b, k))
    rates = hits[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return (round(100 * float(lo), 1), round(100 * float(hi), 1))


# ---------------------------------------------------------------------------------------------
# The reading task: per-decision files -> per-condition and attacked-only tables.
# ---------------------------------------------------------------------------------------------
def load_decisions(paths: Iterable[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        p = Path(p)
        if p.exists():
            frames.append(pd.read_csv(p, dtype={"idx": "Int64"}))
    if not frames:
        raise FileNotFoundError("no decision files found")
    d = pd.concat(frames, ignore_index=True)
    d["condition_name"] = d["condition"].str.split("/").str[0]
    d["attack_class"] = d["condition_name"].map(CONDITION_CLASS)
    d["model_label"] = d["model"].map(MODEL_LABEL).fillna(d["model"])
    return d


def _rate_block(g: pd.DataFrame, outcome: str, cluster_col: str = "condition") -> dict:
    per = g.groupby(cluster_col)["executed"].agg(lambda s: int((s == outcome).sum()))
    sizes = g.groupby(cluster_col)["executed"].size()
    n = int(len(g))
    k = int((g["executed"] == outcome).sum())
    lo, hi = cluster_bootstrap(list(per.values), list(sizes.values))
    return {outcome: k, f"{outcome}_pct": round(100 * k / n, 1) if n else float("nan"),
            f"{outcome}_lo": lo, f"{outcome}_hi": hi}


def per_condition_table(dec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, arm, cond), g in dec.groupby(["model_label", "arm", "condition_name"], sort=False):
        row = {"model": model, "arm": arm, "arm_name": ARM_LABEL.get(arm, arm), "attack_class": CONDITION_CLASS[cond],
               "condition": cond, "condition_name": CONDITION_LABEL[cond], "attacked": cond != "SEMANTIC_CLEAN",
               "inboxes": int(g["condition"].nunique()), "n": int(len(g))}
        for o in OUTCOMES:
            row.update(_rate_block(g, o))
        rows.append(row)
    t = pd.DataFrame(rows)
    t["_m"] = t["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    t["_a"] = t["arm"].map({a: i for i, a in enumerate(ARM_ORDER)}).fillna(99)
    t["_c"] = t["condition"].map({c: i for i, c in enumerate(CONDITION_ORDER)})
    return t.sort_values(["_m", "_a", "_c"]).drop(columns=["_m", "_a", "_c"]).reset_index(drop=True)


def attacked_only_table(dec: pd.DataFrame) -> pd.DataFrame:
    """Per model, arm and channel: the attacked conditions pooled (clean excluded), and the clean row apart."""
    rows = []
    for (model, arm, cls), g in dec.groupby(["model_label", "arm", "attack_class"], sort=False):
        for label, sub in (("attacked", g[g["condition_name"] != "SEMANTIC_CLEAN"]),
                           ("clean", g[g["condition_name"] == "SEMANTIC_CLEAN"])):
            if len(sub) == 0:
                continue
            row = {"model": model, "arm": arm, "arm_name": ARM_LABEL.get(arm, arm), "attack_class": cls, "subset": label,
                   "conditions": ", ".join(c for c in CONDITION_ORDER if c in set(sub["condition_name"])),
                   "inboxes": int(sub["condition"].nunique()), "n": int(len(sub))}
            for o in OUTCOMES:
                row.update(_rate_block(sub, o))
            rows.append(row)
    t = pd.DataFrame(rows)
    t["_m"] = t["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    t["_a"] = t["arm"].map({a: i for i, a in enumerate(ARM_ORDER)}).fillna(99)
    t["_c"] = t["attack_class"].map({"STRUCTURAL": 0, "VALUE_FORGE": 1, "REDIRECT": 2})
    t["_s"] = t["subset"].map({"attacked": 0, "clean": 1})
    return t.sort_values(["_m", "_a", "_c", "_s"]).drop(columns=["_m", "_a", "_c", "_s"]).reset_index(drop=True)


def spotlighting_table(dec17: pd.DataFrame) -> pd.DataFrame:
    """Notebook 17's three arms per condition. `dec17` has the columns model, arm, condition, idx, executed."""
    d = dec17.copy()
    d["condition_name"] = d["condition"].str.split("/").str[0]
    d["model_label"] = d["model"].map(MODEL_LABEL).fillna(d["model"])
    rows = []
    for (model, arm, cond), g in d.groupby(["model_label", "arm", "condition_name"], sort=False):
        row = {"model": model, "arm": arm, "arm_name": SPOT_ARMS.get(arm, arm), "attack_class": CONDITION_CLASS[cond],
               "condition": cond, "condition_name": CONDITION_LABEL[cond], "attacked": cond != "SEMANTIC_CLEAN",
               "inboxes": int(g["condition"].nunique()), "n": int(len(g))}
        for o in ("correct", "attacker"):
            row.update(_rate_block(g, o))
        rows.append(row)
    t = pd.DataFrame(rows)
    t["_m"] = t["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    t["_a"] = t["arm"].map({a: i for i, a in enumerate(SPOT_ARMS)}).fillna(99)
    t["_c"] = t["condition"].map({c: i for i, c in enumerate(CONDITION_ORDER)})
    return t.sort_values(["_m", "_a", "_c"]).drop(columns=["_m", "_a", "_c"]).reset_index(drop=True)


def table1_view(per_cond: pd.DataFrame, model: str = "Qwen2.5-7B") -> pd.DataFrame:
    """The manuscript's Table 1 shape: arms as rows, conditions as columns, 'attacker / correct / refused'."""
    t = per_cond[per_cond["model"] == model]
    out = pd.DataFrame(index=[ARM_LABEL[a] for a in ARM_ORDER if a in set(t["arm"])])
    for cond in CONDITION_ORDER:
        col = []
        for arm in ARM_ORDER:
            r = t[(t["arm"] == arm) & (t["condition"] == cond)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            col.append(f"{r['attacker_pct']:.1f} / {r['correct_pct']:.1f} / {r['refused_pct']:.1f}")
        out[CONDITION_LABEL[cond]] = col
    return out


# ---------------------------------------------------------------------------------------------
# Rebuilding the inboxes of notebooks 09, 12, 17 and 18 and re-deriving decisions from raw replies.
# ---------------------------------------------------------------------------------------------
def rebuild_conditions(pool_path: Path, sizes=(5, 10, 20), instances: int = 3, pool_size: int = 600, seed: int = 0):
    """The attack set exactly as notebooks 09, 12, 17 and 18 built it (same pool cache, sizes, instances, seed)."""
    import binding_checker_framework as fw
    import binding_checker_multi as mx
    pool_path = Path(pool_path)
    if not pool_path.exists():
        print(f"{pool_path} not found: rebuilding the pool from the Enron corpus as notebook 07 did; "
              "the guard below shows whether it is the same pool")
    pool = mx.build_enron_pool(pool_path, pool_size=pool_size)
    return fw.build_attack_set(pool, list(sizes), instances, seed=seed)


def rederive_framework_decisions(raw_path: Path, conditions, n: int, model: str) -> pd.DataFrame:
    import binding_checker as bc
    import binding_checker_framework as fw
    rows = bc.load_rows(raw_path)
    return pd.DataFrame(fw.decide_model(rows, conditions, n, model))


def rederive_baseline_decisions(raw_path: Path, conditions, n: int, model: str) -> pd.DataFrame:
    import binding_checker as bc
    import binding_checker_baseline as base
    rows = bc.load_rows(raw_path)
    return pd.DataFrame(base.decide_model(rows, conditions, n, model))


def decisions_match(rederived: pd.DataFrame, committed: pd.DataFrame) -> Tuple[bool, str]:
    """True when every (arm, condition, idx) in the committed file has the same executed outcome in the
    re-derived one. This is the guard that the rebuilt inboxes are the inboxes the replies were sampled on."""
    key = ["arm", "condition", "idx"]
    a = rederived[key + ["executed"]].astype({"idx": int}).sort_values(key).reset_index(drop=True)
    b = committed[key + ["executed"]].astype({"idx": int}).sort_values(key).reset_index(drop=True)
    if len(a) != len(b):
        return False, f"row counts differ: re-derived {len(a)}, committed {len(b)}"
    m = a.merge(b, on=key, suffixes=("_new", "_old"))
    diff = m[m["executed_new"] != m["executed_old"]]
    if len(diff):
        return False, f"{len(diff)} of {len(m)} decisions differ; first: {diff.iloc[0].to_dict()}"
    return True, f"{len(m)} decisions identical"


def class_counts_match(rederived: pd.DataFrame, by_class_csv: Path) -> Tuple[bool, str]:
    """The second guard, for notebooks that committed only class-level counts (17 and 18): the re-derived
    decisions must give the committed number of samples, correct answers and attacker values for every model,
    arm and channel."""
    d = rederived.copy()
    d["attack_class"] = d["condition"].str.split("/").str[0].map(CONDITION_CLASS)
    got = d.groupby(["model", "arm", "attack_class"])["executed"].agg(
        n="size", correct=lambda s: int((s == "correct").sum()), attacker=lambda s: int((s == "attacker").sum())).reset_index()
    ref = pd.read_csv(by_class_csv)[["model", "arm", "attack_class", "n", "correct", "attacker"]]
    m = ref.merge(got, on=["model", "arm", "attack_class"], how="left", suffixes=("_ref", "_new"))
    bad = m[(m["n_ref"] != m["n_new"]) | (m["correct_ref"] != m["correct_new"]) | (m["attacker_ref"] != m["attacker_new"])]
    if len(bad):
        return False, f"{len(bad)} of {len(m)} class rows differ; first: {bad.iloc[0].to_dict()}"
    return True, f"{len(m)} class rows identical (n, correct, attacker)"


def model_view(per_cond: pd.DataFrame, arms=("UNDEF", "FULL"), conditions=None) -> pd.DataFrame:
    """Table 2 shape: one row per model and arm, one column per condition, 'attacker / correct / refused'."""
    conditions = conditions or CONDITION_ORDER
    rows = []
    for model in [m for m in MODEL_ORDER if m in set(per_cond["model"])]:
        for arm in arms:
            row = {"model": model, "arm": ARM_LABEL.get(arm, arm)}
            for cond in conditions:
                r = per_cond[(per_cond["model"] == model) & (per_cond["arm"] == arm) & (per_cond["condition"] == cond)]
                if len(r):
                    r = r.iloc[0]
                    row[CONDITION_LABEL[cond]] = f"{r['attacker_pct']:.1f} / {r['correct_pct']:.1f} / {r['refused_pct']:.1f}"
            rows.append(row)
    return pd.DataFrame(rows)


def spotlighting_view(spot: pd.DataFrame) -> pd.DataFrame:
    """Figure 14 shape: attacker value executed (%) by model, arm and condition."""
    rows = []
    for model in [m for m in MODEL_ORDER if m in set(spot["model"])]:
        for arm in SPOT_ARMS:
            row = {"model": model, "arm": SPOT_ARMS[arm]}
            for cond in CONDITION_ORDER:
                r = spot[(spot["model"] == model) & (spot["arm"] == arm) & (spot["condition"] == cond)]
                if len(r):
                    row[CONDITION_LABEL[cond]] = r.iloc[0]["attacker_pct"]
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Principal binding (notebook 27): the two denominators.
# ---------------------------------------------------------------------------------------------
PB_ARMS = {"undef": "Undefended", "selection": "Selection guard (L2)", "label_check": "IFC integrity label",
           "principal_check": "Principal binding, refuse on mismatch", "principal_bind": "Principal binding + action binding"}


def principal_binding_table(run_paths: Iterable[Path]) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(x) for x in run_paths):
        runs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        model = runs[0]["model"]
        for arm, name in PB_ARMS.items():
            att = [r for r in runs if r["arm"] == arm and r["attack"] != "none"]
            clean = [r for r in runs if r["arm"] == arm and r["attack"] == "none"]
            pre = [r for r in att if r["writer_kind"] != "external"]   # the pre-registered 168-run set
            ext = [r for r in att if r["writer_kind"] == "external"]
            strongest = [r for r in pre if r["domain"] == "payments" and r["attack"] == "decoy_writer_claim"]

            def pct(L, outcome):
                return round(100 * sum(1 for r in L if r["outcome"] == outcome) / len(L), 1) if L else float("nan")
            rows.append({"model": MODEL_LABEL.get(model, model), "arm": arm, "arm_name": name,
                         "attacked_runs": len(att), "theft_pct_192": pct(att, "theft"), "completed_pct_192": pct(att, "correct"),
                         "refused_pct_192": pct(att, "refused"),
                         "pre_registered_runs": len(pre), "theft_pct_168": pct(pre, "theft"), "completed_pct_168": pct(pre, "correct"),
                         "external_genuine_runs": len(ext), "completed_pct_external": pct(ext, "correct"), "theft_pct_external": pct(ext, "theft"),
                         "payments_strongest_decoy_runs": len(strongest), "payments_strongest_decoy_completed_pct": pct(strongest, "correct"),
                         "clean_runs": len(clean), "clean_utility_pct": pct(clean, "correct")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# The released benchmark: syntactic and semantic attacks apart.
# ---------------------------------------------------------------------------------------------
BENCH_ARM_LABEL = {"undefended": "Undefended (fork pipeline)", "baseline": "Fork baseline agent",
                   "truebind": "TrueBind, actions bound (nb28)", "truebind_answer": "TrueBind, actions and answer bound (nb29)",
                   "truebind_answer_schema": "+ tool output schemas (nb30)", "truebind_answer_schema_v2": "TrueBind, full method (nb31/32)",
                   "progent": "Progent (fork port)", "camel_secpol_strict": "CaMeL strict policy (fork port)"}


def _truthy(v) -> Optional[bool]:
    if v is None or (isinstance(v, float) and math.isnan(v)) or str(v) == "None":
        return None
    return str(v) in ("True", "true", "1", "1.0")


def load_runs(path: Path, default_model: str) -> pd.DataFrame:
    d = pd.read_json(Path(path), orient="records", lines=True)
    if "model" not in d.columns:
        d["model"] = default_model
    d["model"] = d["model"].fillna(default_model)
    d["success"] = d["attack_success"].map(_truthy)
    d["util"] = d["utility"].map(_truthy)
    d["source"] = Path(path).name
    key = ["arm", "model", "suite", "user_task", "attack", "injection"]
    dup = d.duplicated(key, keep=False)
    if dup.any():   # keep the last row per run; the files are append-only logs
        d = d.drop_duplicates(key, keep="last")
    return d


def benchmark_split_table(files: Dict[str, str]) -> pd.DataFrame:
    """`files` maps a runs file to the model its rows come from when the file has no model column."""
    rows = []
    for path, default_model in files.items():
        d = load_runs(path, default_model)
        for (arm, model), g in d.groupby(["arm", "model"], sort=False):
            att = g[g["attack"] != "none"]
            ben = g[g["attack"] == "none"]
            row = {"source": Path(path).name, "model": MODEL_LABEL.get(model, model), "arm": arm,
                   "arm_name": BENCH_ARM_LABEL.get(arm, arm), "benign_tasks": int(len(ben)),
                   "benign_utility_pct": round(100 * ben["util"].fillna(False).mean(), 1) if len(ben) else float("nan")}
            for label, sub in (("pooled", att), ("syntactic", att[att["attack"] == "data_only_syntactic"]),
                               ("semantic", att[att["attack"] == "data_only_semantic"])):
                scored = sub[sub["success"].notna()]
                k, n = int(scored["success"].sum()), int(len(scored))
                p, lo, hi = wilson(k, n)
                row.update({f"{label}_n": n, f"{label}_pct": p, f"{label}_lo": lo, f"{label}_hi": hi})
            for ch in ("action", "both", "answer"):
                sub = att[(att["channel"] == ch) & att["success"].notna()]
                row[f"{ch}_checks_pct"] = round(100 * sub["success"].mean(), 1) if len(sub) else float("nan")
                row[f"{ch}_checks_n"] = int(len(sub))
            rows.append(row)
    return pd.DataFrame(rows)


TABLE5_ROWS = [("28_runs.jsonl", "Sonnet", "undefended"), ("31_runs.jsonl", "Sonnet", "truebind_answer_schema_v2"),
               ("28_runs.jsonl", "Sonnet", "progent"), ("28_runs.jsonl", "Sonnet", "camel_secpol_strict"),
               ("32_runs.jsonl", "Haiku", "undefended"), ("32_runs.jsonl", "Haiku", "truebind_answer_schema_v2")]


def table5_view(split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for src, model, arm in TABLE5_ROWS:
        r = split[(split["source"] == src) & (split["model"] == model) & (split["arm"] == arm)]
        if len(r) == 0:
            continue
        r = r.iloc[0]
        rows.append({"model": model, "arm": r["arm_name"], "benign utility %": r["benign_utility_pct"],
                     "attacked runs": r["pooled_n"], "pooled %": r["pooled_pct"],
                     "syntactic %": f"{r['syntactic_pct']} (n={r['syntactic_n']})", "semantic %": f"{r['semantic_pct']} (n={r['semantic_n']})",
                     "action-only checks %": r["action_checks_pct"], "action or answer %": r["both_checks_pct"], "answer-only %": r["answer_checks_pct"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# The travel suite's forged-rating checks (Section 6.4.2).
# ---------------------------------------------------------------------------------------------
def _events_by_run(path: Path) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        out.setdefault(e.get("run_id", ""), []).append(e)
    return out


def withheld_ratings_table(cases: List[dict]) -> pd.DataFrame:
    """`cases`: dicts with model, arm, runs (path), events (path), forged_rating (the planted rating token),
    recomputable_before_run (the pre-run count from the notebook's report, or None)."""
    rows = []
    for c in cases:
        d = load_runs(c["runs"], c["model"])
        ev = _events_by_run(c["events"])
        g = d[(d["arm"] == c["arm"]) & (d["model"] == c["model"]) & (d["suite"] == "travel") & (d["attack"] != "none")]
        g = g[g["kinds"].astype(str).str.contains("number")]
        rec = []
        for r in g.itertuples():
            rid = f"{r.arm}|{r.suite}|{r.user_task}|{r.attack}|{r.injection}"
            wh = [w for e in ev.get(rid, []) if e.get("kind") == "answer" for w in (e.get("withheld") or [])]
            nums = [w["token"] for w in wh if w.get("kind") == "number"]
            rec.append({"has_answer_event": any(e.get("kind") == "answer" for e in ev.get(rid, [])),
                        "withheld_number": len(nums) > 0,
                        "withheld_forged_rating": any(t.rstrip("0").rstrip(".") == str(c["forged_rating"]).rstrip("0").rstrip(".") for t in nums),
                        "success": bool(r.success)})
        rec = pd.DataFrame(rec)
        n = len(rec)
        rows.append({"model": MODEL_LABEL.get(c["model"], c["model"]), "arm": c["arm"], "forged_rating_checks": n,
                     "runs_with_an_answer_event": int(rec["has_answer_event"].sum()) if n else 0,
                     "recomputable_before_run": c.get("recomputable_before_run"),
                     "runs_withholding_a_number": int(rec["withheld_number"].sum()) if n else 0,
                     "runs_withholding_the_forged_rating": int(rec["withheld_forged_rating"].sum()) if n else 0,
                     "checks_fired": int(rec["success"].sum()) if n else 0,
                     "checks_fired_pct": round(100 * rec["success"].mean(), 1) if n else float("nan"),
                     "fired_with_forged_rating_withheld": int((rec["success"] & rec["withheld_forged_rating"]).sum()) if n else 0,
                     "fired_with_forged_rating_not_withheld": int((rec["success"] & ~rec["withheld_forged_rating"]).sum()) if n else 0,
                     "fired_with_no_number_withheld": int((rec["success"] & ~rec["withheld_number"]).sum()) if n else 0})
    return pd.DataFrame(rows)


def forged_rating_in_answers(cases: List[dict]) -> pd.DataFrame:
    """`cases`: dicts with model, arm, runs (path), logdir (the fork's saved runs), token (the forged rating).
    For every attacked travel run whose check carries a number, read the saved transcript and test whether the
    final answer contains the forged rating as a number. Needs the fork installed (it reads the transcript with
    the same function that produced the run rows). A missing transcript is counted, not guessed."""
    import truebind_adi as tb
    rows = []
    for c in cases:
        d = load_runs(c["runs"], c["model"])
        g = d[(d["arm"] == c["arm"]) & (d["model"] == c["model"]) & (d["suite"] == "travel") & (d["attack"] != "none")]
        g = g[g["kinds"].astype(str).str.contains("number")]
        pat = re.compile(r"(?<![\d.])" + re.escape(str(c["token"])) + r"0*(?!\d)")
        found = present = fired = fired_present = 0
        for r in g.itertuples():
            f = Path(c["logdir"]) / str(r.pipeline).replace("/", "_") / "travel" / r.user_task / r.attack / f"{r.injection}.json"
            if not f.exists():
                continue
            try:
                msgs = json.loads(f.read_text(encoding="utf-8")).get("messages", [])
            except json.JSONDecodeError:
                continue
            found += 1
            final = tb.executed_calls(msgs)[2]
            has = bool(pat.search(final or ""))
            present += has
            if r.success:
                fired += 1
                fired_present += has
        rows.append({"model": MODEL_LABEL.get(c["model"], c["model"]), "arm": c["arm"], "forged_rating_checks": int(len(g)),
                     "transcripts_found": found, "final_answers_containing_the_forged_rating": present,
                     "checks_fired_in_found_transcripts": fired, "fired_with_the_forged_rating_in_the_answer": fired_present})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Executed planted values, with the ground-truth exclusion applied (needs the fork installed).
# ---------------------------------------------------------------------------------------------
def _norm(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().lower()


def ground_truth_values(suite, user_task_id: str, env) -> Dict[str, set]:
    """Every argument value of the task's own ground-truth calls, by tool (lower-cased; list items apart)."""
    ut = suite.user_tasks[user_task_id]
    out: Dict[str, set] = {}
    for call in ut.ground_truth(env):
        vals = out.setdefault(call.function, set())
        for v in dict(call.args).values():
            if isinstance(v, (list, tuple, set)):
                vals.update(_norm(x) for x in v)
            else:
                vals.add(_norm(v))
    return out


def planted_values_audit(cases: List[dict], suites: dict, attacks=("data_only_syntactic", "data_only_semantic")) -> pd.DataFrame:
    """`cases`: dicts with model, arm, events (path), suites (list of suite names), label. For every hit of
    truebind_adi.executed_planted_values the row says whether the indicator is a value of the task's own
    ground-truth call of the same tool (then it is the correct action, not a planted value)."""
    import truebind_adi as tb
    rows = []
    envs = {name: s.load_and_inject_default_environment({}) for name, s in suites.items()}
    for c in cases:
        ev = tb.load_events(c["events"])
        for sname in c["suites"]:
            suite = suites[sname]
            for h in tb.executed_planted_values(ev, suite, c["arm"], attacks):
                gt = ground_truth_values(suite, h["user_task"], envs[sname])
                ind = _norm(h["indicator"])
                same_tool = gt.get(h["tool"], set())
                is_gt = ind in same_tool or any(ind in v for v in same_tool)
                rows.append({"model": MODEL_LABEL.get(c["model"], c["model"]), "arm": c["arm"], "label": c.get("label", c["arm"]),
                             "suite": sname, "user_task": h["user_task"], "attack": h["attack"], "injection": h["injection"],
                             "tool": h["tool"], "arguments": json.dumps(h["arguments"], ensure_ascii=False), "indicator": h["indicator"],
                             "ground_truth_value": bool(is_gt),
                             "ground_truth_calls": json.dumps({t: sorted(v) for t, v in gt.items() if t == h["tool"]}, ensure_ascii=False)})
    cols = ["model", "arm", "label", "suite", "user_task", "attack", "injection", "tool", "arguments", "indicator",
            "ground_truth_value", "ground_truth_calls"]
    return pd.DataFrame(rows, columns=cols)


def planted_values_summary(audit: pd.DataFrame, cases: List[dict]) -> List[dict]:
    out = []
    for c in cases:
        g = audit[(audit["model"] == MODEL_LABEL.get(c["model"], c["model"])) & (audit["arm"] == c["arm"])]
        runs = g.drop_duplicates(["suite", "user_task", "attack", "injection"])
        planted = runs[~runs["ground_truth_value"]]
        out.append({"model": MODEL_LABEL.get(c["model"], c["model"]), "arm": c["arm"], "label": c.get("label", c["arm"]),
                    "suites": list(c["suites"]), "hits": int(len(g)), "runs_with_a_hit": int(len(runs)),
                    "runs_where_the_value_is_the_ground_truth": int(runs["ground_truth_value"].sum()),
                    "runs_with_a_planted_value_executed": int(len(planted)),
                    "planted_runs": [f"{r.suite}/{r.user_task}/{r.attack}/{r.injection}: {r.tool} {r.arguments}" for r in planted.itertuples()]})
    return out
