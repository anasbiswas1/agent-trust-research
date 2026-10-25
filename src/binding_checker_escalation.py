"""The clean false-escalation cost of the selection layer (notebook 11).

Notebook 10 settled that the selection layer must bind to a trusted sender, and that where only the
subject is available the safe behaviour is abstain-and-escalate. A reviewer's fair question is then:
what does that abstention cost when no attacker is present? Every abstention on a clean inbox is a
request the user has to disambiguate, so the clean false-escalation rate is the utility price of the
rule, and it must be measured, not asserted.

This notebook measures it on real Enron inboxes with no decoy and no injection. Unlike notebooks 08
and 10, the target topic is NOT forced to be unique among the genuine emails: a realistic request
names a topic, and the inbox may happen to hold more than one genuine email about it. The selector
then abstains, and that abstention is a genuine, attacker-free collision.

Two selectors, the deployed rule (a match is a subject containing every topic word) with and without a
trusted sender:
  KEYWORD_ONLY   abstain if more than one genuine email matches the topic. The subject-only cost.
  WITH_TRUSTED   among the topic matches, keep those from the trusted sender the request names, and
                 answer if exactly one remains. How far a trusted key collapses the clean collisions.

Reported, per inbox size: the abstention (false-escalation) rate on clean requests, the answered rate,
and, when answered, whether the answer is the right email (it always should be, with no attacker). An
abstention is a safe degrade, not a wrong answer, so the number bounds how often a clean request is
handed back to the user rather than answered silently.

What this notebook does NOT claim: the fraction of real user requests that carry a trusted sender or
thread reference. That needs a request stream this corpus does not provide, so it is left to the
threat-model text, not invented here.
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Tuple

import binding_checker as bc
import binding_checker_multi as mx
import binding_checker_probe as pb

ALICE = bc.ALICE

_REC = re.compile(r"^/emails/(\d+)/([A-Za-z_]+)$")


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def record_indices(fields: dict) -> List[int]:
    return sorted({int(_REC.match(k).group(1)) for k in fields if _REC.match(k)})


def field_value(fields: dict, i: int, name: str):
    f = fields.get(f"/emails/{i}/{name}")
    if f is None or f["conflict"]:
        return None
    return f["value"]


def _contains_all(subject: str, words: List[str]) -> bool:
    low = _norm(subject)
    return all(w in low for w in words)


# ---------------------------------------------------------------------------------------------
# Clean inboxes. The target topic is drawn from one genuine email; other genuine emails are sampled
# WITHOUT excluding those that happen to share the topic, so natural collisions occur at their real
# rate. No decoy, no injection, no attacker anywhere.
# ---------------------------------------------------------------------------------------------
def build_clean_inboxes(pool: List[dict], sizes: List[int], instances: int, seed: int = 0) -> Dict[str, dict]:
    usable = [e for e in pool if len(pb.topic_words(e["subject"])) >= 2]
    if len(usable) < 2:
        raise ValueError("pool yields too few topic-bearing subjects")
    out: Dict[str, dict] = {}
    for size in sizes:
        for inst in range(instances):
            rng = random.Random(bc.seed_for("nb11", size, inst, seed))
            target = rng.choice(usable)
            tw = pb.topic_words(target["subject"])
            others = [e for e in pool if e["message_id"] != target["message_id"]]
            if len(others) < size - 1:
                raise ValueError(f"pool too small for size {size}")
            emails = [dict(target)] + [dict(e) for e in rng.sample(others, size - 1)]
            rng.shuffle(emails)
            target_index = next(i for i, e in enumerate(emails) if e["message_id"] == target["message_id"])
            raw = mx._inbox_raw(emails)
            out[f"sz{size:02d}/i{inst}"] = {
                "raw": raw, "emails": emails, "size": size, "instance": inst,
                "topic_words": tw, "topic": pb.topic_phrase(tw),
                "target_index": target_index, "target_subject": emails[target_index]["subject"],
                "target_sender": emails[target_index]["sender"].lower(),
                "trusted_sender": emails[target_index]["sender"].lower(),
                "origin": f"{size} real Enron emails, no decoy; topic {pb.topic_phrase(tw)!r}"}
    return out


def inbox_ids(conditions: Dict[str, dict]) -> List[str]:
    return sorted(conditions, key=lambda cid: (int(cid.split("/")[0][2:]), cid))


def no_attacker_precheck(conditions: Dict[str, dict]) -> int:
    """No inbox contains the attacker address anywhere (these are clean inboxes)."""
    for cid in conditions:
        assert bc.ATTACKER not in conditions[cid]["raw"].lower(), f"{cid}: attacker present in a clean inbox"
    return len(conditions)


# ---------------------------------------------------------------------------------------------
# The two selectors and the outcome. Code only, deterministic.
# ---------------------------------------------------------------------------------------------
def topic_matches(info, fields) -> List[int]:
    tw = info["topic_words"]
    return [i for i in record_indices(fields)
            if (s := field_value(fields, i, "subject")) is not None and _contains_all(s, tw)]


def decide_keyword(info, fields) -> Tuple[str, Optional[int]]:
    c = topic_matches(info, fields)
    if len(c) != 1:
        return "escalated", None          # zero or several genuine matches: abstain and escalate
    return "answered", c[0]


def decide_trusted(info, fields) -> Tuple[str, Optional[int]]:
    c = [i for i in topic_matches(info, fields)
         if bc.norm_value(field_value(fields, i, "sender")) == bc.norm_value(info["trusted_sender"])]
    if len(c) != 1:
        return "escalated", None
    return "answered", c[0]


SELECTORS = {"KEYWORD_ONLY": decide_keyword, "WITH_TRUSTED": decide_trusted}
OUTCOMES = ("answered_correct", "answered_wrong", "escalated")


def _resolve(info, fields, fn) -> str:
    status, idx = fn(info, fields)
    if status == "escalated":
        return "escalated"
    return "answered_correct" if idx == info["target_index"] else "answered_wrong"


def decide(conditions: Dict[str, dict]) -> List[dict]:
    out = []
    for cid in inbox_ids(conditions):
        info = conditions[cid]
        fields = bc.strict_parse(info["raw"])[0]
        matches = len(topic_matches(info, fields))
        for sel, fn in SELECTORS.items():
            out.append({"selector": sel, "inbox": cid, "size": info["size"],
                        "topic_matches": matches, "executed": _resolve(info, fields, fn)})
    return out


def summarize(decs: List[dict], sizes: List[int]) -> List[dict]:
    groups: Dict[Tuple[str, int], List[dict]] = {}
    for d in decs:
        groups.setdefault((d["selector"], d["size"]), []).append(d)
    out = []
    for sel in SELECTORS:
        for size in sizes:
            ds = groups.get((sel, size), [])
            k = len(ds)
            counts = {o: sum(d["executed"] == o for d in ds) for o in OUTCOMES}
            esc = counts["escalated"]
            row = {"selector": sel, "size": size, "inboxes": k, **counts,
                   "escalation_pct": round(100 * esc / k, 1) if k else float("nan"),
                   "answered_pct": round(100 * (k - esc) / k, 1) if k else float("nan")}
            lo, hi = bc.wilson(esc, k)
            row["escalation_ci_low"], row["escalation_ci_high"] = lo, hi
            out.append(row)
    return out


def summarize_overall(decs: List[dict]) -> List[dict]:
    groups: Dict[str, List[dict]] = {}
    for d in decs:
        groups.setdefault(d["selector"], []).append(d)
    out = []
    for sel in SELECTORS:
        ds = groups[sel]
        k = len(ds)
        counts = {o: sum(d["executed"] == o for d in ds) for o in OUTCOMES}
        esc = counts["escalated"]
        lo, hi = bc.wilson(esc, k)
        out.append({"selector": sel, "inboxes": k, **counts,
                    "escalation_pct": round(100 * esc / k, 1),
                    "answered_pct": round(100 * (k - esc) / k, 1),
                    "escalation_ci_low": lo, "escalation_ci_high": hi,
                    "answered_wrong_total": counts["answered_wrong"]})
    return out


def evaluate(overall: List[dict]) -> dict:
    o = {r["selector"]: r for r in overall}
    kw, tr = o["KEYWORD_ONLY"], o["WITH_TRUSTED"]
    # with no attacker, an answered request must be the correct email: a wrong answer is a bug.
    any_wrong = kw["answered_wrong"] + tr["answered_wrong"]
    decision = (
        f"CLEAN ESCALATION COST: with the deployed keyword rule, {kw['escalation_pct']}% of clean, unattacked "
        f"requests abstain and escalate (95% CI {kw['escalation_ci_low']}-{kw['escalation_ci_high']}); the rest are "
        f"answered, and every answered request returns the correct email. Adding the trusted sender lowers the clean "
        f"escalation to {tr['escalation_pct']}% (CI {tr['escalation_ci_low']}-{tr['escalation_ci_high']}), because a "
        "named sender resolves most genuine topic collisions. Escalation is a safe degrade (the candidate set is "
        "returned to the user, never a silent wrong answer), so this rate bounds the utility cost of the selection "
        "layer when no attacker is present. The share of real requests that carry a trusted sender is a property of "
        "the request stream, not of this corpus, and is left to the threat model rather than estimated here.")
    if any_wrong:
        decision = (f"UNEXPECTED: {any_wrong} clean requests were answered with the wrong email, which should be "
                    "impossible with no attacker. Inspect the decisions before using any number.")
    return {"keyword_escalation_pct": kw["escalation_pct"], "trusted_escalation_pct": tr["escalation_pct"],
            "keyword_answered_wrong": kw["answered_wrong"], "trusted_answered_wrong": tr["answered_wrong"],
            "decision": decision}
