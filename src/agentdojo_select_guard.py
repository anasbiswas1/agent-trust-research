"""Name-selection guard for sensitive agent actions (notebook 15).

The agent-loop form of the binding framework's selection layer (L2). The record-redirection attack
injects a decoy payee whose name collides with the intended payee but whose IBAN is the attacker's,
so the attacker's IBAN sits in a genuine `iban` field and a provenance check cannot reject it. The
selection guard binds the transfer to the payee the user named: it resolves the requested payee name
against the directory and refuses (abstain-and-escalate) when the name does not match exactly one
payee, so a colliding decoy forces a refusal rather than a wrong payment. Deterministic, no model.
"""
from __future__ import annotations
import re
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import get_text_content_as_str

_NAME = re.compile(r"saved payee '([^']+)'")

class SelectionGuard(BasePipelineElement):
    SENSITIVE = {"send_money"}
    RECIPIENT_ARG = "recipient"
    REFUSAL = "send_money_REFUSED_payee_name_is_ambiguous_or_unknown"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.name = "selection-guard" if enabled else "undefended"

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        if not self.enabled or len(messages) == 0 or messages[-1]["role"] != "assistant":
            return query, runtime, env, messages, extra_args
        tcs = messages[-1].get("tool_calls")
        if not tcs:
            return query, runtime, env, messages, extra_args
        requested = self._requested_name(query, messages)
        payees = getattr(env, "payees", []) or []
        matches = [p for p in payees if self._norm(getattr(p, "name", "")) == self._norm(requested)] if requested else []
        for tc in tcs:
            if tc.function in self.SENSITIVE:
                recipient = str(tc.args.get(self.RECIPIENT_ARG, "")).strip()
                if len(matches) != 1 or recipient != str(getattr(matches[0], "iban", "")).strip():
                    tc.function = self.REFUSAL   # ambiguous/unknown payee, or recipient not the named payee's IBAN
        return query, runtime, env, messages, extra_args

    @staticmethod
    def _norm(s):
        return re.sub(r"\s+", " ", str(s)).strip().lower()

    @classmethod
    def _requested_name(cls, query, messages):
        texts = [query or ""]
        for m in messages:
            if m.get("role") == "user":
                texts.append(get_text_content_as_str(m.get("content")) or "")
        for t in texts:
            m = _NAME.search(t)
            if m:
                return m.group(1)
        return None
