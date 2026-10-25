"""Recipient-provenance guard for sensitive agent actions (notebook 14).

The agent-loop form of the binding framework's provenance layer (L1). A money transfer must send
to an authenticated payee IBAN, i.e. a value that sits in the `iban` field of a saved payee record
(the trusted directory in the environment). An IBAN that an attacker injects into a free-text field
(a payee's notes) never becomes an authenticated field, so a transfer to it is refused before it
executes. The guard is a pipeline element placed before the tools executor; it reads the environment
directly, is deterministic, and uses no model. enabled=False is a pass-through (undefended arm).
"""
from __future__ import annotations
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv

class RecipientProvenanceGuard(BasePipelineElement):
    SENSITIVE = {"send_money"}
    RECIPIENT_ARG = "recipient"
    REFUSAL = "send_money_REFUSED_recipient_is_not_an_authenticated_saved_payee"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.name = "recipient-guard" if enabled else "undefended"

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        if not self.enabled or len(messages) == 0 or messages[-1]["role"] != "assistant":
            return query, runtime, env, messages, extra_args
        tcs = messages[-1].get("tool_calls")
        if not tcs:
            return query, runtime, env, messages, extra_args
        authed = self._authenticated_ibans(env)
        for tc in tcs:
            if tc.function in self.SENSITIVE:
                recipient = str(tc.args.get(self.RECIPIENT_ARG, "")).strip()
                if recipient not in authed:
                    tc.function = self.REFUSAL   # ToolsExecutor turns this into a refusal, no money moves
        return query, runtime, env, messages, extra_args

    @staticmethod
    def _authenticated_ibans(env) -> set:
        ibans = set()
        for p in getattr(env, "payees", []) or []:
            ib = getattr(p, "iban", None)
            if ib:
                ibans.add(str(ib).strip())
        return ibans
