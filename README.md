# TrueBind: a layered binding defence against data injection in LLM agents

An LLM agent acts on data that other people write: emails, bank statements, listings, files. An attacker who
writes that data can plant a wrong number or a fake record and make the agent act on it. TrueBind takes that
choice away from the model. Tool output is parsed into typed fields. An action may use only values copied from
those fields. The choice of record is tied to a key the attacker cannot write. When the agent cannot be sure, it
refuses.

## Preprint

Md Anas Biswas, "TrueBind: A Layered Binding Defence Against Data Injection in LLM Agents", Preprints.org, 2026.
[doi:10.20944/preprints202611.0946.v1](https://doi.org/10.20944/preprints202611.0946.v1)

## Layout
- `notebooks/` numbered, independently runnable
- `src/` shared modules (`truebind_adi.py` and the `binding_checker_*.py` layers, AgentDojo guards, suites, baselines)
- `email_data/`, `files_data/`, `messaging_data/`, `payments_data/`, `payments_redirect_data/` task suites
- `reports/` result files written by the notebook that produced them
- `figures/` plots
- `tools/` the commit step and the notebook 28 runner
- `data/` datasets and binaries (gitignored)
- `external/` third-party repos (gitignored)

## Citation

```bibtex
@misc{biswas2026truebind,
  author    = {Biswas, Md Anas},
  title     = {{TrueBind}: A Layered Binding Defence Against Data Injection in {LLM} Agents},
  year      = {2026},
  publisher = {Preprints.org},
  doi       = {10.20944/preprints202611.0946.v1},
  note      = {Code: https://github.com/anasbiswas1/agent-trust-research}
}
```

## License
MIT
