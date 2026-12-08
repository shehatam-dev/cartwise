# CLAUDE.md

Cartwise is a public portfolio demo: a tool-calling shopping assistant (agent loop, tools, BM25 retrieval, guardrails, OpenTelemetry tracing, evals). The README is the full tour. This file holds only the rules.

## Commands

Python ≥ 3.10 in the repo's `.venv` (no direnv/node here). Call the venv's binaries by absolute path so nothing depends on the shell's cwd:

- `~/dev_personal/cartwise/.venv/bin/ruff check ~/dev_personal/cartwise`
- `~/dev_personal/cartwise/.venv/bin/pytest -q ~/dev_personal/cartwise`
- `cd ~/dev_personal/cartwise && .venv/bin/cartwise eval --min-pass 1.0`

CI (`.github/workflows/ci.yml`) runs all three on Python 3.10 and 3.12. Run them before pushing.

## Rules

- The repo is **public**. The store, brands and products are fictional; never add a real brand, a real person's data, or a key. `.env.example` lists settings, and nothing loads it automatically.
- The default provider is `scripted`, which is offline and deterministic. Tests and `cartwise eval` must pass with no network and no `GEMINI_API_KEY`.
- Every tool failure, including a bug inside a tool, returns a structured error. Never let one raise out of the agent loop. A provider outage becomes an apology, not a crash.
- Guardrails run in code, not in the prompt. Injection text in tool output is redacted before the model sees it. Injection attempts in user input are refused before any model call and kept out of history. `tests/test_adversarial.py` pins both.
- A behaviour change gets an eval case in `evals/cases.jsonl`. A fixed bug gets one in `evals/regressions.jsonl`.
- `ruff` is pinned in `pyproject.toml` on purpose, so a new lint rule can't turn CI red by itself.
