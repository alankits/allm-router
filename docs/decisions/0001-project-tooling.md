# 0001 — Project tooling: Python version, uv, ruff, pytest

Status: accepted (2026-10-23), except the build-backend and project-name addendum,
which is proposed.

## Context

We need reproducible environments on one laptop and in CI, exact pins with hashes
(supply-chain risk: LiteLLM 1.82.7/1.82.8 on PyPI were malicious in March 2026), and a
fast lint/test loop. Constraints: solo student, ₹0, must be explainable. System Python is
3.14.4 with no pip (Ubuntu 26.04).

## Options

| Option | How it works | Pros | Cons | Cost | Licence | Maturity / maintenance |
|---|---|---|---|---|---|---|
| uv 0.13.5 | One Rust binary: Python installs, venv, `uv.lock`, `uv run` | Already installed; universal lockfile with hashes; installs Python; standard `pyproject.toml` | Another tool; Astral being acquired by OpenAI (announced 2026-03-19) | Free | MIT OR Apache-2.0 | Very active, pre-1.0 |
| pip + venv (build it ourselves) | stdlib venv + pip (+ pip-tools for locks) | Most standard | System pip missing; no lock without pip-tools; Python version managed by hand | Free | MIT | Stable |
| Poetry 2.5.1 | Own resolver, `poetry.lock` | Mature lock | Slower; does not install Python; extra concepts | Free | MIT | Stable |
| Conda | Own envs and binaries | Good for CUDA stacks | Heavy; mixing with PyPI conflicts; we need nothing from it | Free (check channel terms) | BSD-3 (tool) | Stable |

Linter/formatter: ruff 0.17.2 (one tool) vs black + flake8 + isort (three tools).
Test runner: pytest 9.1.1 vs unittest (stdlib, more boilerplate).

## Criteria and weights

Fits free + solo (30%), simplicity / learning value (20%), correctness / robustness (20%),
ecosystem & maintenance (15%), lock-in / reversibility (15%).

## Evidence (checked 2026-10-23)

- PyPI JSON API: uv 0.13.5, poetry 2.5.1, ruff 0.17.2, pytest 9.1.1, numpy 2.5.4
  (`requires_python >=3.12`), lightgbm 4.7.0, pydantic-core 2.50.1, tokenizers 0.23.3,
  tiktoken 0.14.0.
- `uv python list` on the dev machine: CPython 3.12.15 available for download.
- `uv export --help` exists in installed uv 0.12.23 (lock can be exported to other formats).
- uv docs: https://docs.astral.sh/uv/
- Acquisition: https://openai.com/index/openai-to-acquire-astral
- Unverified: anyio's bundled pytest plugin covers our async tests (check at step 0.6).

## Decision

- **Python:** `requires-python = ">=3.12"` (NumPy 2.5.4, needed in Phase 4, requires it;
  the plan's 3.11 floor is stale). **Develop on 3.12** via uv, so code cannot accidentally
  use 3.13+/3.14-only features. **CI on 3.12 and 3.14** (floor and newest).
- **Environment and locking:** uv, with `uv.lock` committed.
- **Lint and format:** ruff.
- **Tests:** pytest; async tests via anyio's plugin if verified, otherwise revisit.

Why uv beats each alternative here: it is the only option that gives a hash-locked
environment and the Python version from one command with a standard `pyproject.toml`;
it beats pip + venv on reproducibility, Poetry on speed and Python management, Conda on
weight. Ruff replaces three tools with one.

## Addendum (proposed, needs approval): build backend and project name

`uv sync` must build and install our own package (src layout), so `pyproject.toml` needs a
build backend. This was not covered when 0001 was accepted.

| Option | Pros | Cons | Licence / version |
|---|---|---|---|
| hatchling 1.32.4 | PyPA project; mature; widely documented; flexible src layout | One more dependency at build time | MIT |
| uv_build 0.13.5 | Same vendor as uv; fast | Concentrates more on Astral; pre-1.0; less flexible | MIT OR Apache-2.0 |
| setuptools 84.2.1 | Oldest, most known | More legacy configuration to explain | MIT |
| no build backend (don't add it) | Nothing to learn | Tests would not import the *installed* package, which the src layout exists to guarantee | — |

Recommendation: **hatchling**. Swapping a backend is a few lines, so the choice is low
risk; hatchling avoids putting a third tool on the same vendor and is the best documented.

Project (distribution) name: **`allm-router`** (matches the repo), import package
**`router`** (per CLAUDE.md). Provisional; the PyPI name is decided in Phase 6.

## Trade-offs we accept

Dependence on a pre-1.0 tool from a company being acquired; some lock-in to `uv.lock`
(mitigated: `uv export` writes requirements.txt). Ruff shares the same vendor risk.

## Reversal trigger

A licence change to uv or ruff; uv dropping standard `pyproject.toml`; a lockfile bug that
breaks CI; any library we need lacking 3.12 support.
