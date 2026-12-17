# Contributing to mflux

This guide is for human contributors and for AI coding agents working in this
repo. It covers setup, the verification commands CI runs, and what a pull
request must include. The detailed agent rules live in
[`.cursor/rules/RULE.md`](.cursor/rules/RULE.md); [`AGENTS.md`](AGENTS.md) is
the entry point for coding agents.

## Setup

- Clone the repository and change into it:

  ```sh
  git clone https://github.com/mflux-community/mflux.git
  cd mflux
  ```

- macOS arm64 (Apple Silicon) or arm64 Linux. The justfile refuses other
  architectures.
- [`just`](https://github.com/casey/just) (`brew install just`) and
  [`uv`](https://docs.astral.sh/uv/). CI uses just 1.58.0. All repo workflows run through the
  justfile; bare `just` lists every recipe. See
  [`JUSTFILE.md`](JUSTFILE.md) for the full recipe guide.
- `just install` creates `.venv`, synchronizes the locked dependencies, and
  installs the pre-commit hooks.

## Verifying changes (what CI runs)

Run all of these before opening a PR — they mirror the `Tests and Lint`
workflow in `.github/workflows/tests.yml`:

| Check | Command |
| --- | --- |
| Ruff lint + format | `just lint` (no file changes). `just format` changes files, so commit its result. `just check` runs `pre-commit run --all-files`. |
| Type checker (ty) | `just typecheck` |
| Justfile formatting | `just lint-justfile` (fix with `just fmt-justfile`) |
| Tests | `just test-fast` first, then `just test` |

Ruff and ty versions are pinned in `pyproject.toml` dev dependencies — the
single source of truth that pre-commit and CI mirror.

### Tests and golden images

- Test recipes run pytest with `MFLUX_PRESERVE_TEST_OUTPUT=1`, so generated
  images stay on disk for inspection. Prefer the fast scope first:
  `just test-fast` → `just test-slow` → `just test`.
- Golden tests compare generated PNGs against `tests/resources/reference_*.png`.
  **Never regenerate or update reference images unless explicitly asked** —
  a golden mismatch is a signal to report, not a green light to overwrite.
- Only mark a test `@pytest.mark.slow`, `@pytest.mark.high_memory_requirement`,
  or `@pytest.mark.known_model` when it exceeds CI's time or memory budget
  (weight downloads, image generation) or requires a locally installed known
  model. The default test selection and default CI exclude all three markers
  and run everything else.

## Opening a pull request

1. The PR template at `.github/pull_request_template.md` pre-fills itself.
   Fill in every section:
   - **What** — a headline sentence, then benefits per user group; link issues
     (`Fixes #...`).
   - **Checklist** — the definition of done, including the items below.
   - **Release note** — a fenced ```` ```release-note ```` block with one or
     two sentences. CI fails the PR until it is filled in; `none` is not a
     note. The block is harvested into release notes at release time.
   - **Verification** — the commands you ran and what you observed. Include
     generated images or screenshots for model-affecting changes.
2. AI agents: use the `mflux-pr-docs` skill (`.cursor/skills/mflux-pr-docs/`)
   to draft the PR body — it fills the template, runs the same release-note
   regex check as CI, and shows you the result before anything is pushed.
   The `mflux-pr` skill covers the full PR sequence.
3. Automated reviews (CodeRabbit, Greptile) comment on every PR. Address or
   reply to their findings; they encode repo standards (MLX shape/dtype
   mismatches, missing `mx.eval` before host reads, quantization correctness).

### New models and CLI changes

The PR template checklist carries the full list. In short, a new model needs
shared config wiring (aliases, default steps, mflux-save dispatch,
capabilities, completions), a thin CLI entrypoint, a model README, the
`scripts/ci_extract_models.py` overlay with `just ci-extract` after it, and a
README table row. New or changed CLI options must be declared in
`IGNORED_OPTIONS`/`REJECTED_OPTIONS` so `mflux-capabilities` stays truthful.

## Code style

The authoritative list is the "Code style" section of
[`.cursor/rules/RULE.md`](.cursor/rules/RULE.md). Highlights: no docstrings;
type hints on public APIs; prefer shared abstractions (`CommandLineParser`,
`ModelConfig`, `CallbackManager`) over model-specific one-off paths; keep CLI
entrypoints thin; README examples are part of the API contract — update them
in the same pass when behavior changes.

## Git safety

- Never push or force-push without explicit approval for each push.
- Committing locally is fine and encouraged.
- Before a major squash or history rewrite, create a local backup branch at
  the current HEAD.

## Where things live

| Topic | File |
| --- | --- |
| Agent rules (style, CI, workflow) | `.cursor/rules/RULE.md` |
| Agent entry point | `AGENTS.md` |
| Justfile recipe guide | `JUSTFILE.md` |
| PR template | `.github/pull_request_template.md` |
| Agent skills | `.cursor/skills/` (symlinked into `.claude/skills/`) |
| Claude/Cursor setup for contributors | `docs/development/Claude-setup.md` |
| CI model extraction | `docs/ci/ci-extract-models.md` |