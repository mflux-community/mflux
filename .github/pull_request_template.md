## What

<!-- A headline sentence, then the benefits for each group of users. Link issues: Fixes #... -->

## Checklist (definition of done)

- [ ] **Tests added/updated run in CI by default**
Run `just test`.
Only mark `@pytest.mark.slow`, `@pytest.mark.high_memory_requirement`, or `@pytest.mark.known_model` when a test exceeds CI's time or memory budget (typically weight downloads / image generation) or requires a locally installed known model. The default test selection and default CI exclude all three markers.<br><br>
- [ ] **`ruff check` and `ruff format` are clean**
`uv run ruff` uses the version pinned in the dev dependencies of `pyproject.toml`, which is the single source of truth for pre-commit and CI; `pre-commit run -a` covers it locally.<br><br>
- [ ] **`ty check` is clean**
`just typecheck` (the type checker version is pinned in `pyproject.toml` dev deps; CI runs it after pytest).<br><br>
- [ ] **Justfile formatting is clean**
`just lint-justfile` passes; fix with `just fmt-justfile` if needed.<br><br>
- [ ] **Golden images untouched unless explicitly asked**
Do not regenerate `tests/resources/reference_*.png` to make a test green — report the mismatch instead.<br><br>
- [ ] **Release note block below filled in**
Every PR gets a note. Do not write `none`.<br><br>
- [ ] **Docs updated where behavior changed**
README examples/table rows are part of the API contract (see `.cursor/rules/RULE.md`).<br><br>
- [ ] **New model: shared config wiring**
aliases, default steps, mflux-save dispatch, capabilities, completions, thin CLI entrypoint and `src/mflux/models/<name>/README.md`. CI-manifest wiring: `scripts/ci_extract_models.py` `OVERLAY` for every `AVAILABLE_MODELS` key (or `EXTRA_ENTRIES` for standalone tools), then run `just ci-extract`.<br><br>
- [ ] **New/changed CLI: ignored/rejected options declared**
`IGNORED_OPTIONS`/`REJECTED_OPTIONS` declared and `warn_ignored_options` actually called in `main()`, so `mflux-capabilities` stays truthful.

## Release note

```release-note
```

<!-- One or two sentences that describe the change, harvested into the release notes at
     release time. CI fails until you write the note. -->

## Verification

<!-- Commands you ran & what you observed - include generated images/screenshots for model-affecting changes. -->
