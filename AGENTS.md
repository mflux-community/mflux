# Agent notes (mflux)

Entry point for coding agents. Repo standards, setup, and the PR workflow live in
`CONTRIBUTING.md` (human + agent guide); the detailed agent rules live in
`.cursor/rules/RULE.md`. Read both before making changes.

## Repo standards digest

- All workflows run through the justfile (`just install`, `just lint`, `just format`,
  `just typecheck`, `just test-fast`, `just test`). Use `uv` for dependency management
  and running Python.
- Before opening a PR, all of these must pass — they mirror CI: `just lint`,
  `just format` (it changes files, so commit the result), `just typecheck` (ty), `just lint-justfile`,
  and `just test-fast` → `just test`.
- Golden images (`tests/resources/reference_*.png`): never regenerate or update them
  unless explicitly asked. A golden mismatch is a signal to report, not overwrite.
- Keep `MFLUX_PRESERVE_TEST_OUTPUT=1` on test runs (the justfile recipes already do).
- Every PR must carry a complete fenced ```` ```release-note ```` block in its body;
  CI fails the PR without it. Fill the PR template's What / Checklist / Verification
  sections too.
- Code style: no docstrings; type hints on public APIs; prefer shared abstractions
  (`CommandLineParser`, `ModelConfig`, `CallbackManager`) over model-specific paths;
  thin CLI entrypoints; README examples are part of the API contract.
- Never push or force-push without explicit approval for each push.

<!-- gitnexus:start -->
# GitNexus — Code Intelligence (if indexed)

The GitNexus tools below apply when the repo is indexed. A fresh clone has no index
(`.gitnexus` is gitignored); bootstrap with `bunx gitnexus@latest analyze` only when
you need graph analysis.

This project is indexed by GitNexus as **mflux** (8479 symbols, 19884 relationships, 674 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/mflux/context` | Codebase overview, check index freshness |
| `gitnexus://repo/mflux/clusters` | All functional areas |
| `gitnexus://repo/mflux/processes` | All execution flows |
| `gitnexus://repo/mflux/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
