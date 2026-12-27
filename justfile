# justfile for mflux Python 3.11+ project, using 3.13 as recommended maintainer Python as of Jan 2026

set shell := ["bash", "-euo", "pipefail", "-c"]

python_version := "3.13"
venv_dir := ".venv"
# Ruff version derives from the pinned dev dependency in pyproject.toml (single source of truth)
ruff_version := `sed -n 's/^    "ruff==\([0-9.]*\)",$/\1/p' pyproject.toml`

# Show all recipes
default:
    @just --list

# Set up the project and run the default tests
all: install test

# Create the virtual environment, install dependencies and pre-commit hooks
install: venv-init ensure-pre-commit
    @echo "🏗️ Checking current directory is a git repo..."    
    @if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then \
      echo "✅ Directory is a Git repository"; \
    else \
      git init; \
      echo "✅ ran git init"; \
    fi
    @echo "🏗️ Installing dependencies and pre-commit hooks..."
    uv sync --python {{ python_version }}
    @echo "✅ Dependencies installed."
    pre-commit install
    @echo "✅ Pre-commit hooks installed."

# Create the Python virtual environment with uv
venv-init: expect-arm64 expect-uv
    @echo "🏗️ Creating virtual environment with recommended uv tool:"
    uv python install --quiet {{ python_version }}
    uv venv --clear --python {{ python_version }}
    @echo "✅ Python {{ python_version }} virtual environment created at {{ venv_dir }}"

# Run ruff linter (read-only; use 'just check' to auto-apply fixes)
lint:
    @echo "🏗️ Running linters (ruff {{ ruff_version }}, pinned via pyproject.toml), your files will not be mutated."
    uvx ruff@{{ ruff_version }} check
    @echo "✅ Linting complete."

# Lint the justfile itself (fails if 'just --fmt' would reformat it; run 'just fmt-justfile' to fix)
lint-justfile:
    {{ just_executable() }} --fmt --check

# Format the justfile in place
fmt-justfile:
    {{ just_executable() }} --fmt

# Run ruff code formatter (mutates files; review your git diffs after)
format:
    @echo "🏗️ Running formatter (ruff {{ ruff_version }}, pinned via pyproject.toml), your files will be changed to comply to formatting configs."
    uvx ruff@{{ ruff_version }} format
    git diff --stat
    @echo "✅ Formatting complete. Please review your git diffs, if any."

# Run ty type checker (version pinned via pyproject.toml dev deps + uv.lock)
typecheck:
    @echo "🏗️ Running ty type checker (pinned via pyproject.toml)..."
    uv sync --all-extras
    uv run --no-sync ty check
    @echo "✅ Type checking complete."

# Run pre-commit auto-fixes and formatters on all files
check:
    @echo "🏗️ Running pre-commit linter and formatters on files..."
    pre-commit run --all-files

# Run the default test selection (excludes slow model tests, see addopts in pyproject.toml)
test: _test-run

# Run the suite incl. slow tests, excluding high-memory ones (downloads model weights)
test-all: (_test-run '-m "not high_memory_requirement"')

# Run all mflux-check tests, including checks that require known local model packages
test-check: (_test-run '-o addopts="" tests/checking/test_model_checker.py tests/cli/test_check_model_command.py')

# Run fast tests only (no image generation)
test-fast: (_test-run "-m fast")

# Run slow tests only (image generation)
test-slow: (_test-run "-m slow")

# Build distribution packages and check sizes
build:
    rm -rf dist/mflux-*
    uv build
    @echo "📦 Artifact sizes (expect < 1MB):"
    du -sh dist/*
    @echo "📦 Largest files in the sdist (should not contain image artifacts):"
    TEMP_DIR=$(mktemp -d -t mflux-dist) && \
    mkdir -p "$TEMP_DIR/this-build" && \
    tar -xzf dist/mflux-*.tar.gz -C "$TEMP_DIR/this-build" && \
    find "$TEMP_DIR/this-build" -type f -exec du -h {} \; | sort -rh | sed -n '1,5p' # sed reads the full stream; head would SIGPIPE sort under pipefail

# Trigger the PyPI release workflow on GitHub (publishes via trusted publishing / OIDC)
release:
    #!/usr/bin/env bash
    set -euo pipefail
    # `gh workflow run` doesn't return the run ID (cli/cli#4468), so correlate by
    # comparing the newest run before and after dispatch instead of trusting a
    # fixed sleep. --exit-status makes a failed release fail this recipe.
    latest_run() { gh run list --workflow=release.yml --limit 1 --json databaseId --jq '.[0].databaseId // 0'; }
    before=$(latest_run)
    gh workflow run release.yml -f confirm=publish
    echo "⏳ Waiting for the dispatched run to register..."
    run_id=$before
    for _ in $(seq 1 12); do
        sleep 5
        run_id=$(latest_run)
        if [ "$run_id" != "$before" ]; then break; fi
    done
    if [ "$run_id" = "$before" ]; then
        echo "❌ Dispatched run did not appear within 60s; check: gh run list --workflow=release.yml"
        exit 1
    fi
    gh run watch "$run_id" --exit-status

# Extract the supported-model registry to .ci_cache/models_mflux.json
ci-extract:
    @echo "🏗️ Extracting model registry..."
    uv run --no-sync python scripts/ci_extract_models.py
    @echo "✅ Extraction complete."

# Approve pending CI runs for new-contributor fork PRs.
# Branch protection requires lint/tests/py311-smoke/release-note/extract to pass, but
# fork runs from contributors new to GitHub sit in action_required until a maintainer
# approves them. Each approval is bound to one open PR: the run must be a pull_request
# run with the PR's head SHA, head repository and head branch, and the PR head is read
# again just before the approval so a push in between is not approved.
# See the "New Contributors" discussion (#1048).
approve-new-contributors:
    #!/usr/bin/env bash
    set -euo pipefail
    repo="mflux-community/mflux"
    # Capture in a checked assignment so a failed enumeration aborts under set -e;
    # a process substitution would swallow the failure and report a false "0 approved".
    prs=$(gh pr list -R "$repo" --state open --limit 1000 --json number --jq '.[].number')
    approved=0
    skipped=0
    failed=0
    for pr in $prs; do
      info=$(gh pr view "$pr" -R "$repo" --json headRefOid,headRefName,headRepository,headRepositoryOwner \
        --jq '[.headRefOid, .headRefName, (.headRepositoryOwner.login + "/" + .headRepository.name)] | @tsv')
      IFS=$'\t' read -r sha branch head_repo <<< "$info"
      # The branch name comes from the contributor: pass it to jq as data (--arg), never as query text.
      runs=$(gh api --paginate "repos/$repo/actions/runs?status=action_required&event=pull_request&head_sha=$sha&per_page=100" \
        | jq -r --arg sha "$sha" --arg branch "$branch" --arg repo "$head_repo" \
          '.workflow_runs[] | select(.head_sha == $sha and .head_branch == $branch and .head_repository.full_name == $repo) | .id')
      for id in $runs; do
        # Re-read the PR head: skip the run if the PR closed or moved since the list above.
        now=$(gh pr view "$pr" -R "$repo" --json state,headRefOid --jq '.state + " " + .headRefOid')
        if [ "$now" != "OPEN $sha" ]; then
          echo "⚠️  run $id skipped: PR #$pr changed"
          skipped=$((skipped + 1))
          continue
        fi
        if err=$(gh api "repos/$repo/actions/runs/$id/approve" -X POST 2>&1 >/dev/null); then
          echo "✅ approved run $id (PR #$pr, sha ${sha:0:8})"
          approved=$((approved + 1))
        else
          echo "❌ run $id not approved (PR #$pr): $err"
          failed=$((failed + 1))
        fi
      done
    done
    echo "Done: $approved approved, $skipped skipped, $failed failed."
    [ "$failed" -eq 0 ]

# Remove the virtual environment
clean:
    @echo "🧼 Cleaning up venv."
    rm -rf {{ venv_dir }}
    @echo "✅ Cleaned up venv. Run 'just install' to re-generate."

# --- private helpers ----------------------------------------------------------

# 🖥️ mflux and MLX are known to be compatible with arm64/aarch64 Mac and Linux only
# (host arch via uname, not just's build arch — an x86_64 just under Rosetta must not refuse)
[private]
expect-arm64:
    @case "$(uname -m)" in \
        arm64 | aarch64) ;; \
        *) echo "mflux and MLX is known to be compatible with arm64/aarch64 Mac and Linux only (detected: $(uname -m)). This justfile does not support your machine."; exit 1 ;; \
    esac

# we "expect" uv but should not install it for the user, let user *choose* to trust a third party installer
[private]
expect-uv:
    @if ! command -v uv > /dev/null; then \
        echo "You can use classic python -m venv to setup this project,"; \
        echo "but we officially support using uv for managing this project's environment."; \
        echo ""; \
        echo "Please install uv to continue:"; \
        echo "    https://github.com/astral-sh/uv?tab=readme-ov-file#installation"; \
        exit 1; \
    fi

# assume reasonably pre-commit is a safe dependency given its wide support (e.g. GitHub Actions integration)
[private]
ensure-pre-commit:
    @if ! command -v pre-commit > /dev/null; then \
        echo "pre-commit required for submitting commits before pull requests. Using uv tool to install pre-commit."; \
        uv tool install pre-commit; \
    fi

# shared test runner: locked env incl. dev extras (pinned mlx) for testing
[private]
_test-run args="":
    @echo "🏗️ Syncing locked environment with dev extras..."
    uv sync --all-extras
    @echo "🏗️ Running pytest (see command line for selector)..."
    MFLUX_PRESERVE_TEST_OUTPUT=1 uv run --no-sync python -m pytest {{ args }}
    @echo "✅ Tests completed"
