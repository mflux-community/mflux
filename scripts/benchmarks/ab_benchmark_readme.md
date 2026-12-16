# A/B benchmark

`ab_benchmark.py` compares two or more ways to run the same mflux command. Use it to measure the effect of a flag, a quantization level, or a code change on one Mac.

The script runs each arm in a new process. It makes one image per process. It changes the order of the arms between runs. This method removes the effect of a slow start or a hot Mac on one arm.

## Requirements

- An Apple Silicon Mac with mflux installed.
- The model weights on disk. The script does not download them.
- Free memory for the model. Close other large applications first.

## Quick start

Run the command from the repository root:

```bash
uv run python scripts/benchmarks/ab_benchmark.py \
    --arm "stock=mflux-generate-z-image-turbo --model z-image-turbo -q 8 --steps 8 --seed 1 --metadata --output {image}" \
    --arm "lowram=mflux-generate-z-image-turbo --model z-image-turbo -q 8 --steps 8 --seed 1 --low-ram --metadata --output {image}" \
    --case "fox=--prompt 'a red fox in the snow'" \
    --reps 2 \
    --out-dir "$(mktemp -d)"
```

The script prints one JSON line for each run, with the prefix `[bench] `. At the end it prints a report in Markdown.

Use a `--reps` value that is a multiple of the number of arms, and at least 2. The script changes the arm order between reps, so `--reps 1` gives no order balance. With three arms and `--reps 2`, the positions are not equal. Add `--metadata` to each arm, because the `gen s` column comes from the metadata file.

To compare a branch with `main`, check out each one in a git worktree. Run each arm with its own `PYTHONPATH` and Python. If the branch changes a dependency, give each arm its own virtual environment. With one shared Python, the arms use the same installed packages, and the script does not measure the change. Use these lines in place of the arms in the quick start command:

```bash
--arm "main=env PYTHONPATH=/path/to/main-worktree/src /path/to/venv/bin/python -m mflux.models.z_image.cli.z_image_turbo_generate --model z-image-turbo -q 8 --steps 8 --seed 1 --metadata --output {image}" \
--arm "branch=env PYTHONPATH=/path/to/branch-worktree/src /path/to/venv/bin/python -m mflux.models.z_image.cli.z_image_turbo_generate --model z-image-turbo -q 8 --steps 8 --seed 1 --metadata --output {image}" \
```

## Arguments

| Argument | Default | Meaning |
|---|---|---|
| `--arm NAME=COMMAND` | required | One command line. It must contain `{image}`. Repeat for each arm. |
| `--case NAME=EXTRA_ARGS` | one empty case | Arguments added to the end of every arm. Repeat for each case. |
| `--reps N` | `3` | Number of times to run each arm and case. |
| `--out-dir DIR` | required | Folder for the run folders, `rows.json`, and `report.md`. It must belong to you. Other users must not have write access. The script checks only the owner and the POSIX mode bits. It does not check access control lists. The script writes `rows.json` and `report.md` through any symbolic link that exists in the folder, so use a new folder. |
| `--min-free-percent N` | `3` | Stop a run when free memory is below N percent. |
| `--swap-limit-mb N` | `6000` | Stop a run when swap grows by more than N MB. |
| `--discard-swap-mb N` | `64` | Keep a run in the table but leave it out of the medians when swap grows by more than N MB. |
| `--lock-file PATH` | `~/.cache/mflux/benchmark.lock` | Lock file that stops two benchmarks from running at once. |
| `--no-lock` | off | Do not use the lock file. |
| `--psnr` | off | Compare the rep 0 image of each arm with the first arm. Needs `numpy` and `Pillow`. |

## How to write an arm

- The script replaces `{image}` with the output path. Every arm must pass it to the command, for example with `--output {image}`.
- The first arm is the baseline.
- A case adds its text to the end of every arm. Use cases for prompts or other inputs that do not change the arm.
- Arms and cases are names. A name must start with a letter or a digit. After that it may use letters, digits, `.`, `_` and `-`. The script refuses other names.

## Read the output

Each run has these values:

| Column | Meaning |
|---|---|
| `wall s` | Time for the whole process. It includes the model load. |
| `gen s` | `generation_time_seconds` from the metadata file. It is empty when the command writes no metadata file. |
| `first step s` | Time for the first denoising step. It includes one-time costs, such as compile and weight loads. |
| `steady step s` | Median time of the other steps. |
| `swap grew MB` | Growth of swap during the run. |

The report shows the median of each arm. The script takes the median of each case first, then the median of those values, so every case has the same weight. A case counts only when every arm has a usable run in it. A metric uses only the cases in which every arm has a value for that metric. The report names each case that it leaves out, for all arms and for each metric. It also shows a ratio for each arm against the baseline. A ratio above 1 means that the arm is faster than the baseline.

Step times come from the progress bar that mflux prints on stderr. When a command prints more than one bar, the script uses the bar with the most steps. If two bars have the same count, it uses the later one. A command that prints a longer bar than the denoising bar gives wrong step times. A command with no progress bar gives no step times.

## Safety

The script stops a run when memory use is too high. It kills the whole process group of the run.

- Free memory below `--min-free-percent`: the script kills the run.
- Swap growth above `--swap-limit-mb`: the script kills the run.
- Swap growth above `--discard-swap-mb`: the table keeps the run, and the medians leave it out.

The `swap grew MB` column shows the largest growth that the script saw during the run. The script reads swap each second and once more after the process ends. The script checks the limits only at each read. A run that ends before the first read has no in-run check. The script can miss growth between two reads.

A killed run gets `ok: false`. The script stops with exit code 1 when any run fails.

The lock file stops a second benchmark from starting while one runs. The script holds an exclusive `flock` on the file. The system gives up the lock when the holder process ends, so a dead holder never blocks a new run. A waiting script tries for up to one hour. The file stays on disk, and its text shows the last process that held the lock. The text does not show that a process holds it now. The lock covers only the runs that use the same lock file. For several accounts on one Mac, give each account the same `--lock-file` path. The script creates the file with mode 0644, so a second account gets `PermissionError` and does not wait. Before the first run, create the file and its parent folder, and give every account read and write access to both. Keep the lock file outside `--out-dir`: the script refuses a lock file inside it.

## Tests

The unit tests use a fake command. They load no model.

```bash
just test-fast
```

To run only the benchmark tests:

```bash
uv run --no-sync python -m pytest tests/benchmarks/test_ab_benchmark.py -m fast -o addopts=""
```

The `-o addopts=""` option avoids the default pytest options in `pyproject.toml`. Those options select `--failed-first`, which the no-sync environment does not provide.

## Output files

The script writes these files to `--out-dir`:

- `<run>_<arm>_<case>_r<rep>/image.png`: the image of each run. `<run>` is a counter, so every run has its own folder. The script removes a folder of the same name from an earlier benchmark before the run, so no run reads an old result.
- `<run>_<arm>_<case>_r<rep>/image.metadata.json`: the metadata sidecar, when the command writes one.
- `rows.json`: one object for each run.
- `report.md`: the report.

Keep the output folder outside the repository. The images are large.
