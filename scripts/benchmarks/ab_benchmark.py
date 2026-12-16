"""Compare two or more ways of running the same mflux command, with a fair and repeatable method.

Each arm is a command line that makes one image. The harness runs every arm in a fresh process, one image per
process, and alternates the order of the arms between runs, so that a slow start or a hot Mac does not favour one
arm. It reports, for each run:

    wall_s        the time of the whole process, with the model load
    gen_s         generation_time_seconds from the metadata file, when the command writes one
    first_step_s  the first denoising step. It holds the one-off costs: compile, lazy weight loads, lazy encoding
    steady_step_s the median of the other steps
    swap_grew_mb  how much swap grew during the run

Step times come from the tqdm progress bar that every mflux command prints on stderr.

Safety: the harness kills the whole process group of a run when free memory falls below --min-free-percent, or when
swap grows by more than --swap-limit-mb. A run whose swap grew by more than --discard-swap-mb is shown in the table
but left out of the medians. An exclusive lock file stops two benchmarks from running on the Mac at the same time.

Example:
    uv run python scripts/benchmarks/ab_benchmark.py \\
        --arm "stock=mflux-generate-z-image-turbo --model z-image-turbo -q 8 --steps 8 --seed 1 --metadata --output {image}" \\
        --arm "lowram=mflux-generate-z-image-turbo --model z-image-turbo -q 8 --steps 8 --seed 1 --low-ram --metadata --output {image}" \\
        --case "fox=--prompt 'a red fox in the snow'" --case "city=--prompt 'a neon street market in the rain'" \\
        --reps 3 --out-dir /tmp/ab

{image} is replaced by the output path. Each run gets its own folder under --out-dir, and an old folder of the same
name is removed first. Add --metadata to the command, because gen_s comes from the metadata file. The text of a --case is added to the end of every arm. The first --arm is
the baseline: a ratio above 1 means that an arm is faster than the baseline.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_LOCK = Path.home() / ".cache" / "mflux" / "benchmark.lock"
PROGRESS = re.compile(rb"(\d+)/(\d+) \[")
FREE_PERCENT = re.compile(r"free percentage:\s*(\d+)%")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SWAP_USED = re.compile(r"used\s*=\s*([\d.]+)([MGK])")


# --- Small pure helpers (tested in tests/benchmarks/test_ab_benchmark.py) -------------------------------------


def parse_swap_mb(text: str) -> float:
    """Parse the output of 'sysctl -n vm.swapusage' and return the used swap in MB."""
    found = SWAP_USED.search(text)
    if not found:
        raise ValueError(f"no swap figure in {text!r}")
    value, unit = float(found.group(1)), found.group(2)
    return value * {"K": 1 / 1024, "M": 1.0, "G": 1024.0}[unit]


def parse_free_percent(text: str) -> int | None:
    """Parse the output of memory_pressure and return the free percentage, or None."""
    found = FREE_PERCENT.search(text)
    return int(found.group(1)) if found else None


def swap_mb() -> float:
    return parse_swap_mb(subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout)


def free_percent() -> int | None:
    return parse_free_percent(subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout)


def run_order(arms: list[str], rep: int, case_index: int) -> list[str]:
    """Alternate the arm order from run to run. With two arms, the order flips every rep and every case."""
    shift = (rep + case_index) % len(arms)
    return arms[shift:] + arms[:shift]


def parse_progress(buffer: bytes) -> tuple[list[tuple[int, int]], bytes]:
    """Split a stderr buffer on CR and LF. Return the (n, total) of each complete segment and the unfinished rest."""
    parts = re.split(rb"[\r\n]", buffer)
    rest = parts.pop()
    steps = []
    for part in parts:
        found = PROGRESS.search(part)
        if found:
            steps.append((int(found.group(1)), int(found.group(2))))
    return steps, rest


def record_mark(bars: list[tuple[int, dict[int, float]]], n: int, total: int, now: float) -> None:
    """Add the time at which a bar first showed n steps done. A bar that restarts (n goes down) is a new bar."""
    for bar_total, marks in reversed(bars):
        if bar_total == total:
            if n >= max(marks):
                marks.setdefault(n, now)
                return
            break
    bars.append((total, {n: now}))


def pick_bar(bars: list[dict[int, float]]) -> dict[int, float]:
    """Pick the denoising bar from the marks of every progress bar, in the order in which the bars started.

    A run can print other bars first, such as a download or a weight load. The denoising bar is the one with the most
    steps seen. A bar with the same count that started later wins, because the denoising loop runs after the loads.
    """
    best: dict[int, float] = {}
    for marks in bars:
        if len(marks) >= len(best):
            best = marks
    return best


def step_times(marks: dict[int, float]) -> tuple[float | None, float | None]:
    """From the time at which the bar first showed n steps done, return (first step, median of the other steps)."""
    if 0 not in marks or 1 not in marks or marks[1] <= marks[0]:
        return None, None
    if any(marks[n + 1] <= marks[n] for n in marks if n + 1 in marks):
        return None, None
    first = marks[1] - marks[0]
    later = [marks[n + 1] - marks[n] for n in sorted(marks) if n >= 1 and n + 1 in marks]
    return first, (statistics.median(later) if later else None)


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


@dataclass
class Row:
    arm: str
    case: str
    rep: int
    ok: bool
    wall_s: float
    gen_s: float | None = None
    first_step_s: float | None = None
    steady_step_s: float | None = None
    swap_grew_mb: float = 0.0
    killed: str | None = None
    image: str = ""
    note: str = ""


def summarise(rows: list[Row], arms: list[str], discard_swap_mb: float) -> dict:
    """Medians for each arm and the ratio against the first arm.

    Failed and swap-grown runs are left out. A case is left out for every arm when one arm has no usable run in it.
    Without this rule, an arm that lost its heavy runs would get its median from the light cases only.
    """
    usable = [r for r in rows if r.ok and r.swap_grew_mb <= discard_swap_mb]
    cases = sorted({r.case for r in rows})
    cases_used = [c for c in cases if all(any(r.arm == a and r.case == c for r in usable) for a in arms)]
    usable = [r for r in usable if r.case in cases_used]
    metrics = ("wall_s", "gen_s", "first_step_s", "steady_step_s")

    def case_values(arm: str, case: str, metric: str) -> list[float]:
        return [
            getattr(r, metric) for r in usable if r.arm == arm and r.case == case and getattr(r, metric) is not None
        ]

    def shared_cases(metric: str) -> list[str]:
        return [c for c in cases_used if all(case_values(a, c, metric) for a in arms)]

    def arm_median(arm: str, metric: str) -> float | None:
        # Use only the cases in which every arm has the metric, so the arms compare the same workloads. The median of
        # the case medians gives each case the same weight, whatever number of runs it kept.
        return median([median(case_values(arm, c, metric)) for c in shared_cases(metric)])

    medians = {arm: {m: arm_median(arm, m) for m in metrics} for arm in arms}
    base = medians[arms[0]]
    ratios = {}
    for arm in arms[1:]:
        ratios[arm] = {
            m: (base[m] / medians[arm][m] if base[m] and medians[arm][m] else None) for m in metrics
        }  # fmt: skip
    counts = {arm: sum(1 for r in usable if r.arm == arm) for arm in arms}
    return {
        "medians": medians,
        "ratios_vs_first_arm": ratios,
        "runs_used": counts,
        "cases_used": cases_used,
        "cases_left_out": [c for c in cases if c not in cases_used],
        "metric_cases_left_out": {m: [c for c in cases_used if c not in shared_cases(m)] for m in metrics},
    }


# --- Lock -------------------------------------------------------------------------------------------------------


class BenchLock:
    """An exclusive lock on a file. It stops two benchmarks from timing on the same Mac at once.

    The lock is flock(2). The kernel gives it up when the holder process ends, so a dead holder needs no clean-up
    and two waiters cannot both take over. The file stays on disk. Its text shows who holds the lock.
    """

    def __init__(self, path: Path, wait_s: float = 3600, poll_s: float = 5.0):
        self.path, self.wait_s, self.poll_s, self.fd = path, wait_s, poll_s, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + self.wait_s
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    holder = self.path.read_text()
                    os.close(fd)
                    raise TimeoutError(f"{self.path} is held by another benchmark: {holder}") from None
                time.sleep(self.poll_s)
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"pid": os.getpid(), "at": time.time()}).encode())
        self.fd = fd
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)  # closing the file gives up the lock
            self.fd = None
        return False


# --- One run ----------------------------------------------------------------------------------------------------


@dataclass
class Guard:
    min_free_percent: int
    swap_limit_mb: float
    swap_before: float
    poll_s: float = 1.0
    killed: str | None = field(default=None)
    peak_swap_grew_mb: float = 0.0

    def check(self) -> str | None:
        free = free_percent()
        if free is not None and free < self.min_free_percent:
            return f"free memory {free}% is below {self.min_free_percent}%"
        grown = swap_mb() - self.swap_before
        self.peak_swap_grew_mb = max(self.peak_swap_grew_mb, grown)
        if grown > self.swap_limit_mb:
            return f"swap grew {grown:.0f} MB, over {self.swap_limit_mb:.0f} MB"
        return None


def run_once(command: list[str], image: Path, guard: Guard) -> tuple[Row, str]:
    """Run one command in its own process group. Return a partly filled Row and the tail of stderr."""
    bars: list[tuple[int, dict[int, float]]] = []  # one (total, {steps done: time}) for each bar that ran
    tail = bytearray()
    start = time.perf_counter()
    proc = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True
    )  # fmt: skip

    def read_stderr() -> None:
        buffer = b""
        while chunk := os.read(proc.stderr.fileno(), 4096):
            now = time.perf_counter()
            tail.extend(chunk)
            del tail[:-4000]
            steps, buffer = parse_progress(buffer + chunk)
            for n, total in steps:
                record_mark(bars, n, total, now)
            # Stamp a frame when its progress fields arrive. Do not wait for the next delimiter.
            for found in PROGRESS.finditer(buffer):
                record_mark(bars, int(found.group(1)), int(found.group(2)), now)

    reader = threading.Thread(target=read_stderr, daemon=True)
    reader.start()
    killed = None
    try:
        while True:
            try:
                proc.wait(timeout=guard.poll_s)
                break
            except subprocess.TimeoutExpired:
                reason = guard.check()
                if reason:
                    killed = reason
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    break
    except BaseException:
        # Interrupted, or the guard failed: kill the whole run, reap it, and close stderr before the error goes up.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        reader.join(timeout=5)
        if proc.stderr:
            proc.stderr.close()
        raise
    reader.join(timeout=5)
    wall = time.perf_counter() - start
    first, steady = step_times(pick_bar([marks for _, marks in bars]))
    row = Row(
        "", "", 0, proc.returncode == 0 and killed is None, wall, None, first, steady, killed=killed, image=str(image)
    )
    row.swap_grew_mb = guard.peak_swap_grew_mb
    return row, tail.decode(errors="replace")


def read_generation_time(image: Path) -> float | None:
    sidecar = image.with_suffix(".metadata.json")
    try:
        return float(json.loads(sidecar.read_text()).get("generation_time_seconds"))
    except (OSError, ValueError, TypeError):
        return None


def psnr(a: Path, b: Path) -> float | None:
    try:
        import numpy as np
        from PIL import Image

        x, y = np.asarray(Image.open(a)).astype(np.float64), np.asarray(Image.open(b)).astype(np.float64)
    except (ImportError, OSError):
        return None
    if x.shape != y.shape:
        return None
    mse = float(((x - y) ** 2).mean())
    return float("inf") if mse == 0 else 10 * float(np.log10(255.0**2 / mse))


# --- Report -----------------------------------------------------------------------------------------------------


def fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def report(rows: list[Row], arms: list[str], summary: dict, psnrs: dict, discard_swap_mb: float) -> str:
    lines = [
        "| arm | case | rep | wall s | gen s | first step s | steady step s | swap grew MB | note |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        note = r.killed or (
            "failed" if not r.ok else ("left out: swap grew" if r.swap_grew_mb > discard_swap_mb else "")
        )
        lines.append(
            f"| {r.arm} | {r.case} | {r.rep} | {fmt(r.wall_s, 1)} | {fmt(r.gen_s)} | {fmt(r.first_step_s)} | {fmt(r.steady_step_s, 3)} | {r.swap_grew_mb:.0f} | {note} |"
        )  # fmt: skip
    lines += ["", f"Medians. Runs that failed or grew swap by more than {discard_swap_mb:.0f} MB are left out.", ""]
    if summary["cases_left_out"]:
        lines += [
            f"Cases left out for every arm, because an arm has no usable run in them: {', '.join(summary['cases_left_out'])}.",
            "",
        ]
    for metric, left_out in summary["metric_cases_left_out"].items():
        if left_out:
            lines += [
                f"Cases left out of the {metric} median and ratio, because an arm has no value for it: {', '.join(left_out)}.",
                "",
            ]
    lines += ["| arm | runs | wall s | gen s | first step s | steady step s |", "|---|---|---|---|---|---|"]
    for arm in arms:
        m = summary["medians"][arm]
        lines.append(
            f"| {arm} | {summary['runs_used'][arm]} | {fmt(m['wall_s'], 1)} | {fmt(m['gen_s'])} | {fmt(m['first_step_s'])} | {fmt(m['steady_step_s'], 3)} |"
        )  # fmt: skip
    if len(arms) > 1:
        lines += [
            "",
            f"Ratio of the median of '{arms[0]}' to the median of each arm (above 1 means faster than '{arms[0]}'):",
            "",
        ]
        lines += ["| arm | wall | gen | first step | steady step |", "|---|---|---|---|---|"]
        for arm in arms[1:]:
            q = summary["ratios_vs_first_arm"][arm]
            lines.append(f"| {arm} | {fmt(q['wall_s'], 3)} | {fmt(q['gen_s'], 3)} | {fmt(q['first_step_s'], 3)} | {fmt(q['steady_step_s'], 3)} |")  # fmt: skip
    for key, value in psnrs.items():
        lines.append(f"\nImage difference {key}: {fmt(value, 1)} dB PSNR")
    return "\n".join(lines) + "\n"


# --- Main -------------------------------------------------------------------------------------------------------


def parse_named(items: list[str], what: str, allow_empty: bool = False) -> dict[str, str]:
    named = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name or not (value or allow_empty):
            raise SystemExit(f"{what} must look like NAME=VALUE, got {item!r}")
        if not NAME.fullmatch(name):
            raise SystemExit(f"{what} name {name!r} may use only letters, digits, '.', '_' and '-'")
        if name in named:
            raise SystemExit(f"{what} name {name!r} is used twice")
        named[name] = value
    return named


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--arm", action="append", required=True, help="NAME=COMMAND with {image}. The first is the baseline."
    )
    parser.add_argument(
        "--case", action="append", default=[], help="NAME=EXTRA ARGS, added to every arm. Default: one empty case."
    )
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-free-percent", type=int, default=3, help="kill a run when free memory is below this")
    parser.add_argument(
        "--swap-limit-mb", type=float, default=6000.0, help="kill a run when swap grows by more than this"
    )
    parser.add_argument(
        "--discard-swap-mb", type=float, default=64.0, help="leave a run out of the medians above this swap growth"
    )
    parser.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--no-lock", action="store_true")
    parser.add_argument("--psnr", action="store_true", help="compare the rep 0 image of each arm with the baseline")
    args = parser.parse_args(argv)

    arm_commands = parse_named(args.arm, "--arm")
    arms = list(arm_commands)
    for name, command in arm_commands.items():
        if "{image}" not in command:
            raise SystemExit(f"--arm {name!r} needs {{image}} in its command")
    cases = parse_named(args.case, "--case", allow_empty=True) if args.case else {"run": ""}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    info = args.out_dir.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise SystemExit(f"--out-dir {args.out_dir} must belong to you and not allow writes by other users")
    if not args.no_lock and args.lock_file.resolve().is_relative_to(args.out_dir.resolve()):
        # The script removes old run folders in --out-dir. A lock file inside it could be deleted while it is held.
        raise SystemExit(f"--lock-file {args.lock_file} must be outside --out-dir {args.out_dir}")

    rows: list[Row] = []
    lock = None if args.no_lock else BenchLock(args.lock_file)
    if lock:
        lock.__enter__()
    try:
        for rep in range(args.reps):
            for case_index, (case, extra) in enumerate(cases.items()):
                for arm in run_order(arms, rep, case_index):
                    # One new folder for each run. The counter makes the name unique, and an old folder of the
                    # same name from an earlier benchmark is removed, so no run reads an old image or sidecar.
                    run_dir = args.out_dir / f"{len(rows):03d}_{arm}_{case}_r{rep}"
                    shutil.rmtree(run_dir, ignore_errors=True)
                    run_dir.mkdir(parents=True)
                    image = run_dir / "image.png"
                    command = [
                        tok.replace("{image}", str(image)) for tok in shlex.split(arm_commands[arm])
                    ] + shlex.split(extra)
                    before = swap_mb()
                    guard = Guard(args.min_free_percent, args.swap_limit_mb, before)
                    row, tail = run_once(command, image, guard)
                    row.arm, row.case, row.rep = arm, case, rep
                    row.swap_grew_mb = max(guard.peak_swap_grew_mb, swap_mb() - before)
                    row.gen_s = read_generation_time(image)
                    if not row.ok:
                        row.note = tail[-600:]
                        print(
                            f"[bench] {arm}/{case}/r{rep} FAILED: {row.killed or tail[-300:]}",
                            file=sys.stderr,
                            flush=True,
                        )
                    rows.append(row)
                    print(f"[bench] {json.dumps(row.__dict__)}", flush=True)

        summary = summarise(rows, arms, args.discard_swap_mb)
        psnrs = {}
        if args.psnr:
            first_image = {(r.arm, r.case): Path(r.image) for r in rows if r.rep == 0 and r.ok}
            for case in cases:
                for arm in arms[1:]:
                    a, b = first_image.get((arms[0], case)), first_image.get((arm, case))
                    psnrs[f"{case}, {arm} against {arms[0]}, rep 0"] = psnr(a, b) if a and b else None
        (args.out_dir / "rows.json").write_text(json.dumps([r.__dict__ for r in rows], indent=1))
        text = report(rows, arms, summary, psnrs, args.discard_swap_mb)
        (args.out_dir / "report.md").write_text(text)
        print(text)
    finally:
        if lock:
            lock.__exit__(None, None, None)
    return 0 if all(r.ok for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
