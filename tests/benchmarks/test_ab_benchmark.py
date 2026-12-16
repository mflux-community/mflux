import importlib.util
import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmarks" / "ab_benchmark.py"
spec = importlib.util.spec_from_file_location("ab_benchmark", SCRIPT)
ab = importlib.util.module_from_spec(spec)
sys.modules["ab_benchmark"] = ab
spec.loader.exec_module(ab)

# A fake mflux command: prints a tqdm-style bar on stderr and writes the metadata sidecar next to the image.
FAKE = textwrap.dedent(
    """
    import json, sys, time
    image, delay, steps = sys.argv[1], float(sys.argv[2]), 4
    for n in range(steps + 1):
        sys.stderr.write(f"\\r{n * 100 // steps:3d}%|###| {n}/{steps} [00:00<00:00]")
        sys.stderr.flush()
        if n < steps:
            time.sleep(delay if n else delay * 10)
    open(image, "wb").write(b"png")
    open(image.rsplit(".", 1)[0] + ".metadata.json", "w").write(json.dumps({"generation_time_seconds": 1.5}))
    """
)


# A fake command that starts a child process and writes the pid of the child to a file, then waits.
FAKE_WITH_CHILD = textwrap.dedent(
    """
    import subprocess, sys, time
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    open(sys.argv[1], "w").write(str(child.pid))
    time.sleep(60)
    """
)


@pytest.fixture
def fake_cmd(tmp_path):
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    return script


class NoGuard(ab.Guard):
    def check(self):
        return None


@pytest.mark.fast
class TestParsing:
    def test_swap_units(self):
        assert ab.parse_swap_mb("total = 3072.00M  used = 60.50M  free = 1.0M") == 60.5
        assert ab.parse_swap_mb("total = 3.00G  used = 2.00G  free = 1.00G") == 2048.0
        assert ab.parse_swap_mb("used = 1024.00K") == 1.0

    def test_swap_without_a_figure_raises(self):
        with pytest.raises(ValueError):
            ab.parse_swap_mb("nothing here")

    def test_free_percent(self):
        assert ab.parse_free_percent("System-wide memory free percentage: 35%") == 35
        assert ab.parse_free_percent("no figure") is None

    def test_progress_segments_and_rest(self):
        steps, rest = ab.parse_progress(b"  0%|  | 0/8 [00:00<?]\r 12%|#| 1/8 [00:05<00:30]\r 25%|##| 2/")
        assert steps == [(0, 8), (1, 8)]
        assert rest == b" 25%|##| 2/"

    def test_progress_ignores_other_text(self):
        assert ab.parse_progress(b"Loading model\nsome warning\n")[0] == []


@pytest.mark.fast
class TestStepTimes:
    def test_first_and_steady(self):
        marks = {0: 0.0, 1: 9.0, 2: 14.0, 3: 19.5, 4: 24.5}
        first, steady = ab.step_times(marks)
        assert first == 9.0
        assert steady == 5.0

    def test_missing_marks_give_none(self):
        assert ab.step_times({1: 1.0}) == (None, None)
        assert ab.step_times({0: 0.0}) == (None, None)

    def test_the_bar_with_the_most_steps_is_the_denoising_bar(self):
        download = {0: 0.0, 1: 0.5, 2: 1.0}
        denoise = {0: 2.0, 1: 5.0, 2: 6.0, 3: 7.0, 4: 8.0}
        assert ab.pick_bar([download, denoise]) == denoise
        assert ab.pick_bar([denoise, download]) == denoise

    def test_a_later_bar_wins_a_tie(self):
        load = {0: 0.0, 1: 1.0, 2: 2.0}
        denoise = {0: 3.0, 1: 4.0, 2: 5.0}
        assert ab.pick_bar([load, denoise]) == denoise

    def test_one_step_has_no_steady_value(self):
        assert ab.step_times({0: 0.0, 1: 2.0}) == (2.0, None)


@pytest.mark.fast
class TestOrder:
    def test_two_arms_alternate_by_rep_and_case(self):
        arms = ["a", "b"]
        assert ab.run_order(arms, 0, 0) == ["a", "b"]
        assert ab.run_order(arms, 1, 0) == ["b", "a"]
        assert ab.run_order(arms, 0, 1) == ["b", "a"]
        assert ab.run_order(arms, 1, 1) == ["a", "b"]

    def test_every_arm_comes_first_equally_often(self):
        arms = ["a", "b", "c"]
        firsts = [ab.run_order(arms, rep, 0)[0] for rep in range(6)]
        assert {a: firsts.count(a) for a in arms} == {"a": 2, "b": 2, "c": 2}


@pytest.mark.fast
class TestSummary:
    def rows(self):
        def row(arm, wall, swap=0.0, ok=True):
            return ab.Row(arm, "c", 0, ok, wall, wall - 1, 5.0, 2.0 if arm == "fast" else 3.0, swap_grew_mb=swap)

        return [
            row("base", 30),
            row("base", 32),
            row("fast", 20),
            row("fast", 22),
            row("fast", 99, swap=500),
            row("base", 1, ok=False),
        ]

    def test_medians_ratio_and_exclusions(self):
        summary = ab.summarise(self.rows(), ["base", "fast"], discard_swap_mb=64)
        assert summary["runs_used"] == {"base": 2, "fast": 2}
        assert summary["medians"]["base"]["wall_s"] == 31
        assert summary["medians"]["fast"]["wall_s"] == 21
        assert summary["ratios_vs_first_arm"]["fast"]["wall_s"] == pytest.approx(31 / 21)
        assert summary["ratios_vs_first_arm"]["fast"]["steady_step_s"] == pytest.approx(1.5)

    def test_a_case_that_one_arm_lost_is_left_out_for_every_arm(self):
        def row(arm, case, wall, swap=0.0):
            return ab.Row(arm, case, 0, True, wall, wall, 5.0, 2.0, swap_grew_mb=swap)

        rows = [
            row("base", "light", 10),
            row("base", "heavy", 100),
            row("fast", "light", 8),
            row("fast", "heavy", 90, swap=500),  # the swap rule leaves this run out
        ]
        summary = ab.summarise(rows, ["base", "fast"], 64)
        assert summary["cases_used"] == ["light"]
        assert summary["cases_left_out"] == ["heavy"]
        assert summary["medians"]["base"]["wall_s"] == 10
        assert summary["ratios_vs_first_arm"]["fast"]["wall_s"] == pytest.approx(10 / 8)
        assert "Cases left out for every arm" in ab.report(rows, ["base", "fast"], summary, {}, 64)

    def test_an_empty_arm_gives_none(self):
        summary = ab.summarise([ab.Row("base", "c", 0, True, 10.0)], ["base", "other"], 64)
        assert summary["ratios_vs_first_arm"]["other"]["wall_s"] is None

    def test_report_names_each_arm_and_left_out_runs(self):
        rows = self.rows()
        summary = ab.summarise(rows, ["base", "fast"], 64)
        text = ab.report(rows, ["base", "fast"], summary, {}, 64)
        assert "left out: swap grew" in text
        assert "| fast |" in text
        assert "above 1 means faster than 'base'" in text


@pytest.mark.fast
class TestLock:
    def test_lock_is_exclusive_and_released(self, tmp_path):
        path = tmp_path / "bench.lock"
        with ab.BenchLock(path):
            assert json.loads(path.read_text())["pid"] == os.getpid()
            with pytest.raises(TimeoutError):
                with ab.BenchLock(path, wait_s=0.2, poll_s=0.05):
                    pass
        with ab.BenchLock(path, wait_s=0.2, poll_s=0.05):
            pass

    def test_a_file_left_by_a_dead_holder_does_not_block(self, tmp_path):
        path = tmp_path / "bench.lock"
        path.write_text(json.dumps({"pid": 2**22 + 12345, "at": 0}))
        with ab.BenchLock(path, wait_s=1, poll_s=0.05):
            assert json.loads(path.read_text())["pid"] == os.getpid()

    def test_a_second_process_waits_while_the_lock_is_held(self, tmp_path):
        path = tmp_path / "bench.lock"
        script = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('ab', {str(SCRIPT)!r})\n"
            "ab = importlib.util.module_from_spec(spec); sys.modules['ab'] = ab; spec.loader.exec_module(ab)\n"
            f"lock = ab.BenchLock(__import__('pathlib').Path({str(path)!r}), wait_s=0.2, poll_s=0.05)\n"
            "try:\n    lock.__enter__()\nexcept TimeoutError:\n    sys.exit(7)\n"
        )
        import subprocess

        with ab.BenchLock(path):
            assert subprocess.run([sys.executable, "-c", script]).returncode == 7
        assert subprocess.run([sys.executable, "-c", script]).returncode == 0


@pytest.mark.fast
class TestGuard:
    def guard(self, monkeypatch, free, swap):
        monkeypatch.setattr(ab, "free_percent", lambda: free)
        monkeypatch.setattr(ab, "swap_mb", lambda: swap)
        return ab.Guard(min_free_percent=5, swap_limit_mb=1000.0, swap_before=100.0)

    def test_free_memory_just_below_the_limit_stops_the_run(self, monkeypatch):
        assert "free memory 4%" in self.guard(monkeypatch, 4, 100.0).check()

    def test_free_memory_at_the_limit_does_not(self, monkeypatch):
        assert self.guard(monkeypatch, 5, 100.0).check() is None

    def test_an_unknown_free_percent_does_not_stop_the_run(self, monkeypatch):
        assert self.guard(monkeypatch, None, 100.0).check() is None

    def test_swap_growth_just_over_the_limit_stops_the_run(self, monkeypatch):
        assert "swap grew 1001 MB" in self.guard(monkeypatch, 90, 1101.0).check()

    def test_swap_growth_at_the_limit_does_not(self, monkeypatch):
        assert self.guard(monkeypatch, 90, 1100.0).check() is None

    def test_the_guard_keeps_the_peak_swap_growth(self, monkeypatch):
        guard = self.guard(monkeypatch, 90, 400.0)
        guard.check()
        monkeypatch.setattr(ab, "swap_mb", lambda: 150.0)
        guard.check()
        assert guard.peak_swap_grew_mb == 300.0


@pytest.mark.fast
class TestRunOnce:
    def test_records_steps_and_returns_ok(self, tmp_path, fake_cmd):
        image = tmp_path / "x.png"
        row, _ = ab.run_once(
            [sys.executable, str(fake_cmd), str(image), "0.1"], image, NoGuard(3, 6000, 0.0, poll_s=0.05)
        )
        assert row.ok
        # The first step takes 10 times as long as the others. A mark that is stamped one frame late would show
        # the second step here, and the first step would be about as long as a steady step.
        assert row.first_step_s > 3 * row.steady_step_s
        assert row.first_step_s == pytest.approx(1.0, abs=0.4)
        assert row.steady_step_s == pytest.approx(0.1, abs=0.1)
        assert ab.read_generation_time(image) == 1.5

    def test_the_guard_kills_the_process_group(self, tmp_path, fake_cmd):
        class Kill(ab.Guard):
            def check(self):
                return "test limit"

        image = tmp_path / "x.png"
        row, _ = ab.run_once([sys.executable, str(fake_cmd), str(image), "5"], image, Kill(3, 6000, 0.0, poll_s=0.05))
        assert not row.ok
        assert row.killed == "test limit"
        assert row.wall_s < 4

    def test_the_guard_kills_the_children_of_the_command(self, tmp_path):
        script = tmp_path / "parent.py"
        script.write_text(FAKE_WITH_CHILD)
        pid_file = tmp_path / "child.pid"

        class KillWhenTheChildExists(ab.Guard):
            def check(self):
                return "test limit" if pid_file.exists() and pid_file.read_text() else None

        row, _ = ab.run_once(
            [sys.executable, str(script), str(pid_file)],
            tmp_path / "x.png",
            KillWhenTheChildExists(3, 6000, 0.0, poll_s=0.05),
        )
        assert row.killed == "test limit"
        child = int(pid_file.read_text())
        for _ in range(50):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            os.kill(child, 9)
            pytest.fail("the child of the command is still alive")

    def test_marks_from_another_progress_bar_are_ignored(self, tmp_path):
        script = tmp_path / "bars.py"
        script.write_text(
            "import sys, time\n"
            "def bar(n, total):\n"
            "    sys.stderr.write(f'\\rFetching: {n}/{total} [00:00<00:00]'); sys.stderr.flush()\n"
            "for n in range(3):\n    bar(n, 2); time.sleep(0.01)\n"
            "for n in range(5):\n    bar(n, 4); time.sleep(0.5 if n == 0 else 0.05)\n"
        )
        row, _ = ab.run_once([sys.executable, str(script)], tmp_path / "x.png", NoGuard(3, 6000, 0.0, poll_s=0.05))
        assert row.first_step_s == pytest.approx(0.5, abs=0.25)

    def test_a_failing_command_is_not_ok(self, tmp_path):
        row, tail = ab.run_once(
            [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"],
            tmp_path / "x.png",
            NoGuard(3, 6000, 0.0, poll_s=0.05),
        )
        assert not row.ok
        assert "boom" in tail


@pytest.mark.fast
class TestMain:
    def test_two_arms_end_to_end(self, tmp_path, fake_cmd, monkeypatch, capsys):
        monkeypatch.setattr(ab, "swap_mb", lambda: 0.0)
        monkeypatch.setattr(ab, "free_percent", lambda: 90)
        out = tmp_path / "out"
        py = sys.executable
        code = ab.main(
            [
                "--arm", f"slow={py} {fake_cmd} {{image}} 0.2",
                "--arm", f"fast={py} {fake_cmd} {{image}} 0.05",
                "--case", "one=",
                "--reps", "2",
                "--out-dir", str(out),
                "--no-lock",
            ]
        )  # fmt: skip
        assert code == 0
        rows = json.loads((out / "rows.json").read_text())
        assert len(rows) == 4
        assert [r["arm"] for r in rows if r["rep"] == 0][0] != [r["arm"] for r in rows if r["rep"] == 1][0]
        assert "| fast |" in (out / "report.md").read_text()
        assert all(r["gen_s"] == 1.5 for r in rows)
        assert len({r["image"] for r in rows}) == 4

    def test_arms_that_make_the_same_file_name_do_not_share_a_folder(self, tmp_path, fake_cmd, monkeypatch):
        monkeypatch.setattr(ab, "swap_mb", lambda: 0.0)
        monkeypatch.setattr(ab, "free_percent", lambda: 90)
        py = sys.executable
        ab.main(
            [
                "--arm", f"a_b={py} {fake_cmd} {{image}} 0.01",
                "--arm", f"a={py} {fake_cmd} {{image}} 0.01",
                "--case", "c=", "--case", "b_c=",
                "--reps", "1",
                "--out-dir", str(tmp_path / "out"),
                "--no-lock",
            ]
        )  # fmt: skip
        rows = json.loads((tmp_path / "out" / "rows.json").read_text())
        assert len({r["image"] for r in rows}) == len(rows) == 4

    def test_a_second_run_in_the_same_folder_does_not_read_the_first_results(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ab, "swap_mb", lambda: 0.0)
        monkeypatch.setattr(ab, "free_percent", lambda: 90)
        out = tmp_path / "out"
        script = tmp_path / "gen.py"
        script.write_text(
            "import json, sys\n"
            "image, value = sys.argv[1], float(sys.argv[2])\n"
            "open(image, 'wb').write(b'png')\n"
            "open(image.rsplit('.', 1)[0] + '.metadata.json', 'w').write(json.dumps({'generation_time_seconds': value}))\n"
        )
        args = ["--case", "c=", "--reps", "1", "--out-dir", str(out), "--no-lock"]
        ab.main(["--arm", f"a={sys.executable} {script} {{image}} 1.0", *args])
        ab.main(["--arm", f"a={sys.executable} {script} {{image}} 2.0", *args])
        assert json.loads((out / "rows.json").read_text())[0]["gen_s"] == 2.0

    def test_a_name_that_is_a_path_is_refused(self, tmp_path):
        with pytest.raises(SystemExit):
            ab.main(["--arm", "../x=echo {image}", "--out-dir", str(tmp_path), "--no-lock"])

    def test_an_arm_without_the_image_placeholder_is_refused(self, tmp_path):
        with pytest.raises(SystemExit):
            ab.main(["--arm", "a=echo hi", "--out-dir", str(tmp_path), "--no-lock"])

    def test_a_malformed_arm_is_refused(self, tmp_path):
        with pytest.raises(SystemExit):
            ab.main(["--arm", "nonsense", "--out-dir", str(tmp_path), "--no-lock"])

    def test_a_lock_file_inside_the_out_dir_is_refused(self, tmp_path):
        lock = tmp_path / "000_a_run_r0" / "benchmark.lock"
        with pytest.raises(SystemExit, match="outside --out-dir"):
            ab.main(["--arm", "a=echo {image}", "--out-dir", str(tmp_path), "--lock-file", str(lock)])

    def test_each_case_has_the_same_weight_in_the_median(self):
        def row(arm, case, wall):
            return ab.Row(arm, case, 0, True, wall, wall, 5.0, 2.0)

        rows = [row("base", "light", 1)] * 3 + [row("base", "heavy", 100)]
        rows += [row("other", "light", 1)] + [row("other", "heavy", 100)] * 3
        summary = ab.summarise(rows, ["base", "other"], 64)
        assert summary["medians"]["base"]["wall_s"] == summary["medians"]["other"]["wall_s"]
        assert summary["ratios_vs_first_arm"]["other"]["wall_s"] == pytest.approx(1.0)

    def test_a_bar_that_restarts_with_the_same_total_is_a_new_bar(self):
        bars = []
        for n, now in [(0, 1.0), (1, 2.0), (0, 10.0), (1, 10.5), (1, 99.0)]:
            ab.record_mark(bars, n, 4, now)
        assert bars == [(4, {0: 1.0, 1: 2.0}), (4, {0: 10.0, 1: 10.5})]

    def test_the_ratio_uses_only_the_cases_in_which_every_arm_has_the_metric(self):
        def row(arm, case, wall, gen):
            return ab.Row(arm, case, 0, True, wall, gen)

        rows = [
            row("a", "light", 1, 1),
            row("a", "heavy", 100, 100),
            row("b", "light", 1, 1),
            row("b", "heavy", 100, None),
        ]
        summary = ab.summarise(rows, ["a", "b"], 64)
        assert summary["ratios_vs_first_arm"]["b"]["gen_s"] == pytest.approx(1.0)
        assert summary["medians"]["a"]["gen_s"] == 1


@pytest.mark.fast
class TestOutDir:
    def test_an_out_dir_that_others_can_write_is_refused(self, tmp_path):
        tmp_path.chmod(0o777)
        with pytest.raises(SystemExit, match="must belong to you"):
            ab.main(["--arm", "a=echo {image}", "--out-dir", str(tmp_path), "--no-lock"])

    def test_the_report_names_the_cases_left_out_of_one_metric(self):
        def row(arm, case, wall, gen):
            return ab.Row(arm, case, 0, True, wall, gen)

        rows = [
            row("a", "light", 1, 1),
            row("a", "heavy", 100, 100),
            row("b", "light", 1, 1),
            row("b", "heavy", 100, None),
        ]
        summary = ab.summarise(rows, ["a", "b"], 64)
        assert summary["metric_cases_left_out"]["gen_s"] == ["heavy"]
        assert "left out of the gen_s median and ratio" in ab.report(rows, ["a", "b"], summary, {}, 64)
