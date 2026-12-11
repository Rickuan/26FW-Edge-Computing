"""Exercise the runner without training, network requests or CKKS setup."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

from scripts.run_benchmarks import ROOT, check_results, execute, steps


def fixture_runner(command, *, cwd, check):
    """Replay A/C's real result format and simulate B5's four named outputs."""
    assert cwd == ROOT and check
    args = command[3:]
    output = Path(args[args.index("--output-dir") + 1])
    if command[2] == "scripts.run_he_sweep":
        count = int(args[args.index("--num-samples") + 1])
        tags = args[args.index("--tags") + 1:args.index("--output-dir")]
        for tag in tags:
            degree, scale = map(int, tag.removeprefix("cfg").split("_s"))
            outer = 40 if degree == 16384 else {24: 30, 26: 31}[scale]
            row = json.loads((ROOT / "results/raw/he_cfg8192_subset100.json").read_text())
            row.update(mode="he_sweep", experiment_id=f"he_sweep_{tag}_n{count}")
            row["dataset"]["num_samples"] = count
            row["ckks_params"] = dict(poly_modulus_degree=degree, global_scale_bits=scale,
                                      coeff_mod_bit_sizes=[outer] + [scale] * 6 + [outer])
            (output / f'{row["experiment_id"]}.json').write_text(json.dumps(row))
        return
    mode = args[args.index("--mode") + 1]
    tag = "full" if "--split" in args and args[args.index("--split") + 1] == "full" else "subset100"
    if mode == "he":
        tag = "cfg8192_subset100"
    name = f"{mode}_{tag}.json"
    (output / name).write_bytes((ROOT / "results/raw" / name).read_bytes())


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.plan = list(steps(False, "https://localhost:8443", Path("certs/edge.crt")))

    def test_complete_order_and_rerun(self):
        self.assertEqual([s.mode for s in self.plan],
                         ["plain", "plain", "plain_poly", "plain_poly", "plain_tls", "he", "he_sweep"])
        with redirect_stdout(io.StringIO()):
            full = execute(self.plan, self.output, {}, fixture_runner)
            core = execute(self.plan[:-1], self.output, {}, fixture_runner)
        self.assertNotEqual(full, core)
        self.assertEqual({p.stem for p in full.glob("he_sweep_*.json")}, {
            "he_sweep_cfg8192_s24_n100", "he_sweep_cfg8192_s26_n100",
            "he_sweep_cfg16384_s26_n100", "he_sweep_cfg16384_s30_n100",
        })
        self.assertEqual(len(list(full.glob("*.json"))), 10)
        self.assertEqual(len(list(core.glob("*.json"))), 6)
        self.assertEqual(json.loads((full / "metadata/run.json").read_text())["status"], "complete")

    def test_reject_invalid_sweep(self):
        step = self.plan[-1]
        for case, message in (("50 samples", "100 samples"), ("missing", "JSON count"),
                              ("duplicate", "four B5"), ("wrong chain", "four B5")):
            with self.subTest(case=case), tempfile.TemporaryDirectory(dir=self.output) as tmp:
                folder = Path(tmp)
                fixture_runner([sys.executable, "-m", *step.args, "--output-dir", tmp],
                               cwd=ROOT, check=True)
                first, second, *_ = sorted(folder.glob("*.json"))
                row = json.loads(first.read_text())
                if case == "missing":
                    first.unlink()
                else:
                    if case == "50 samples":
                        row["dataset"]["num_samples"] = 50
                    elif case == "duplicate":
                        row["ckks_params"] = json.loads(second.read_text())["ckks_params"]
                    else:
                        row["ckks_params"]["coeff_mod_bit_sizes"][0] += 1
                    first.write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError, message):
                    check_results(folder, step)

    def test_partial_failure_preserves_only_validated_stages(self):
        def broken(command, **kwargs):
            fixture_runner(command, **kwargs)
            if "plain_tls" in command:
                file = Path(command[-1]) / "plain_tls_subset100.json"
                row = json.loads(file.read_text())
                row["dataset"]["num_samples"] = 1
                file.write_text(json.dumps(row))
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "100 samples"):
            execute(self.plan, self.output, {}, broken)
        run, = self.output.iterdir()
        report = json.loads((run / "metadata/run.json").read_text())
        self.assertEqual((report["status"], report["step"]), ("failed", "plain_tls/test_subset"))
        self.assertEqual(len(list(run.glob("*.json"))), 4)

    def test_preview_without_creating_output(self):
        result = subprocess.run([sys.executable, "-m", "scripts.run_benchmarks", "--dry-run",
                                 "--output-dir", str(self.output)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("scripts.run_he_sweep", result.stdout)
        self.assertEqual(list(self.output.iterdir()), [])
