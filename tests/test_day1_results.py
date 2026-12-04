import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts.plot_results import collect, generate
from scripts.validate_results import load

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"


class DayOneResults(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for file in RAW.glob("*_mock_*.json"):
            shutil.copy(file, self.folder)

    def test_core_and_sweep(self):
        core, sweep, _ = collect(self.folder, "mock")
        self.assertEqual([r["mode"] for r in core], ["plain", "plain_poly", "plain_tls", "he"])
        self.assertEqual({r["ckks_params"]["poly_modulus_degree"] for r in sweep}, {8192, 16384})

    def test_malformed_results_name_file_and_field(self):
        file = self.folder / "plain_mock_n100.json"
        row = json.loads(file.read_text())
        for bad in [1.1, None]:
            if bad is None:
                del row["metrics"]["top1_accuracy"]
            else:
                row["metrics"]["top1_accuracy"] = bad
            file.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, r"plain_mock_n100.json: metrics.top1_accuracy"):
                load(file)

    def test_formal_selection_excludes_mock_and_history(self):
        (self.folder / "train_history_poly.json").write_text("[]")
        for file in list(self.folder.glob("*_mock_*.json")):
            row = json.loads(file.read_text())
            row["experiment_id"] = row["experiment_id"].replace("_mock_", "_formal_")
            file.with_name(file.name.replace("_mock_", "_formal_")).write_text(json.dumps(row))
        core, sweep, _ = collect(self.folder, "real")
        self.assertTrue(all("_formal_" in r["experiment_id"] for r in core + sweep))

    def test_produces_png_and_pdf(self):
        output = self.folder / "figures"
        generate(self.folder, output, "mock")
        for name in ("accuracy", "latency", "communication"):
            for ext, header in [("png", b"\x89PNG"), ("pdf", b"%PDF")]:
                self.assertTrue((output / f"mock_{name}.{ext}").read_bytes().startswith(header))
