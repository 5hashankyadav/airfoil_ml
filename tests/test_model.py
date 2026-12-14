"""Regression tests for the command-line evaluation on the bundled small CSV."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workdir.cleanup)
        # Exercise the default path from outside the repository without a display.
        env = {**os.environ, "MPLBACKEND": "TkAgg"}
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        cls.stdout = subprocess.check_output(
            [sys.executable, str(ROOT / "model.py")],
            cwd=workdir.name, env=env, text=True,
        )
        cls.output = Path(workdir.name) / "results"
        cls.rows = pd.read_csv(cls.output / "predictions.csv", index_col="source_index")

    def test_headless_run_saves_a_readable_plot(self):
        image = mpimg.imread(self.output / "evaluation.png")
        self.assertGreater(image[:, :, :3].std(), 0)

    def test_export_contains_only_the_original_test_split(self):
        source = pd.read_csv(ROOT / "data" / "airfoil_dataset.csv")
        _, expected = train_test_split(source, test_size=0.2, random_state=42)
        self.assertTrue(self.rows.index.is_unique)
        self.assertCountEqual(self.rows.index, expected.index)
        for column in ("airfoil", "Alpha", "reynolds", "Cl", "Cd"):
            pd.testing.assert_series_equal(
                self.rows[column].sort_index(),
                expected[column].sort_index(),
                check_names=False,
            )

    def test_reported_errors_match_the_saved_predictions(self):
        for target in ("Cl", "Cd"):
            predictions = self.rows[f"predicted_{target}"]
            self.assertTrue(np.isfinite(predictions).all())
            rmse = np.sqrt(np.mean((self.rows[target] - predictions) ** 2))
            prefix = f"{target} RMSE: "
            line = next(s for s in self.stdout.splitlines() if s.startswith(prefix))
            self.assertAlmostEqual(float(line[len(prefix):]), rmse)
