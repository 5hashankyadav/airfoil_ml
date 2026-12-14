# Predicting airfoil lift and drag

Estimate lift (Cl) and drag (Cd) from angle of attack, Reynolds number and three geometry features. Each run trains two random forests and saves a plot and a CSV of predictions for the test set. You can run it on a laptop or a server without a display.

![Actual and predicted lift and drag on 320 test rows, with an angle sweep for NACA 4412 at a Reynolds number of 50,000](docs/evaluation.png)

## Run the model

From the repository root, install the dependencies and run the smaller dataset first.

```bash
python -m pip install -r requirements.txt
python model.py
```

Open [the example plot](docs/evaluation.png) or check the two files in your local `results/` directory.

- `evaluation.png` compares predictions with actual values. The bottom row holds the airfoil and Reynolds number fixed and shows the combination with the most test rows.
- `predictions.csv` includes each test row's inputs, actual values and predictions. The zero-based `source_index` points back to the input CSV, excluding its header.

Use `python model.py --show` to open a plot window on a desktop. To train on the larger dataset and keep both sets of results, choose a separate output directory.

```bash
python model.py --data data/airfoil_dataset_full.csv --output-dir results/full
```

## Reference results

Each forest uses 200 trees. The input columns are `Alpha` (degrees), `reynolds`, `max_camber_pct`, `camber_pos_pct` and `max_thickness_pct`. Both the 80/20 row split and the forests use seed 42.

| Dataset | Airfoils | Training rows | Test rows | Cl RMSE | Cd RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `airfoil_dataset.csv` | 3 | 1,280 | 320 | 0.06410 | 0.00922 |
| `airfoil_dataset_full.csv` | 16 | 8,116 | 2,030 | 0.03882 | 0.00506 |

These root mean squared errors come from runs with Python 3.12 and scikit-learn 1.8.0. Each dataset has its own test rows, so the scores do not establish which model performs better on a common benchmark.

The same airfoil can appear in both sets. To measure performance on unseen designs, hold out entire airfoils. The printed NACA 4412 prediction at 5° illustrates how to use the model and may match a training row.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The tests run the script from a temporary directory, read the saved plot, verify the test rows against the original split and recompute both errors from the exported predictions.
