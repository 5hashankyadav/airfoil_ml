"""Train the airfoil regressors and export held-out predictions and plots."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "airfoil_dataset.csv"
FEATURES = ["Alpha", "reynolds", "max_camber_pct", "camber_pos_pct", "max_thickness_pct"]
TARGETS = ["Cl", "Cd"]
SEED = 42


def evaluate(data):
    """Fit the original two forests and keep each prediction with its source row."""
    train, test = train_test_split(data, test_size=0.2, random_state=SEED)
    model = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=200, random_state=SEED)
    )
    model.fit(train[FEATURES], train[TARGETS])
    results = test[["airfoil", *FEATURES, *TARGETS]].copy()
    results[["predicted_Cl", "predicted_Cd"]] = model.predict(test[FEATURES])
    return model, results


def plot_results(results, errors, path, show=False):
    # Select the backend before importing pyplot. A desktop is optional.
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # A single geometry and Reynolds number make the angle sweep interpretable.
    groups = results.groupby(["airfoil", "reynolds"])
    airfoil, reynolds = groups.size().idxmax()
    sweep = groups.get_group((airfoil, reynolds)).sort_values("Alpha")

    ink, teal, orange = "#18344A", "#007D78", "#CA5327"
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    fig.subplots_adjust(left=0.095, right=0.97, bottom=0.08, top=0.86,
                        hspace=0.62, wspace=0.27)
    fig.text(0.095, 0.948, "Airfoil model evaluation", size=21, weight="bold", color=ink)
    fig.text(0.095, 0.912, f"{len(results):,} held-out rows   /   Dashed line = perfect prediction",
             size=11, color=ink)
    fig.text(0.095, 0.435, f"{airfoil}   /   Re = {reynolds:,}   /   {len(sweep)} held-out angles",
             size=13, color=ink, weight="bold")

    for column, (target, name) in enumerate(zip(TARGETS, ["Lift", "Drag"])):
        predicted = f"predicted_{target}"
        upper, lower = axes[:, column]
        values = results[[target, predicted]].to_numpy()
        bounds = [values.min(), values.max()]
        upper.plot(bounds, bounds, "--", color=ink, lw=1.3)
        upper.scatter(results[target], results[predicted], s=18, alpha=0.65,
                      color=teal, edgecolors="none")
        upper.set(xlabel=f"Actual {target}", ylabel=f"Predicted {target}")
        upper.set_title(f"{name}   /   RMSE {errors[target]:.5f}", loc="left",
                        color=ink, weight="bold", pad=9)

        lower.plot(sweep["Alpha"], sweep[target], color=teal, lw=2, label="Actual")
        lower.scatter(sweep["Alpha"], sweep[predicted], color=orange, s=28,
                      edgecolors="white", linewidths=0.6, zorder=3, label="Predicted")
        lower.set(xlabel="Angle of attack (°)", ylabel=f"{name} coefficient ({target})")
        lower.legend(frameon=False)

    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color="#E2EBEF", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#BBCBD1")
        ax.tick_params(colors=ink, length=0, pad=6)
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Input CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--show", action="store_true", help="Also open the plot on screen")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    model, results = evaluate(data)
    errors = {}
    for target in TARGETS:
        errors[target] = np.sqrt(
            mean_squared_error(results[target], results[f"predicted_{target}"])
        )
        print(f"{target} RMSE:", errors[target])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "predictions.csv", index_label="source_index")
    plot_results(results, errors, args.output_dir / "evaluation.png", args.show)
    print(f"Saved predictions.csv and evaluation.png in {args.output_dir.resolve()}")

    print("\nFeature importance (Cl model)")
    for name, value in zip(FEATURES, model.estimators_[0].feature_importances_):
        print(f"{name}: {value:.4f}")

    example = pd.DataFrame([[5, 2_000_000, 4, 40, 12]], columns=FEATURES)
    print("\nExample prediction for NACA 4412 at 5 degrees and Re = 2,000,000")
    for target, value in zip(TARGETS, model.predict(example)[0]):
        print(f"{target}: {value}")
    match = data[FEATURES].eq(example.iloc[0]).all(axis=1)
    print("Matching dataset rows (may include training data)")
    print(data.loc[match, ["airfoil", *FEATURES, *TARGETS]])


if __name__ == "__main__":
    main()
