"""Compute every number shown in the presentation slides.

Run from the project root:

    uv run python presentation/analysis.py

What it does:
    1. Preprocesses all flights with the project's Preprocessor (cached in
       presentation/cache/ so later runs are fast).
    2. Repeats the grouped 5-fold cross-validation from train.py for LDA and
       the final Random Forest (same folds, same settings).
    3. Fits the Random Forest on all training flights and evaluates it once on
       the six reserved test flights (as test.py does).
    4. Adds the breakdowns used on the slides: per-class maneuver counts,
       window-level recall per class, and where "no maneuver" errors go.

The test flights are only used for the final Random Forest evaluation, never
for model selection. The LDA vs. Random Forest comparison uses cross-validation.

Results are written to presentation/slide_numbers.md.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from maneuver_detection.config import Config
from maneuver_detection.evaluation_metrics import EvaluationMetrics
from maneuver_detection.helpers import extract_features_and_labels
from maneuver_detection.preprocess import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "cache"

# Same as train.py
N_FOLDS = 5
RANDOM_STATE = 42
MODELS = {
    "LDA (svd)": LinearDiscriminantAnalysis(solver="svd"),
    "LDA (lsqr, auto shrinkage)": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}
METRICS = ["maneuver_recall", "maneuver_recall_only_foreground", "precision", "accuracy"]

VERTICAL_SPEED = "Aerofly_Out_Aircraft_VerticalSpeed_Mean"
GROUND_SPEED = "Aerofly_Out_Aircraft_GroundSpeed_Mean"
ON_GROUND = "OnGround_Fraction"


def find_data_dir() -> Path:
    """Return the folder holding the flight files (data/ or a nested data/data/)."""
    for candidate in (ROOT / "data", ROOT / "data" / "data"):
        if (candidate / "StateDescriptions.json").exists():
            return candidate
    sys.exit("Flight data not found in data/ or data/data/.")


def load_config() -> Config:
    """Load configs/default.yml, pointing all generated files to the cache folder."""
    with open(ROOT / "configs" / "default.yml", encoding="utf-8") as file:
        values = yaml.safe_load(file)
    data_dir = find_data_dir()
    CACHE_DIR.mkdir(exist_ok=True)
    values["data_path"] = data_dir
    values["state_description_path"] = data_dir / "StateDescriptions.json"
    values["train_data_path"] = CACHE_DIR / "train.parquet"
    values["test_data_path"] = CACHE_DIR / "test.parquet"
    values["classifiers_path"] = CACHE_DIR / "classifiers.pkl"
    return Config(**values)


def load_windows(
    preprocessor: Preprocessor, data_ids: list[str], name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return window features and metadata, preprocessing only if not cached."""
    features_path = CACHE_DIR / f"{name}_features.parquet"
    metadata_path = CACHE_DIR / f"{name}_metadata.parquet"
    if features_path.exists() and metadata_path.exists():
        return pd.read_parquet(features_path), pd.read_parquet(metadata_path)

    print(f"Preprocessing {len(data_ids)} {name} flights ...")
    features, metadata = preprocessor._preprocess_with_metadata(data_ids)
    features.to_parquet(features_path, index=False)
    metadata.to_parquet(metadata_path, index=False)
    return features, metadata


def maneuver_counts(metrics: EvaluationMetrics, config: Config) -> pd.DataFrame:
    """Detected and total maneuvers per class (maneuver-level, 80 % rule)."""
    true_counts = metrics._true_maneuver_counts.iloc[0]
    detected = metrics._detected_maneuver_counts.iloc[0]
    return pd.DataFrame(
        {
            "detected": detected.to_numpy(),
            "total": true_counts.to_numpy(),
            "recall": (detected / true_counts).to_numpy(),
        },
        index=config.label_names,
    )


def window_recall(y_true: np.ndarray, y_pred: np.ndarray, config: Config) -> pd.Series:
    """Share of windows of each true class that were classified correctly."""
    matrix = confusion_matrix(y_true, y_pred, labels=config.all_labels)
    return pd.Series(np.diag(matrix) / matrix.sum(axis=1), index=config.label_names)


def segment_lengths(y_true: np.ndarray, label: int) -> list[tuple[int, int]]:
    """(start, end) indices of consecutive runs of `label`, as EvaluationMetrics sees them."""
    change = np.flatnonzero(y_true[:-1] != y_true[1:])
    starts = np.insert(change + 1, 0, 0)
    ends = np.append(starts[1:], len(y_true))
    return [(s, e) for s, e in zip(starts, ends) if y_true[s] == label]


def table(df: pd.DataFrame, digits: int = 3) -> str:
    """Render a dataframe as a markdown table without extra dependencies."""
    df = df.round(digits)
    header = "| " + " | ".join([""] + [str(c) for c in df.columns]) + " |"
    divider = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in row]) + " |" for i, row in df.iterrows()]
    return "\n".join([header, divider, *rows])


def main() -> None:
    """Run the analysis and write slide_numbers.md."""
    config = load_config()
    preprocessor = Preprocessor(config)
    train, train_meta = load_windows(preprocessor, config.train_data_ids, "train")
    test, _ = load_windows(preprocessor, config.test_data_ids, "test")

    x_train, y_train = extract_features_and_labels(train)
    x_test, y_test = extract_features_and_labels(test)
    groups = train_meta["Flight_ID"].to_numpy()
    feature_names = train.columns.drop("Maneuver_Label")

    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(x_train, y_train, groups=groups))

    report = ["# Numbers behind the slides", ""]
    report.append(
        f"Training: {len(np.unique(groups))} flights, {len(y_train)} windows, "
        f"{len(feature_names)} features. Test: {len(config.test_data_ids)} flights, "
        f"{len(y_test)} windows."
    )

    # ---- Cross-validation (identical to train.py) -------------------------
    fold_means = {}
    oof = {}
    for name, model in MODELS.items():
        print(f"Cross-validating {name} ...")
        scores = []
        y_oof = np.empty_like(y_train)
        for train_idx, val_idx in folds:
            fitted = clone(model).fit(x_train[train_idx], y_train[train_idx])
            y_pred = fitted.predict(x_train[val_idx])
            y_oof[val_idx] = y_pred
            metrics = EvaluationMetrics(y_train[val_idx], y_pred, config)
            scores.append({m: getattr(metrics, m) for m in METRICS})
        fold_means[name] = pd.DataFrame(scores).mean()
        oof[name] = y_oof

    report += ["", "## Cross-validation (mean over 5 grouped folds, as in train.py)", ""]
    report.append(table(pd.DataFrame(fold_means).T))

    oof_metrics = {name: EvaluationMetrics(y_train, pred, config) for name, pred in oof.items()}
    report += ["", "## Cross-validation, pooled out-of-fold predictions (as in the train_cv plots)", ""]
    report.append(
        table(pd.DataFrame({n: {m: getattr(e, m) for m in METRICS} for n, e in oof_metrics.items()}).T)
    )

    report += ["", "## Per-class maneuver recall, pooled out-of-fold (detected / total)", ""]
    per_class = pd.DataFrame(
        {
            name: maneuver_counts(metrics, config).apply(
                lambda r: f"{r.recall:.3f} ({int(r.detected)}/{int(r.total)})", axis=1
            )
            for name, metrics in oof_metrics.items()
        }
    )
    report.append(table(per_class))

    report += ["", "## Per-class window recall, pooled out-of-fold", ""]
    report.append(
        table(pd.DataFrame({n: window_recall(y_train, p, config) for n, p in oof.items()}))
    )

    for name in ("LDA (svd)", "LDA (lsqr, auto shrinkage)", "Random Forest"):
        matrix = confusion_matrix(y_train, oof[name], labels=config.all_labels)
        report += ["", f"## Confusion matrix, cross-validation: {name} (rows = true)", ""]
        report.append(table(pd.DataFrame(matrix, index=config.label_names, columns=config.label_names)))

    # ---- Final model on the test flights ---------------------------------
    print("Fitting Random Forest on all training flights and testing ...")
    final_model = clone(MODELS["Random Forest"]).fit(x_train, y_train)
    y_test_pred = final_model.predict(x_test)
    test_metrics = EvaluationMetrics(y_test, y_test_pred, config)

    report += ["", "## Test flights: Random Forest (evaluated once)", ""]
    report.append(table(pd.DataFrame({m: [getattr(test_metrics, m)] for m in METRICS})))
    report += ["", "### Per-class maneuver recall on test (detected / total)", ""]
    report.append(table(maneuver_counts(test_metrics, config)))
    report += ["", "### Per-class window recall on test", ""]
    report.append(table(window_recall(y_test, y_test_pred, config).to_frame("window recall")))

    matrix = confusion_matrix(y_test, y_test_pred, labels=config.all_labels)
    report += ["", "### Confusion matrix on test (rows = true)", ""]
    report.append(table(pd.DataFrame(matrix, index=config.label_names, columns=config.label_names)))

    errors = matrix.sum() - np.trace(matrix)
    no_maneuver_errors = matrix[0, :].sum() - matrix[0, 0] + matrix[:, 0].sum() - matrix[0, 0]
    report += [
        "",
        f"Misclassified test windows: {errors}; involving 'no maneuver' (true or predicted): "
        f"{no_maneuver_errors} ({no_maneuver_errors / errors:.1%}).",
    ]

    # ---- What do misread "no maneuver" windows look like? ----------------
    labels = np.array(config.label_names)
    rows = []
    for name, mask in [
        ("true no maneuver, predicted no maneuver", (y_test == 0) & (y_test_pred == 0)),
        ("true no maneuver, predicted climb", (y_test == 0) & (y_test_pred == 2)),
        ("true climb", y_test == 2),
        ("true no maneuver, predicted descent", (y_test == 0) & (y_test_pred == 3)),
        ("true descent", y_test == 3),
        ("true no maneuver, predicted straight and level", (y_test == 0) & (y_test_pred == 4)),
        ("true straight and level", y_test == 4),
        ("true no maneuver, predicted hover", (y_test == 0) & (y_test_pred == 1)),
        ("true hover", y_test == 1),
    ]:
        subset = test.loc[mask]
        rows.append(
            {
                "group": name,
                "windows": int(mask.sum()),
                "median vertical speed [m/s]": subset[VERTICAL_SPEED].median(),
                "median ground speed [m/s]": subset[GROUND_SPEED].median(),
                "median on-ground share": subset[ON_GROUND].median(),
            }
        )
    report += ["", "### Test windows: signal medians by true / predicted class", ""]
    report.append(table(pd.DataFrame(rows).set_index("group"), digits=2))

    # ---- No-maneuver segments: short transitions vs. long periods ---------
    segments = segment_lengths(y_test, 0)
    seg_rows = []
    for start, end in segments:
        n_windows = end - start
        share_correct = (y_test_pred[start:end] == 0).mean()
        seg_rows.append({"windows": n_windows, "detected": share_correct >= 0.8})
    segs = pd.DataFrame(seg_rows)
    seconds = segs["windows"] * config.preprocess.stride_size
    segs["length"] = pd.cut(seconds, [0, 30, 60, np.inf], labels=["< 30 s", "30-60 s", "> 60 s"])
    by_length = segs.groupby("length", observed=False)["detected"].agg(["sum", "count"])
    by_length["recall"] = by_length["sum"] / by_length["count"]
    report += ["", "### 'No maneuver' segments on test by length (approx. windows x stride)", ""]
    report.append(table(by_length.rename(columns={"sum": "detected", "count": "segments"})))

    path = OUT_DIR / "slide_numbers.md"
    path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
