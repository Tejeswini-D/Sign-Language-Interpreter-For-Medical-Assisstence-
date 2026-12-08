"""Model training and recording-block-aware evaluation pipeline for MediSign."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from features import (
    DEFAULT_POSE_OPTION,
    FEATURE_SCHEMA_VERSION,
    MODEL_FEATURE_NAMES,
    POSE_INDICES,
    preprocess_batch,
)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "sign_data_hands_pose.csv"
MODEL_PATH = BASE_DIR / "asl_model_hands_pose.pkl"
METADATA_PATH = BASE_DIR / "asl_model_hands_pose_metadata.json"

RF_CONFIG: dict[str, Any] = {
    "n_estimators": 200,
    "class_weight": "balanced",
    "random_state": 42,
}


def assign_recording_blocks(labels: pd.Series | np.ndarray) -> np.ndarray:
    """Assign contiguous identical-label run IDs as recording block identifiers."""
    arr = np.asarray(labels, dtype=str)
    if arr.size == 0:
        raise ValueError("Cannot assign recording blocks to an empty label sequence.")
    transitions = np.empty(arr.shape[0], dtype=bool)
    transitions[0] = False
    transitions[1:] = arr[1:] != arr[:-1]
    return np.cumsum(transitions).astype(np.int64)


def load_and_prepare_data(
    csv_path: Path = CSV_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Load CSV read-only, preprocess via features.py, and filter zero-hand rows."""
    df = pd.read_csv(csv_path)
    total_rows = int(len(df))

    raw_labels = df["label"].astype(str).to_numpy()
    raw_blocks = assign_recording_blocks(raw_labels)

    X_all, has_any_hand = preprocess_batch(df)
    if X_all.shape[1] != len(MODEL_FEATURE_NAMES):
        raise AssertionError(
            f"Expected {len(MODEL_FEATURE_NAMES)} features, got {X_all.shape[1]}."
        )

    X = X_all[has_any_hand]
    y = raw_labels[has_any_hand]
    groups = raw_blocks[has_any_hand]

    retained_rows = int(len(y))
    excluded_rows = total_rows - retained_rows
    counts = {
        "total_rows": total_rows,
        "excluded_zero_hand_rows": excluded_rows,
        "retained_rows": retained_rows,
    }
    return X, y, groups, counts


def build_classifier() -> RandomForestClassifier:
    """Instantiate the Random Forest classifier with configured hyperparameters."""
    return RandomForestClassifier(**RF_CONFIG)


def evaluate_recording_blocks(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> dict[str, Any]:
    """Evaluate multi-block classes using 2-fold StratifiedGroupKFold without block leakage."""
    all_classes = sorted(set(y.tolist()))
    block_counts: dict[str, int] = {
        cls: int(len(set(groups[y == cls].tolist()))) for cls in all_classes
    }

    insufficient_classes = [cls for cls in all_classes if block_counts[cls] < 2]
    evaluable_classes = [cls for cls in all_classes if block_counts[cls] >= 2]

    if len(evaluable_classes) < 2:
        raise ValueError(
            "Insufficient multi-block classes for group-based evaluation: "
            f"evaluable={evaluable_classes}, block_counts={block_counts}."
        )

    eval_mask = np.isin(y, evaluable_classes)
    X_eval = X[eval_mask]
    y_eval = y[eval_mask]
    groups_eval = groups[eval_mask]

    cv = StratifiedGroupKFold(n_splits=2)
    oof_preds = np.empty(len(y_eval), dtype=object)
    seen_test_indices: list[int] = []
    fold_details: list[dict[str, Any]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_eval, y_eval, groups_eval)):
        train_groups = set(groups_eval[train_idx].tolist())
        test_groups = set(groups_eval[test_idx].tolist())
        if not train_groups.isdisjoint(test_groups):
            raise AssertionError(
                f"Recording block leakage detected in fold {fold_idx}: "
                f"{train_groups & test_groups}"
            )

        train_classes = set(y_eval[train_idx].tolist())
        test_classes = set(y_eval[test_idx].tolist())
        if train_classes != set(evaluable_classes) or test_classes != set(evaluable_classes):
            raise ValueError(
                f"Fold {fold_idx} missing evaluable classes: "
                f"train={sorted(train_classes)}, test={sorted(test_classes)}"
            )

        clf = build_classifier()
        clf.fit(X_eval[train_idx], y_eval[train_idx])
        preds = clf.predict(X_eval[test_idx])
        oof_preds[test_idx] = preds
        seen_test_indices.extend(test_idx.tolist())

        fold_details.append(
            {
                "fold": fold_idx,
                "train_samples": int(len(train_idx)),
                "test_samples": int(len(test_idx)),
                "train_blocks": sorted(train_groups),
                "test_blocks": sorted(test_groups),
                "accuracy": float(accuracy_score(y_eval[test_idx], preds)),
                "macro_f1": float(
                    f1_score(y_eval[test_idx], preds, average="macro", zero_division=0)
                ),
            }
        )

    if len(seen_test_indices) != len(y_eval) or set(seen_test_indices) != set(range(len(y_eval))):
        raise AssertionError(
            "Out-of-fold evaluation did not cover every eligible sample exactly once."
        )

    accuracy = float(accuracy_score(y_eval, oof_preds))
    macro_f1 = float(f1_score(y_eval, oof_preds, average="macro", zero_division=0))
    report_dict = classification_report(
        y_eval,
        oof_preds,
        labels=evaluable_classes,
        output_dict=True,
        zero_division=0,
    )
    per_class_metrics = {
        cls: {
            "precision": float(report_dict[cls]["precision"]),
            "recall": float(report_dict[cls]["recall"]),
            "f1_score": float(report_dict[cls]["f1-score"]),
            "support": int(report_dict[cls]["support"]),
        }
        for cls in evaluable_classes
    }
    cm = confusion_matrix(y_eval, oof_preds, labels=evaluable_classes).tolist()

    return {
        "split_method": "StratifiedGroupKFold(n_splits=2) on contiguous recording blocks",
        "evaluable_classes": evaluable_classes,
        "insufficient_block_classes": insufficient_classes,
        "block_counts_per_class": block_counts,
        "evaluable_sample_count": int(len(y_eval)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix_labels": evaluable_classes,
        "confusion_matrix": cm,
        "folds": fold_details,
        "generalization_note": (
            "Classes with fewer than 2 recording blocks were excluded from group "
            "evaluation and have unverified cross-session generalization."
        ),
    }


def train_final_model(X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
    """Train the final Random Forest model on all retained valid-hand samples."""
    if X.shape[1] != len(MODEL_FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(MODEL_FEATURE_NAMES)} features, got {X.shape[1]}."
        )
    model = build_classifier()
    model.fit(X, y)
    if int(model.n_features_in_) != len(MODEL_FEATURE_NAMES):
        raise AssertionError(
            f"Model n_features_in_={model.n_features_in_} != {len(MODEL_FEATURE_NAMES)}"
        )
    return model


def build_metadata(
    model: RandomForestClassifier,
    dataset_counts: dict[str, int],
    evaluation: dict[str, Any],
    y_full: np.ndarray,
) -> dict[str, Any]:
    """Build structured model metadata for schema validation and reporting."""
    class_distribution = {
        str(cls): int(np.sum(y_full == cls)) for cls in model.classes_
    }
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "expected_feature_count": len(MODEL_FEATURE_NAMES),
        "pose_option": DEFAULT_POSE_OPTION,
        "pose_indices": list(POSE_INDICES),
        "feature_names": list(MODEL_FEATURE_NAMES),
        "classes": [str(c) for c in model.classes_],
        "class_distribution_retained": class_distribution,
        "training_config": {
            "estimator": type(model).__name__,
            **RF_CONFIG,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            **dataset_counts,
        },
        "evaluation": evaluation,
    }


def save_artifacts(
    model: RandomForestClassifier,
    metadata: dict[str, Any],
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> None:
    """Persist the trained Random Forest model and companion metadata JSON."""
    joblib.dump(model, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def print_evaluation_report(
    dataset_counts: dict[str, int],
    evaluation: dict[str, Any],
    model: RandomForestClassifier,
) -> None:
    """Print a readable summary of filtering, block evaluation, and trained classes."""
    print(
        f"Dataset rows: total={dataset_counts['total_rows']}, "
        f"excluded_zero_hand={dataset_counts['excluded_zero_hand_rows']}, "
        f"retained={dataset_counts['retained_rows']}"
    )
    print(f"Recording blocks per class: {evaluation['block_counts_per_class']}")
    print(
        "Insufficient recording blocks (<2) for group evaluation: "
        f"{evaluation['insufficient_block_classes']}"
    )
    print(f"Evaluated multi-block classes: {evaluation['evaluable_classes']}")
    print(
        f"2-fold block-aware evaluation ({evaluation['evaluable_sample_count']} samples): "
        f"accuracy={evaluation['accuracy']:.4f}, macro_f1={evaluation['macro_f1']:.4f}"
    )
    print("Per-class metrics (out-of-block):")
    for cls, metrics in evaluation["per_class_metrics"].items():
        print(
            f"  {cls:8s} | P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
            f"F1={metrics['f1_score']:.4f} n={metrics['support']}"
        )
    print(f"Confusion matrix labels: {evaluation['confusion_matrix_labels']}")
    for row in evaluation["confusion_matrix"]:
        print(f"  {row}")
    print(f"Final model trained on all {dataset_counts['retained_rows']} valid-hand samples.")
    print(f"Classes learned ({len(model.classes_)}): {list(model.classes_)}")


def main(
    csv_path: Path = CSV_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Run the full preprocessing, block-aware evaluation, training, and save flow."""
    X, y, groups, dataset_counts = load_and_prepare_data(csv_path)
    evaluation = evaluate_recording_blocks(X, y, groups)
    model = train_final_model(X, y)
    metadata = build_metadata(model, dataset_counts, evaluation, y)
    save_artifacts(model, metadata, model_path, metadata_path)
    print_evaluation_report(dataset_counts, evaluation, model)
    print(f"Saved model: {model_path}")
    print(f"Saved metadata: {metadata_path}")
    return model, metadata


if __name__ == "__main__":
    main()
