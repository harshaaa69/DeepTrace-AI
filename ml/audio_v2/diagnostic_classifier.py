import argparse
import csv
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.audio.config import SEED

from ml.audio.metrics import calculate_audio_metrics

from ml.audio_v2.analyze_dataset import (
    OUTPUT_DIR,
    FEATURE_NAMES,
)


FEATURE_GROUPS = {
    "duration": [
        "duration_seconds",
    ],
    "silence": [
        "leading_silence_seconds",
        "trailing_silence_seconds",
        "silence_ratio",
    ],
    "amplitude": [
        "rms_amplitude",
        "peak_amplitude",
    ],
    "spectral": [
        "zero_crossing_rate",
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_rolloff",
        "spectral_flatness",
    ],
    "combined": FEATURE_NAMES,
}

ATTACKS = tuple(
    f"A{index:02d}"
    for index in range(1, 7)
)

EXPECTED_COUNTS = {
    "train": 25380,
    "dev": 24844,
}


def load_records(split):
    if split not in ("train", "dev"):
        raise ValueError(
            "Only training and development are permitted."
        )

    path = (
        OUTPUT_DIR
        / f"acoustic_features_{split}.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Acoustic feature report not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    if len(records) != EXPECTED_COUNTS[split]:
        raise RuntimeError(
            f"Unexpected recording count for {split}."
        )

    audio_ids = set()

    for record in records:
        if record["split"] != split:
            raise RuntimeError(
                "Incorrect dataset partition."
            )

        audio_id = record["audio_id"]

        if audio_id in audio_ids:
            raise RuntimeError(
                "Duplicate recording identifier."
            )

        audio_ids.add(audio_id)

        label = int(record["label"])

        if label not in (0, 1):
            raise ValueError(
                "Invalid classification label."
            )

        if label == 0 and record["attack_id"] != "-":
            raise RuntimeError(
                "Invalid bona fide attack identifier."
            )

        if label == 1 and record["attack_id"] not in ATTACKS:
            raise RuntimeError(
                "Unexpected spoof attack identifier."
            )

        values = np.asarray(
            [
                float(record[name])
                for name in FEATURE_NAMES
            ],
            dtype=np.float64,
        )

        if not np.isfinite(values).all():
            raise RuntimeError(
                "Non-finite acoustic feature values."
            )

    return records


def verify_partitions(train_records, dev_records):
    for field in ("audio_id", "speaker_id"):
        train_values = {
            record[field]
            for record in train_records
        }

        dev_values = {
            record[field]
            for record in dev_records
        }

        overlap = train_values & dev_values

        if overlap:
            raise RuntimeError(
                f"Cross-partition {field} overlap."
            )

    print("Recording Separation: PASSED")
    print("Speaker Separation: PASSED")


def prepare_arrays(records, feature_names):
    features = np.asarray(
        [
            [
                float(record[name])
                for name in feature_names
            ]
            for record in records
        ],
        dtype=np.float64,
    )

    labels = np.asarray(
        [
            int(record["label"])
            for record in records
        ],
        dtype=np.int64,
    )

    if set(np.unique(labels)) != {0, 1}:
        raise RuntimeError(
            "Both classes must be present."
        )

    return features, labels


def create_classifier():
    return Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    alpha=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def run_experiment(
    group_name,
    feature_names,
    train_records,
    dev_records,
    held_out_attack=None,
):
    if held_out_attack is None:
        training = train_records
        validation = dev_records

        experiment_type = "known_attacks"

    else:
        training = [
            record
            for record in train_records
            if record["attack_id"] != held_out_attack
        ]

        validation = [
            record
            for record in dev_records
            if int(record["label"]) == 0
            or record["attack_id"] == held_out_attack
        ]

        experiment_type = "leave_one_attack_out"

        training_attacks = {
            record["attack_id"]
            for record in training
            if int(record["label"]) == 1
        }

        validation_attacks = {
            record["attack_id"]
            for record in validation
            if int(record["label"]) == 1
        }

        if training_attacks & validation_attacks:
            raise RuntimeError(
                "Attack leakage detected."
            )

        if validation_attacks != {held_out_attack}:
            raise RuntimeError(
                "Incorrect held-out attack partition."
            )

    x_train, y_train = prepare_arrays(
        training,
        feature_names,
    )

    x_dev, y_dev = prepare_arrays(
        validation,
        feature_names,
    )

    classifier = create_classifier()

    start_time = time.perf_counter()

    classifier.fit(
        x_train,
        y_train,
    )

    scores = classifier.predict_proba(
        x_dev
    )[:, 1]

    metrics = calculate_audio_metrics(
        y_dev,
        scores,
        threshold=0.5,
    )

    logistic_model = classifier.named_steps[
        "classifier"
    ]

    if not isinstance(
        logistic_model,
        LogisticRegression,
    ):
        raise TypeError(
            "Expected Logistic Regression classifier."
        )

    coefficients = {
        name: float(value)
        for name, value in zip(
            feature_names,
            logistic_model.coef_[0],
        )
    }

    elapsed = (
        time.perf_counter() - start_time
    )

    result = {
        "feature_group": group_name,
        "experiment_type": experiment_type,
        "held_out_attack": held_out_attack,
        "feature_count": len(feature_names),
        "features": feature_names,
        "training_recordings": len(training),
        "validation_recordings": len(validation),
        "training_bonafide": int(
            np.sum(y_train == 0)
        ),
        "training_spoof": int(
            np.sum(y_train == 1)
        ),
        "validation_bonafide": int(
            np.sum(y_dev == 0)
        ),
        "validation_spoof": int(
            np.sum(y_dev == 1)
        ),
        "threshold": 0.5,
        "metrics": metrics,
        "standardized_coefficients": coefficients,
        "processing_seconds": elapsed,
    }

    attack_name = (
        held_out_attack
        if held_out_attack is not None
        else "Known"
    )

    print(
        f"{group_name:<12}"
        f"{attack_name:<10}"
        f"{metrics['accuracy'] * 100:>11.3f}%"
        f"{metrics['balanced_accuracy'] * 100:>11.3f}%"
        f"{metrics['roc_auc'] * 100:>11.3f}%"
        f"{metrics['eer'] * 100:>11.3f}%"
    )

    return result


def summarize_experiments(results):
    summary = {}

    for group_name in FEATURE_GROUPS:
        known = [
            result
            for result in results
            if result["feature_group"] == group_name
            and result["experiment_type"] == "known_attacks"
        ]

        held_out = [
            result
            for result in results
            if result["feature_group"] == group_name
            and result["experiment_type"] == "leave_one_attack_out"
        ]

        if len(known) != 1 or len(held_out) != 6:
            raise RuntimeError(
                "Incomplete diagnostic experiments."
            )

        known_metrics = known[0]["metrics"]

        eer_values = np.asarray(
            [
                result["metrics"]["eer"]
                for result in held_out
            ],
            dtype=np.float64,
        )

        auc_values = np.asarray(
            [
                result["metrics"]["roc_auc"]
                for result in held_out
            ],
            dtype=np.float64,
        )

        balanced_accuracy_values = np.asarray(
            [
                result["metrics"]["balanced_accuracy"]
                for result in held_out
            ],
            dtype=np.float64,
        )

        worst_attack = max(
            held_out,
            key=lambda result: result["metrics"]["eer"],
        )

        summary[group_name] = {
            "feature_count": len(
                FEATURE_GROUPS[group_name]
            ),
            "known_attack_accuracy": (
                known_metrics["accuracy"]
            ),
            "known_attack_balanced_accuracy": (
                known_metrics["balanced_accuracy"]
            ),
            "known_attack_roc_auc": (
                known_metrics["roc_auc"]
            ),
            "known_attack_eer": (
                known_metrics["eer"]
            ),
            "mean_held_out_balanced_accuracy": float(
                balanced_accuracy_values.mean()
            ),
            "mean_held_out_roc_auc": float(
                auc_values.mean()
            ),
            "mean_held_out_eer": float(
                eer_values.mean()
            ),
            "std_held_out_eer": float(
                eer_values.std()
            ),
            "minimum_held_out_eer": float(
                eer_values.min()
            ),
            "maximum_held_out_eer": float(
                eer_values.max()
            ),
            "worst_held_out_attack": (
                worst_attack["held_out_attack"]
            ),
            "known_attack_coefficients": (
                known[0]["standardized_coefficients"]
            ),
        }

    return summary


def print_summary(summary):
    print("=" * 96)
    print("Diagnostic Classifier Comparison")
    print("=" * 96)

    print(
        f"{'Feature Group':<16}"
        f"{'Known AUC':>16}"
        f"{'Known EER':>16}"
        f"{'LOAO AUC':>16}"
        f"{'LOAO EER':>16}"
        f"{'Worst Attack':>16}"
    )

    print("-" * 96)

    for group_name, values in summary.items():
        print(
            f"{group_name:<16}"
            f"{values['known_attack_roc_auc'] * 100:>15.3f}%"
            f"{values['known_attack_eer'] * 100:>15.3f}%"
            f"{values['mean_held_out_roc_auc'] * 100:>15.3f}%"
            f"{values['mean_held_out_eer'] * 100:>15.3f}%"
            f"{values['worst_held_out_attack']:>16}"
        )

    print("=" * 96)

    combined = summary["combined"]

    coefficients = sorted(
        combined["known_attack_coefficients"].items(),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    print("Combined Classifier Standardized Coefficients")
    print("-" * 72)

    for name, value in coefficients:
        print(
            f"{name:<40}"
            f"{value:>16.6f}"
        )

    print("=" * 72)


def save_csv(results):
    rows = []

    for result in results:
        rows.append(
            {
                "feature_group": result["feature_group"],
                "experiment_type": result["experiment_type"],
                "held_out_attack": (
                    result["held_out_attack"]
                    or "known"
                ),
                "feature_count": result["feature_count"],
                "training_recordings": result["training_recordings"],
                "validation_recordings": result["validation_recordings"],
                "threshold": result["threshold"],
                **result["metrics"],
                "processing_seconds": result["processing_seconds"],
            }
        )

    path = (
        OUTPUT_DIR / "classifier_experiments.csv"
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    return path


def save_comparison_plot(summary):
    groups = list(summary)

    positions = np.arange(len(groups))

    width = 0.35

    known_eer = [
        summary[group]["known_attack_eer"] * 100
        for group in groups
    ]

    held_out_eer = [
        summary[group]["mean_held_out_eer"] * 100
        for group in groups
    ]

    figure, axis = plt.subplots(
        figsize=(11, 6)
    )

    first = axis.bar(
        positions - width / 2,
        known_eer,
        width,
        label="Known attacks",
    )

    second = axis.bar(
        positions + width / 2,
        held_out_eer,
        width,
        label="Leave-one-attack-out",
    )

    axis.bar_label(
        first,
        fmt="%.1f%%",
        padding=3,
    )

    axis.bar_label(
        second,
        fmt="%.1f%%",
        padding=3,
    )

    axis.set_xticks(
        positions.tolist(),
        [group.title() for group in groups],
    )

    axis.set_ylabel("Equal Error Rate (%)")

    axis.set_title(
        "Acoustic Diagnostic Classifier Comparison"
    )

    axis.set_ylim(
        0,
        max(
            55,
            max(known_eer + held_out_eer) * 1.15,
        ),
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    axis.legend()

    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIR / "diagnostic_eer_comparison.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_attack_heatmap(results):
    groups = list(FEATURE_GROUPS)

    matrix = np.zeros(
        (len(groups), len(ATTACKS)),
        dtype=np.float64,
    )

    for result in results:
        attack = result["held_out_attack"]

        if attack is None:
            continue

        row = groups.index(
            result["feature_group"]
        )

        column = ATTACKS.index(attack)

        matrix[row, column] = (
            result["metrics"]["eer"] * 100
        )

    figure, axis = plt.subplots(
        figsize=(11, 6)
    )

    maximum = max(
        50.0,
        float(matrix.max()),
    )

    image = axis.imshow(
        matrix,
        cmap="YlOrRd",
        vmin=0,
        vmax=maximum,
        aspect="auto",
    )

    axis.set_xticks(
        list(range(len(ATTACKS))),
        list(ATTACKS),
    )

    axis.set_yticks(
        list(range(len(groups))),
        [group.title() for group in groups],
    )

    for row in range(len(groups)):
        for column in range(len(ATTACKS)):
            value = matrix[row, column]

            axis.text(
                column,
                row,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > maximum * 0.65
                    else "black"
                ),
            )

    figure.colorbar(
        image,
        ax=axis,
        label="Equal Error Rate (%)",
    )

    axis.set_title(
        "Leave-One-Attack-Out Diagnostic Performance"
    )

    axis.set_xlabel(
        "Held-Out Spoof Attack"
    )

    axis.set_ylabel(
        "Acoustic Feature Group"
    )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIR / "diagnostic_attack_heatmap.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_coefficient_plot(summary):
    coefficients = summary[
        "combined"
    ]["known_attack_coefficients"]

    ordered = sorted(
        coefficients.items(),
        key=lambda item: abs(item[1]),
    )

    names = [
        item[0].replace("_", " ")
        for item in ordered
    ]

    values = [
        item[1]
        for item in ordered
    ]

    colors = [
        "#c94b50"
        if value > 0
        else "#238b68"
        for value in values
    ]

    figure, axis = plt.subplots(
        figsize=(11, 7)
    )

    axis.barh(
        names,
        values,
        color=colors,
    )

    axis.axvline(
        0,
        color="#555555",
        linewidth=1,
    )

    axis.set_xlabel(
        "Standardized Logistic Regression Coefficient"
    )

    axis.set_title(
        "Combined Acoustic Classifier Coefficients"
    )

    axis.grid(
        axis="x",
        alpha=0.25,
    )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIR / "diagnostic_feature_coefficients.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    print(
        "DeepTrace AI - Audio Acoustic Diagnostic Classifier"
    )

    print("=" * 86)
    print("Classifier: Logistic Regression")
    print("Normalization: Training-Only StandardScaler")
    print("Class Weighting: Balanced")
    print("Classification Threshold: 0.5")
    print("Evaluation Partition: Excluded")

    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Experiments'}"
    )

    print("=" * 86)

    train_records = load_records(
        "train"
    )

    dev_records = load_records(
        "dev"
    )

    verify_partitions(
        train_records,
        dev_records,
    )

    print(f"Training Recordings: {len(train_records)}")
    print(f"Development Recordings: {len(dev_records)}")

    print("=" * 86)

    print(
        f"{'Features':<12}"
        f"{'Attack':<10}"
        f"{'Accuracy':>12}"
        f"{'Balanced':>12}"
        f"{'ROC-AUC':>12}"
        f"{'EER':>12}"
    )

    print("-" * 86)

    if args.smoke:
        groups = {
            "combined": FEATURE_GROUPS["combined"]
        }

        held_out_attacks = ("A01",)

    else:
        groups = FEATURE_GROUPS

        held_out_attacks = ATTACKS

    results = []

    for group_name, feature_names in groups.items():
        result = run_experiment(
            group_name,
            feature_names,
            train_records,
            dev_records,
        )

        results.append(result)

        for attack in held_out_attacks:
            result = run_experiment(
                group_name,
                feature_names,
                train_records,
                dev_records,
                held_out_attack=attack,
            )

            results.append(result)

    print("=" * 86)

    if not args.smoke:
        if len(results) != 35:
            raise RuntimeError(
                "Expected 35 diagnostic experiments."
            )

        summary = summarize_experiments(
            results
        )

        print_summary(summary)

        csv_path = save_csv(results)

        save_comparison_plot(summary)

        save_attack_heatmap(results)

        save_coefficient_plot(summary)

        report = {
            "dataset": "ASVspoof 2019 LA",
            "classifier": "Logistic Regression",
            "evaluation_partition_used": False,
            "training_recordings": len(train_records),
            "development_recordings": len(dev_records),
            "feature_groups": FEATURE_GROUPS,
            "total_experiments": len(results),
            "classification_threshold": 0.5,
            "summary": summary,
            "experiments": results,
        }

        report_path = (
            OUTPUT_DIR
            / "diagnostic_classifier_results.json"
        )

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False,
            )

        print(f"CSV Report: {csv_path}")
        print(f"JSON Report: {report_path}")

    else:
        print("Smoke Test: No reports written.")

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 86)
    print("Acoustic Diagnostic Experiment Summary")
    print("=" * 86)
    print(f"Completed Experiments: {len(results)}")
    print(f"Total Duration: {elapsed:.3f}s")
    print("Evaluation Partition Used: False")
    print("Acoustic Diagnostic Classification: COMPLETED")


if __name__ == "__main__":
    main()