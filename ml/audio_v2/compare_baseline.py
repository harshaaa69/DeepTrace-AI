import hashlib
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import binomtest

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_curve,
)

from ml.audio.metrics import calculate_audio_metrics
from ml.audio_v2.config import ROOT, REPORT_DIR


V1_DIR = ROOT / "reports/audio/baseline_v1"
V2_DIR = REPORT_DIR / "evaluation"
OUTPUT_DIR = REPORT_DIR / "baseline_comparison"

EXPECTED_RECORDINGS = 71237
EXPECTED_SEGMENTS = 91386

ATTACKS = tuple(
    f"A{index:02d}"
    for index in range(7, 20)
)

METRICS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced Accuracy",
    "precision": "Precision",
    "recall": "Spoof Recall",
    "specificity": "Specificity",
    "f1": "F1-Score",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average Precision",
    "eer": "Equal Error Rate",
    "false_positive_rate": "False Positive Rate",
    "false_negative_rate": "False Negative Rate",
}

V1_COLOR = "#64748b"
V2_COLOR = "#2563eb"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_figure(figure, filename):
    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


def load_results():
    v1 = read_json(
        V1_DIR / "test_results.json"
    )

    v2 = read_json(
        V2_DIR / "test_results.json"
    )

    require(
        v1["dataset"] == v2["dataset"]
        == "ASVspoof 2019 LA",
        "Dataset mismatch.",
    )

    require(
        v1["dataset_split"] == v2["partition"]
        == "eval",
        "Evaluation partition mismatch.",
    )

    require(
        v1["evaluation_recordings"]
        == v2["recordings"]
        == EXPECTED_RECORDINGS,
        "Recording count mismatch.",
    )

    require(
        v1["evaluation_spectrograms"]
        == v2["segments"]
        == EXPECTED_SEGMENTS,
        "Segment count mismatch.",
    )

    require(
        v1["threshold_source"] == "dev"
        and not v1["threshold_updated_during_evaluation"]
        and not v1["model_updated_during_evaluation"],
        "Invalid V1 evaluation provenance.",
    )

    require(
        v2["threshold_frozen"]
        and not v2["threshold_optimized_on_evaluation"]
        and not v2["normalization_refitted"],
        "Invalid V2 evaluation provenance.",
    )

    v1_threshold = float(v1["frozen_threshold"])
    v2_threshold = float(v2["threshold"])

    require(
        file_hash(V1_DIR / "threshold_config.json")
        == v1["threshold_configuration_sha256"],
        "V1 threshold fingerprint mismatch.",
    )

    require(
        file_hash(
            REPORT_DIR / "calibration/threshold_config.json"
        ) == v2["threshold_config_sha256"],
        "V2 threshold fingerprint mismatch.",
    )

    v1_predictions = pd.read_csv(
        V1_DIR / "test_predictions.csv",
        keep_default_na=False,
    )

    v2_predictions = pd.read_csv(
        V2_DIR / "test_predictions.csv",
        keep_default_na=False,
    )

    for frame in (v1_predictions, v2_predictions):
        normalized = (
            frame["prediction"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "bonafide": 0,
                "spoof": 1,
                "0": 0,
                "1": 1,
                "0.0": 0,
                "1.0": 1,
            })
        )

        if normalized.isna().any():
            invalid = frame.loc[
                normalized.isna(), "prediction"
            ].unique().tolist()

            raise RuntimeError(
                f"Unsupported prediction values: {invalid}"
            )

        frame["prediction"] = normalized.astype("int64")

    for frame, score_column, threshold in (
        (v1_predictions, "fake_score", v1_threshold),
        (v2_predictions, "spoof_score", v2_threshold),
    ):
        require(
            len(frame) == EXPECTED_RECORDINGS,
            "Prediction count mismatch.",
        )

        require(
            frame["audio_id"].is_unique,
            "Duplicate audio identifiers.",
        )

        require(
            frame["label"].value_counts().to_dict()
            == {0: 7355, 1: 63882},
            "Class distribution mismatch.",
        )

        require(
            int(frame["segment_count"].sum())
            == EXPECTED_SEGMENTS,
            "Segment coverage mismatch.",
        )

        scores = frame[score_column].to_numpy(
            dtype=np.float64
        )

        require(
            np.isfinite(scores).all()
            and np.all((scores >= 0) & (scores <= 1)),
            "Invalid prediction scores.",
        )

        expected = (
            scores >= threshold
        ).astype(np.int64)

        require(
            np.array_equal(
                expected,
                frame["prediction"].to_numpy(
                    dtype=np.int64
                ),
            ),
            "Frozen threshold prediction mismatch.",
        )

    paired = v1_predictions[
        [
            "audio_id",
            "speaker_id",
            "attack_id",
            "label",
            "segment_count",
            "fake_score",
            "prediction",
        ]
    ].merge(
        v2_predictions[
            [
                "audio_id",
                "speaker_id",
                "attack_id",
                "label",
                "segment_count",
                "spoof_score",
                "prediction",
            ]
        ],
        on="audio_id",
        how="outer",
        suffixes=("_v1", "_v2"),
        validate="one_to_one",
        indicator=True,
    )

    require(
        len(paired) == EXPECTED_RECORDINGS
        and paired["_merge"].eq("both").all(),
        "Recording alignment mismatch.",
    )

    for field in (
        "speaker_id",
        "attack_id",
        "label",
        "segment_count",
    ):
        require(
            paired[f"{field}_v1"].eq(
                paired[f"{field}_v2"]
            ).all(),
            f"Metadata mismatch: {field}",
        )

    paired = paired.rename(
        columns={
            "speaker_id_v1": "speaker_id",
            "attack_id_v1": "attack_id",
            "label_v1": "label",
            "segment_count_v1": "segment_count",
            "fake_score": "v1_score",
            "spoof_score": "v2_score",
        }
    )

    paired = paired[
        [
            "audio_id",
            "speaker_id",
            "attack_id",
            "label",
            "segment_count",
            "v1_score",
            "v2_score",
            "prediction_v1",
            "prediction_v2",
        ]
    ].copy()

    paired["v1_correct"] = (
        paired["prediction_v1"] == paired["label"]
    )

    paired["v2_correct"] = (
        paired["prediction_v2"] == paired["label"]
    )

    paired["outcome"] = np.select(
        [
            paired["v1_correct"] & paired["v2_correct"],
            ~paired["v1_correct"] & paired["v2_correct"],
            paired["v1_correct"] & ~paired["v2_correct"],
        ],
        [
            "both_correct",
            "corrected_by_v2",
            "regressed_in_v2",
        ],
        default="both_incorrect",
    )

    return v1, v2, paired


def recompute_metrics(frame, version, threshold):
    labels = frame["label"].to_numpy(
        dtype=np.int64
    )

    scores = frame[f"{version}_score"].to_numpy(
        dtype=np.float64
    )

    predictions = frame[
        f"prediction_{version}"
    ].to_numpy(dtype=np.int64)

    metrics = calculate_audio_metrics(
        labels,
        scores,
        threshold=threshold,
    )

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics.update(
        {
            "average_precision": float(
                average_precision_score(
                    labels,
                    scores,
                )
            ),
            "false_positive_rate": float(
                fp / (fp + tn)
            ),
            "false_negative_rate": float(
                fn / (fn + tp)
            ),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        }
    )

    return {
        key: value.item()
        if isinstance(value, np.generic)
        else value
        for key, value in metrics.items()
    }


def verify_metrics(computed, stored):
    keys = list(METRICS) + [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]

    differences = {}

    for key in keys:
        if key not in stored:
            continue

        difference = abs(
            float(computed[key])
            - float(stored[key])
        )

        require(
            difference <= 1e-6,
            f"Metric reproduction mismatch: {key}",
        )

        differences[key] = difference

    return differences


def compare_metrics(v1_metrics, v2_metrics):
    rows = []

    for key, name in METRICS.items():
        first = float(v1_metrics[key])
        second = float(v2_metrics[key])

        lower_is_better = key in {
            "eer",
            "false_positive_rate",
            "false_negative_rate",
        }

        difference = second - first

        improved = (
            difference < 0
            if lower_is_better
            else difference > 0
        )

        rows.append(
            {
                "metric": key,
                "metric_name": name,
                "v1": first,
                "v2": second,
                "change_percentage_points": (
                    difference * 100
                ),
                "relative_change_percent": (
                    difference / first * 100
                    if first != 0
                    else None
                ),
                "direction": (
                    "unchanged"
                    if difference == 0
                    else "improved"
                    if improved
                    else "declined"
                ),
            }
        )

    return pd.DataFrame(rows)


def compare_attacks(paired, v1_threshold, v2_threshold):
    v1 = pd.read_csv(
        V1_DIR / "test_attack_results.csv"
    )

    v2 = pd.read_csv(
        V2_DIR / "test_attack_results.csv"
    )

    require(
        set(v1["attack_id"])
        == set(v2["attack_id"])
        == set(ATTACKS),
        "Attack identifier mismatch.",
    )

    require(
        v1["attack_id"].is_unique
        and v2["attack_id"].is_unique,
        "Duplicate attack results.",
    )

    v1 = v1.set_index("attack_id")
    v2 = v2.set_index("attack_id")

    bonafide = paired[paired["label"] == 0]

    rows = []

    for attack in ATTACKS:
        spoof = paired[
            (paired["label"] == 1)
            & (paired["attack_id"] == attack)
        ]

        require(
            len(spoof) == 4914,
            f"Invalid attack count: {attack}",
        )

        subset = pd.concat(
            [bonafide, spoof],
            ignore_index=True,
        )

        first = recompute_metrics(
            subset,
            "v1",
            v1_threshold,
        )

        second = recompute_metrics(
            subset,
            "v2",
            v2_threshold,
        )

        detected_v1 = int(first["true_positives"])
        detected_v2 = int(second["true_positives"])

        require(
            detected_v1
            == int(
                v1.loc[
                    attack,
                    "detected_spoof_recordings",
                ]
            )
            and detected_v2
            == int(
                v2.loc[attack, "detected_spoofs"]
            ),
            f"Attack detection mismatch: {attack}",
        )

        for metric in ("eer", "roc_auc"):
            require(
                abs(
                    first[metric]
                    - float(v1.loc[attack, metric])
                ) <= 1e-6
                and abs(
                    second[metric]
                    - float(v2.loc[attack, metric])
                ) <= 1e-6,
                f"Attack metric mismatch: {attack}, {metric}",
            )

        rows.append(
            {
                "attack_id": attack,
                "spoof_recordings": len(spoof),
                "v1_detected": detected_v1,
                "v2_detected": detected_v2,
                "additional_detections": (
                    detected_v2 - detected_v1
                ),
                "v1_missed": int(first["false_negatives"]),
                "v2_missed": int(second["false_negatives"]),
                "v1_recall": first["recall"],
                "v2_recall": second["recall"],
                "recall_change_pp": (
                    second["recall"] - first["recall"]
                ) * 100,
                "v1_eer": first["eer"],
                "v2_eer": second["eer"],
                "eer_change_pp": (
                    second["eer"] - first["eer"]
                ) * 100,
                "v1_roc_auc": first["roc_auc"],
                "v2_roc_auc": second["roc_auc"],
                "corrected_by_v2": int(
                    (
                        spoof["outcome"]
                        == "corrected_by_v2"
                    ).sum()
                ),
                "regressed_in_v2": int(
                    (
                        spoof["outcome"]
                        == "regressed_in_v2"
                    ).sum()
                ),
            }
        )

    return pd.DataFrame(rows)


def calculate_paired_outcomes(paired):
    rows = []

    for name, subset in (
        ("overall", paired),
        ("bonafide", paired[paired["label"] == 0]),
        ("spoof", paired[paired["label"] == 1]),
    ):
        counts = subset["outcome"].value_counts()

        corrected = int(
            counts.get("corrected_by_v2", 0)
        )

        regressed = int(
            counts.get("regressed_in_v2", 0)
        )

        discordant = corrected + regressed

        p_value = (
            float(
                binomtest(
                    corrected,
                    discordant,
                    p=0.5,
                    alternative="two-sided",
                ).pvalue
            )
            if discordant
            else 1.0
        )

        rows.append(
            {
                "category": name,
                "recordings": len(subset),
                "both_correct": int(
                    counts.get("both_correct", 0)
                ),
                "corrected_by_v2": corrected,
                "regressed_in_v2": regressed,
                "both_incorrect": int(
                    counts.get("both_incorrect", 0)
                ),
                "net_corrected": corrected - regressed,
                "discordant_pairs": discordant,
                "mcnemar_exact_p_value": p_value,
            }
        )

    return pd.DataFrame(rows)


def plot_overall_metrics(metrics):
    selected = metrics[
        metrics["metric"].isin(
            [
                "accuracy",
                "balanced_accuracy",
                "recall",
                "specificity",
                "f1",
                "roc_auc",
            ]
        )
    ]

    positions = np.arange(len(selected))
    width = 0.36

    figure, axis = plt.subplots(figsize=(12, 6))

    first = axis.bar(
        positions - width / 2,
        selected["v1"] * 100,
        width,
        label="Audio V1",
        color=V1_COLOR,
    )

    second = axis.bar(
        positions + width / 2,
        selected["v2"] * 100,
        width,
        label="Audio V2",
        color=V2_COLOR,
    )

    axis.bar_label(first, fmt="%.2f", fontsize=9)
    axis.bar_label(second, fmt="%.2f", fontsize=9)

    axis.set_xticks(
        positions,
        selected["metric_name"],
        rotation=15,
    )

    axis.set_ylim(0, 110)
    axis.set_ylabel("Performance (%)")
    axis.set_title("Audio V1 vs V2 Overall Performance")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)

    save_figure(
        figure,
        "overall_performance_comparison.png",
    )


def plot_error_rates(metrics):
    selected = metrics[
        metrics["metric"].isin(
            [
                "eer",
                "false_positive_rate",
                "false_negative_rate",
            ]
        )
    ]

    positions = np.arange(len(selected))
    width = 0.35

    figure, axis = plt.subplots(figsize=(9, 6))

    first = axis.bar(
        positions - width / 2,
        selected["v1"] * 100,
        width,
        label="Audio V1",
        color=V1_COLOR,
    )

    second = axis.bar(
        positions + width / 2,
        selected["v2"] * 100,
        width,
        label="Audio V2",
        color=V2_COLOR,
    )

    axis.bar_label(first, fmt="%.3f")
    axis.bar_label(second, fmt="%.3f")

    axis.set_xticks(
        positions,
        selected["metric_name"],
        rotation=10,
    )

    axis.set_ylim(
        0,
        max(
            selected["v1"].max(),
            selected["v2"].max(),
        ) * 115,
    )

    axis.set_ylabel("Error rate (%)")
    axis.set_title("Audio V1 vs V2 Error Rates")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)

    save_figure(
        figure,
        "error_rate_comparison.png",
    )


def plot_attack_metric(attacks, metric, title, filename):
    positions = np.arange(len(attacks))
    width = 0.38

    figure, axis = plt.subplots(figsize=(14, 6))

    axis.bar(
        positions - width / 2,
        attacks[f"v1_{metric}"] * 100,
        width,
        label="Audio V1",
        color=V1_COLOR,
    )

    axis.bar(
        positions + width / 2,
        attacks[f"v2_{metric}"] * 100,
        width,
        label="Audio V2",
        color=V2_COLOR,
    )

    axis.set_xticks(
        positions,
        attacks["attack_id"],
    )

    axis.set_xlabel("Unseen attack type")
    axis.set_ylabel(
        "Recall (%)" if metric == "recall"
        else "Equal error rate (%)"
    )

    axis.set_title(title)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)

    save_figure(figure, filename)


def plot_roc_comparison(paired, first, second):
    figure, axis = plt.subplots(figsize=(8, 6))

    for version, metrics, color, name in (
        ("v1", first, V1_COLOR, "Audio V1"),
        ("v2", second, V2_COLOR, "Audio V2"),
    ):
        fpr, tpr, _ = roc_curve(
            paired["label"],
            paired[f"{version}_score"],
        )

        axis.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2,
            label=(
                f"{name}: AUC "
                f"{metrics['roc_auc']:.4f}"
            ),
        )

        axis.scatter(
            metrics["false_positive_rate"],
            metrics["recall"],
            color=color,
            s=65,
            zorder=5,
        )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("Audio V1 vs V2 ROC Curves")
    axis.legend()
    axis.grid(alpha=0.25)

    save_figure(
        figure,
        "roc_comparison.png",
    )


def plot_paired_outcomes(outcomes):
    overall = outcomes.iloc[0]

    names = [
        "Both correct",
        "Corrected by V2",
        "Regressed in V2",
        "Both incorrect",
    ]

    values = [
        overall["both_correct"],
        overall["corrected_by_v2"],
        overall["regressed_in_v2"],
        overall["both_incorrect"],
    ]

    figure, axis = plt.subplots(figsize=(10, 6))

    bars = axis.bar(
        names,
        values,
        color=[
            "#16a34a",
            V2_COLOR,
            "#dc2626",
            V1_COLOR,
        ],
    )

    axis.bar_label(
        bars,
        labels=[
            f"{int(value):,}"
            for value in values
        ],
        padding=4,
    )

    axis.set_ylim(0, max(values) * 1.15)
    axis.set_ylabel("Recordings")
    axis.set_title("Paired Recording Classification Outcomes")
    axis.grid(axis="y", alpha=0.25)

    save_figure(
        figure,
        "paired_prediction_outcomes.png",
    )


def plot_model_parameters(v1_parameters, v2_parameters):
    figure, axis = plt.subplots(figsize=(7, 5))

    values = [v1_parameters, v2_parameters]

    bars = axis.bar(
        ["Audio V1", "Audio V2"],
        values,
        color=[V1_COLOR, V2_COLOR],
        width=0.55,
    )

    axis.bar_label(
        bars,
        labels=[
            f"{value:,}"
            for value in values
        ],
        padding=4,
    )

    axis.set_ylim(0, max(values) * 1.15)
    axis.set_ylabel("Trainable parameters")
    axis.set_title("Audio Model Parameter Comparison")
    axis.grid(axis="y", alpha=0.25)

    save_figure(
        figure,
        "model_parameter_comparison.png",
    )


def main():
    started = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    v1, v2, paired = load_results()

    print("Recording-Level Alignment: VERIFIED")
    print("Speaker and Attack Metadata: VERIFIED")
    print("Frozen Thresholds: VERIFIED")

    first = recompute_metrics(
        paired,
        "v1",
        float(v1["frozen_threshold"]),
    )

    second = recompute_metrics(
        paired,
        "v2",
        float(v2["threshold"]),
    )

    differences_v1 = verify_metrics(
        first,
        v1["optimized_metrics"],
    )

    differences_v2 = verify_metrics(
        second,
        v2["metrics"],
    )

    print("Overall Metric Reproduction: VERIFIED")

    metrics = compare_metrics(first, second)

    attacks = compare_attacks(
        paired,
        float(v1["frozen_threshold"]),
        float(v2["threshold"]),
    )

    print("Attack-Wise Metric Reproduction: VERIFIED")

    outcomes = calculate_paired_outcomes(paired)

    require(
        int(outcomes.iloc[0]["net_corrected"])
        == (
            second["true_positives"]
            + second["true_negatives"]
            - first["true_positives"]
            - first["true_negatives"]
        ),
        "Paired classification count mismatch.",
    )

    require(
        int(attacks["additional_detections"].sum())
        == (
            second["true_positives"]
            - first["true_positives"]
        ),
        "Attack improvement count mismatch.",
    )

    v1_parameters = 425329
    v2_parameters = int(v2["model_parameters"])

    metrics.to_csv(
        OUTPUT_DIR / "overall_metric_comparison.csv",
        index=False,
    )

    attacks.to_csv(
        OUTPUT_DIR / "attack_comparison.csv",
        index=False,
    )

    outcomes.to_csv(
        OUTPUT_DIR / "paired_outcome_summary.csv",
        index=False,
    )

    paired.to_csv(
        OUTPUT_DIR / "paired_recording_predictions.csv",
        index=False,
    )

    plot_overall_metrics(metrics)
    plot_error_rates(metrics)

    plot_attack_metric(
        attacks,
        "recall",
        "Audio V1 vs V2 Attack-Wise Recall",
        "attack_recall_comparison.png",
    )

    plot_attack_metric(
        attacks,
        "eer",
        "Audio V1 vs V2 Attack-Wise EER",
        "attack_eer_comparison.png",
    )

    plot_roc_comparison(
        paired,
        first,
        second,
    )

    plot_paired_outcomes(outcomes)

    plot_model_parameters(
        v1_parameters,
        v2_parameters,
    )

    summary = {
        "dataset": "ASVspoof 2019 LA",
        "partition": "eval",
        "paired_recordings": len(paired),
        "evaluation_segments": EXPECTED_SEGMENTS,
        "unseen_attack_types": list(ATTACKS),
        "v1_architecture": v1["architecture"],
        "v2_architecture": v2["architecture"],
        "v1_threshold": v1["frozen_threshold"],
        "v2_threshold": v2["threshold"],
        "v1_parameters": v1_parameters,
        "v2_parameters": v2_parameters,
        "parameter_reduction_percent": (
            (v1_parameters - v2_parameters)
            / v1_parameters * 100
        ),
        "additional_spoof_detections": (
            second["true_positives"]
            - first["true_positives"]
        ),
        "additional_false_positives": (
            second["false_positives"]
            - first["false_positives"]
        ),
        "missed_spoof_reduction_percent": (
            (
                first["false_negatives"]
                - second["false_negatives"]
            )
            / first["false_negatives"] * 100
        ),
        "relative_eer_reduction_percent": (
            (first["eer"] - second["eer"])
            / first["eer"] * 100
        ),
        "improved_attack_types": int(
            (attacks["additional_detections"] > 0).sum()
        ),
        "unchanged_attack_types": int(
            (attacks["additional_detections"] == 0).sum()
        ),
        "declined_attack_types": int(
            (attacks["additional_detections"] < 0).sum()
        ),
        "maximum_v1_metric_difference": max(
            differences_v1.values()
        ),
        "maximum_v2_metric_difference": max(
            differences_v2.values()
        ),
        "paired_outcomes": outcomes.to_dict(
            orient="records"
        ),
        "source_artifact_sha256": {
            "v1_results": file_hash(
                V1_DIR / "test_results.json"
            ),
            "v2_results": file_hash(
                V2_DIR / "test_results.json"
            ),
            "v1_predictions": file_hash(
                V1_DIR / "test_predictions.csv"
            ),
            "v2_predictions": file_hash(
                V2_DIR / "test_predictions.csv"
            ),
        },
        "comparison_limitations": [
            "Both models use different development-derived operating thresholds.",
            "Architecture, representation and threshold policy changed together.",
            "The comparison does not isolate individual architectural contributions.",
            "Evaluation recordings may be correlated within speakers and attacks.",
            "Recording-level McNemar results are descriptive and do not account for clustering.",
            "The evaluation benchmark was previously examined during V1 development.",
            "Independent external audio testing remains necessary.",
        ],
        "recommended_model": "Audio V2",
        "model_retrained": False,
        "threshold_modified": False,
        "normalization_refitted": False,
        "duration_seconds": (
            time.perf_counter() - started
        ),
        "status": "completed",
    }

    (
        OUTPUT_DIR / "comparison_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False,
        )
    )

    print("=" * 76)
    print("DeepTrace AI - Audio V1 vs V2 Comparative Analysis")
    print("=" * 76)
    print(f"Paired Recordings: {len(paired):,}")
    print("Metric Reproduction: PASSED")

    display = metrics[
        [
            "metric_name",
            "v1",
            "v2",
            "change_percentage_points",
            "direction",
        ]
    ].copy()

    display["v1"] *= 100
    display["v2"] *= 100

    print(
        display.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nAttack-Wise Comparison\n")

    print(
        attacks[
            [
                "attack_id",
                "v1_detected",
                "v2_detected",
                "additional_detections",
                "recall_change_pp",
                "eer_change_pp",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nPaired Classification Outcomes\n")

    print(
        outcomes.to_string(index=False)
    )

    print("=" * 76)
    print(
        f"Additional Spoof Detections: "
        f"{summary['additional_spoof_detections']:,}"
    )
    print(
        f"Additional False Positives: "
        f"{summary['additional_false_positives']:,}"
    )
    print(
        f"Missed Spoof Reduction: "
        f"{summary['missed_spoof_reduction_percent']:.6f}%"
    )
    print(
        f"Relative EER Reduction: "
        f"{summary['relative_eer_reduction_percent']:.6f}%"
    )
    print(
        f"Parameter Reduction: "
        f"{summary['parameter_reduction_percent']:.6f}%"
    )
    print(
        f"Improved Attack Types: "
        f"{summary['improved_attack_types']}"
    )
    print(
        f"Unchanged Attack Types: "
        f"{summary['unchanged_attack_types']}"
    )
    print(
        f"Declined Attack Types: "
        f"{summary['declined_attack_types']}"
    )
    print("Recommended Model: Audio V2")
    print("Threshold Modified: False")
    print("Model Retrained: False")
    print(f"Duration: {summary['duration_seconds']:.3f}s")
    print(f"Output Directory: {OUTPUT_DIR}")
    print("Baseline Comparative Analysis: COMPLETED")


if __name__ == "__main__":
    main()