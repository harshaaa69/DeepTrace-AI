import hashlib
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.audio_v2.config import MODEL_DIR, REPORT_DIR

CALIBRATION_DIR = REPORT_DIR / "calibration"
OUTPUT_DIR = CALIBRATION_DIR / "analysis"

FOLDS = tuple(
    f"holdout_A{i:02d}" for i in range(1, 7)
) + ("full",)

QUANTILES = (
    0.0,
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.25,
    0.5,
    0.75,
    0.95,
    0.975,
    0.99,
    0.995,
    0.999,
    1.0
)

BASE_THRESHOLDS = (
    0.00001,
    0.00005,
    0.0001,
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.025,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.99
)

FPR_TARGETS = (
    0.001,
    0.005,
    0.01,
    0.02,
    0.05
)


def load_scores():
    summary = json.loads(
        (
            CALIBRATION_DIR
            / "score_extraction_summary.json"
        ).read_text()
    )

    if (
        summary["status"] != "completed"
        or summary["verified_models"] != 7
        or summary["evaluation_partition_used"]
        or summary["source_partition"] != "dev"
    ):
        raise RuntimeError("Invalid calibration source")

    metadata = {
        item["fold"]: item
        for item in summary["fold_summaries"]
    }

    datasets = {}

    for fold in FOLDS:
        path = (
            CALIBRATION_DIR
            / f"{fold}_recording_scores.csv"
        )

        frame = pd.read_csv(
            path,
            keep_default_na=False
        )

        expected = 24844 if fold == "full" else 6264

        if (
            len(frame) != expected
            or not frame["audio_id"].is_unique
            or set(frame["fold"]) != {fold}
            or set(frame["label"]) != {0, 1}
            or not frame["spoof_score"].between(0, 1).all()
            or not np.isfinite(frame["spoof_score"]).all()
        ):
            raise RuntimeError(
                f"Invalid recording scores: {fold}"
            )

        genuine = frame[frame["label"] == 0]
        spoof = frame[frame["label"] == 1]

        if len(genuine) != 2548:
            raise RuntimeError(
                f"Invalid bonafide count: {fold}"
            )

        expected_attacks = (
            {f"A{i:02d}" for i in range(1, 7)}
            if fold == "full"
            else {fold.replace("holdout_", "")}
        )

        if set(spoof["attack_id"]) != expected_attacks:
            raise RuntimeError(
                f"Invalid spoof attacks: {fold}"
            )

        if not (
            spoof.groupby("attack_id").size() == 3716
        ).all():
            raise RuntimeError(
                f"Invalid attack counts: {fold}"
            )

        checkpoint_path = (
            MODEL_DIR
            / fold
            / "lfcc_standard"
            / "best_model.pth"
        )

        with checkpoint_path.open("rb") as file:
            checkpoint_hash = hashlib.file_digest(
                file,
                "sha256"
            ).hexdigest()

        if checkpoint_hash != metadata[fold]["checkpoint_sha256"]:
            raise RuntimeError(
                f"Checkpoint fingerprint mismatch: {fold}"
            )

        datasets[fold] = frame

    reference_genuine = set(
        datasets["full"].loc[
            datasets["full"]["label"] == 0,
            "audio_id"
        ]
    )

    for fold in FOLDS[:-1]:
        fold_genuine = set(
            datasets[fold].loc[
                datasets[fold]["label"] == 0,
                "audio_id"
            ]
        )

        if fold_genuine != reference_genuine:
            raise RuntimeError(
                f"Bonafide recording mismatch: {fold}"
            )

    return datasets, metadata


def calculate_operating_metrics(frame, threshold):
    labels = frame["label"].to_numpy()
    scores = frame["spoof_score"].to_numpy()

    predictions = scores >= threshold

    tn = int(np.sum((labels == 0) & ~predictions))
    fp = int(np.sum((labels == 0) & predictions))
    fn = int(np.sum((labels == 1) & ~predictions))
    tp = int(np.sum((labels == 1) & predictions))

    fpr = fp / (fp + tn)
    fnr = fn / (fn + tp)
    recall = 1 - fnr
    specificity = 1 - fpr

    precision = (
        tp / (tp + fp)
        if tp + fp
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(labels),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }


def calculate_quantiles(datasets):
    rows = []

    for fold, frame in datasets.items():
        for label, name in (
            (0, "bonafide"),
            (1, "spoof")
        ):
            scores = frame.loc[
                frame["label"] == label,
                "spoof_score"
            ].to_numpy()

            for quantile in QUANTILES:
                rows.append({
                    "fold": fold,
                    "class_name": name,
                    "quantile": quantile,
                    "score": float(
                        np.quantile(scores, quantile)
                    )
                })

    return pd.DataFrame(rows)


def calculate_threshold_sensitivity(
    datasets,
    metadata
):
    thresholds = sorted(
        set(BASE_THRESHOLDS)
        | {
            float(item["eer_threshold"])
            for item in metadata.values()
        }
    )

    rows = []

    for fold, frame in datasets.items():
        for threshold in thresholds:
            metrics = calculate_operating_metrics(
                frame,
                threshold
            )

            rows.append({
                "fold": fold,
                **metrics
            })

    return pd.DataFrame(rows)


def find_fpr_threshold(frame, target):
    genuine = np.sort(
        frame.loc[
            frame["label"] == 0,
            "spoof_score"
        ].to_numpy()
    )[::-1]

    allowed = int(
        np.floor(target * len(genuine))
    )

    threshold = float(
        np.nextafter(
            genuine[allowed],
            np.inf
        )
    )

    return threshold


def calculate_fpr_policies(datasets):
    rows = []

    for fold, frame in datasets.items():
        for target in FPR_TARGETS:
            threshold = find_fpr_threshold(
                frame,
                target
            )

            metrics = calculate_operating_metrics(
                frame,
                threshold
            )

            if metrics["false_positive_rate"] > target + 1e-12:
                raise RuntimeError(
                    f"FPR constraint failed: {fold}"
                )

            rows.append({
                "fold": fold,
                "target_fpr": target,
                **metrics
            })

    return pd.DataFrame(rows)


def save_figure(fig, name):
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_score_distributions(datasets):
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(19, 9)
    )

    bins = np.linspace(-8, 8, 81)

    for ax, fold in zip(axes.flat, FOLDS):
        frame = datasets[fold]

        for label, name, color in (
            (0, "Bonafide", "#2563EB"),
            (1, "Spoof", "#DC2626")
        ):
            scores = frame.loc[
                frame["label"] == label,
                "spoof_score"
            ].to_numpy()

            scores = np.clip(
                scores,
                1e-8,
                1 - 1e-8
            )

            log_odds = np.log10(
                scores / (1 - scores)
            )

            ax.hist(
                log_odds,
                bins=bins,
                density=True,
                alpha=0.6,
                label=name,
                color=color
            )

        ax.set_title(
            fold.replace("holdout_", "")
        )

        ax.set_xlabel("Log10 Score Odds")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.15)

    axes.flat[-1].axis("off")

    fig.suptitle(
        "LFCC Recording-Level Score Distributions",
        fontsize=16
    )

    save_figure(
        fig,
        "recording_score_distributions.png"
    )


def plot_threshold_sensitivity(sensitivity):
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(19, 9)
    )

    for ax, fold in zip(axes.flat, FOLDS):
        frame = sensitivity[
            sensitivity["fold"] == fold
        ].sort_values("threshold")

        ax.semilogx(
            frame["threshold"],
            frame["false_positive_rate"] * 100,
            label="False Positive Rate",
            color="#2563EB"
        )

        ax.semilogx(
            frame["threshold"],
            frame["false_negative_rate"] * 100,
            label="False Negative Rate",
            color="#DC2626"
        )

        ax.set_title(
            fold.replace("holdout_", "")
        )

        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("Error Rate (%)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    axes.flat[-1].axis("off")

    fig.suptitle(
        "Decision Threshold Sensitivity",
        fontsize=16
    )

    save_figure(
        fig,
        "threshold_sensitivity.png"
    )


def plot_fpr_policies(policies):
    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for fold in FOLDS:
        frame = policies[
            policies["fold"] == fold
        ].sort_values("target_fpr")

        ax.plot(
            frame["target_fpr"] * 100,
            frame["recall"] * 100,
            marker="o",
            linewidth=2,
            label=fold.replace("holdout_", "")
        )

    ax.set_xlabel("Maximum Bonafide FPR (%)")
    ax.set_ylabel("Spoof Recall (%)")
    ax.set_title(
        "Spoof Detection Under False Positive Constraints"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "fpr_constrained_recall.png"
    )


def main():
    started = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    datasets, metadata = load_scores()

    quantiles = calculate_quantiles(
        datasets
    )

    sensitivity = calculate_threshold_sensitivity(
        datasets,
        metadata
    )

    policies = calculate_fpr_policies(
        datasets
    )

    quantiles.to_csv(
        OUTPUT_DIR / "score_quantiles.csv",
        index=False
    )

    sensitivity.to_csv(
        OUTPUT_DIR / "threshold_sensitivity.csv",
        index=False
    )

    policies.to_csv(
        OUTPUT_DIR / "fpr_constrained_policies.csv",
        index=False
    )

    plot_score_distributions(datasets)
    plot_threshold_sensitivity(sensitivity)
    plot_fpr_policies(policies)

    full = policies[
        policies["fold"] == "full"
    ].copy()

    full.to_csv(
        OUTPUT_DIR / "final_model_candidate_policies.csv",
        index=False
    )

    heldout = policies[
        policies["fold"] != "full"
    ]

    comparison = (
        heldout.groupby("target_fpr")
        .agg(
            mean_spoof_recall=("recall", "mean"),
            worst_spoof_recall=("recall", "min"),
            mean_balanced_accuracy=(
                "balanced_accuracy",
                "mean"
            ),
            minimum_threshold=("threshold", "min"),
            maximum_threshold=("threshold", "max")
        )
        .reset_index()
    )

    comparison.to_csv(
        OUTPUT_DIR / "heldout_policy_comparison.csv",
        index=False
    )

    report = {
        "verified_models": len(datasets),
        "recording_instances": sum(
            len(frame)
            for frame in datasets.values()
        ),
        "source_partition": "dev",
        "evaluation_partition_used": False,
        "threshold_sensitivity_rows": len(sensitivity),
        "quantile_rows": len(quantiles),
        "fpr_policy_rows": len(policies),
        "final_model_checkpoint_sha256":
            metadata["full"]["checkpoint_sha256"],
        "final_model_candidate_policies":
            full.to_dict(orient="records"),
        "heldout_policy_comparison":
            comparison.to_dict(orient="records"),
        "threshold_selected": False,
        "duration_seconds":
            time.perf_counter() - started,
        "status": "completed"
    }

    (
        OUTPUT_DIR
        / "calibration_analysis_summary.json"
    ).write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        )
    )

    print("=" * 76)
    print("DeepTrace AI - Audio V2 Calibration Analysis")
    print("=" * 76)

    print(f"Verified Models: {len(datasets)}/7")
    print(f"Recording Instances: {report['recording_instances']:,}")
    print(f"Threshold Sensitivity Rows: {len(sensitivity)}")
    print(f"Quantile Rows: {len(quantiles)}")
    print(f"FPR Policy Rows: {len(policies)}")

    print("\nFinal Model Candidate Policies\n")

    print(
        full[
            [
                "target_fpr",
                "threshold",
                "false_positive_rate",
                "recall",
                "balanced_accuracy",
                "false_positives",
                "false_negatives"
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}"
        )
    )

    print("\nHeld-Out Attack Policy Comparison\n")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}"
        )
    )

    print("\nEvaluation Partition Used: False")
    print("Threshold Selected: False")
    print(f"Duration: {report['duration_seconds']:.3f}s")
    print(f"Output Directory: {OUTPUT_DIR}")
    print("Calibration Analysis: COMPLETED")


if __name__ == "__main__":
    main()