import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.audio_v2.config import REPORT_DIR

TRAINING_DIR = REPORT_DIR / "training"
OUTPUT_DIR = REPORT_DIR / "comparison"

VERIFICATION_PATH = (
    REPORT_DIR / "attack_disjoint_checkpoint_verification.json"
)

ATTACKS = tuple(f"A{i:02d}" for i in range(1, 7))

EXPERIMENTS = {
    "lfcc_standard": "LFCC Standard",
    "lfcc_augmented": "LFCC Augmented",
    "log_mel_standard": "Log-Mel Standard",
    "log_mel_augmented": "Log-Mel Augmented",
}

COLORS = {
    "LFCC Standard": "#2563EB",
    "LFCC Augmented": "#0D9488",
    "Log-Mel Standard": "#EA580C",
    "Log-Mel Augmented": "#9333EA",
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=4, allow_nan=False)
    )


def load_verified_experiments():
    verification = read_json(VERIFICATION_PATH)

    if (
        verification["verification_status"] != "passed"
        or verification["verified_checkpoints"] != 24
        or verification["failed_checkpoints"] != 0
        or verification["evaluation_partition_used"]
    ):
        raise RuntimeError("Checkpoint verification is incomplete")

    verified = {
        (item["fold"], item["experiment"]): item
        for item in verification["results"]
    }

    if len(verified) != 24:
        raise RuntimeError("Invalid verification records")

    rows = []
    epoch_rows = []

    for attack in ATTACKS:
        fold = f"holdout_{attack}"

        for experiment, display_name in EXPERIMENTS.items():
            directory = TRAINING_DIR / fold / experiment

            summary = read_json(
                directory / "training_summary.json"
            )

            history = read_json(
                directory / "training_history.json"
            )

            config = read_json(
                directory / "training_config.json"
            )

            result = verified[(fold, experiment)]

            if (
                summary["status"] != "completed"
                or summary["completed_epochs"] != 5
                or len(history) != 5
                or summary["evaluation_partition_used"]
                or config["evaluation_partition_used"]
                or config["smoke"]
                or result["verification_status"] != "passed"
            ):
                raise RuntimeError(
                    f"Invalid experiment: {fold}/{experiment}"
                )

            best = min(
                history,
                key=lambda entry: entry["validation"]["metrics"]["eer"]
            )

            metrics = best["validation"]["metrics"]

            if not np.isclose(
                metrics["eer"],
                result["reproduced_eer"],
                rtol=0,
                atol=1e-6
            ):
                raise RuntimeError(
                    f"EER mismatch: {fold}/{experiment}"
                )

            if best["epoch"] != summary["best_epoch"]:
                raise RuntimeError(
                    f"Best epoch mismatch: {fold}/{experiment}"
                )

            rows.append({
                "attack": attack,
                "fold": fold,
                "experiment": experiment,
                "configuration": display_name,
                "representation": config["representation"],
                "augmentation": config["augmentation_enabled"],
                "best_epoch": best["epoch"],
                "eer_percent": metrics["eer"] * 100,
                "roc_auc_percent": metrics["roc_auc"] * 100,
                "accuracy_percent": metrics["accuracy"] * 100,
                "balanced_accuracy_percent":
                    metrics["balanced_accuracy"] * 100,
                "precision_percent": metrics["precision"] * 100,
                "recall_percent": metrics["recall"] * 100,
                "specificity_percent": metrics["specificity"] * 100,
                "f1_percent": metrics["f1"] * 100,
                "eer_threshold": metrics["eer_threshold"],
                "training_duration_seconds":
                    summary["training_duration_seconds"],
                "checkpoint_size_mib":
                    result["checkpoint_size_mib"],
                "training_recordings":
                    config["training_recordings"],
                "validation_recordings":
                    config["validation_recordings"],
                "training_segments":
                    config["training_segments"],
                "validation_segments":
                    config["validation_segments"],
                "verification_status": "passed"
            })

            for entry in history:
                epoch_rows.append({
                    "attack": attack,
                    "configuration": display_name,
                    "epoch": entry["epoch"],
                    "training_loss":
                        entry["training"]["loss"],
                    "validation_loss":
                        entry["validation"]["loss"],
                    "training_segment_accuracy_percent":
                        entry["training"]["segment_accuracy"] * 100,
                    "validation_eer_percent":
                        entry["validation"]["metrics"]["eer"] * 100,
                    "validation_roc_auc_percent":
                        entry["validation"]["metrics"]["roc_auc"] * 100,
                    "learning_rate": entry["learning_rate"]
                })

    experiments = pd.DataFrame(rows)
    epochs = pd.DataFrame(epoch_rows)

    if len(experiments) != 24 or len(epochs) != 120:
        raise RuntimeError("Unexpected experiment count")

    return experiments, epochs


def calculate_ranking(experiments):
    ranking = (
        experiments.groupby("configuration")
        .agg(
            folds=("attack", "count"),
            mean_eer_percent=("eer_percent", "mean"),
            median_eer_percent=("eer_percent", "median"),
            std_eer_percent=("eer_percent", "std"),
            best_eer_percent=("eer_percent", "min"),
            worst_eer_percent=("eer_percent", "max"),
            mean_roc_auc_percent=("roc_auc_percent", "mean"),
            mean_accuracy_percent=("accuracy_percent", "mean"),
            mean_balanced_accuracy_percent=(
                "balanced_accuracy_percent", "mean"
            ),
            mean_training_duration_seconds=(
                "training_duration_seconds", "mean"
            ),
            total_training_duration_seconds=(
                "training_duration_seconds", "sum"
            ),
            minimum_eer_threshold=("eer_threshold", "min"),
            maximum_eer_threshold=("eer_threshold", "max")
        )
        .reset_index()
        .sort_values(
            ["mean_eer_percent", "worst_eer_percent"]
        )
        .reset_index(drop=True)
    )

    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))

    return ranking


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


def plot_mean_eer(ranking):
    fig, ax = plt.subplots(figsize=(10, 6))

    names = ranking["configuration"]
    values = ranking["mean_eer_percent"]

    bars = ax.bar(
        names,
        values,
        color=[COLORS[name] for name in names],
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[f"{value:.4f}%" for value in values],
        padding=5
    )

    ax.set_title("Mean EER Across Six Attack-Disjoint Folds")
    ax.set_ylabel("Equal Error Rate (%)")
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "mean_eer_comparison.png")


def plot_attack_comparison(experiments):
    fig, ax = plt.subplots(figsize=(12, 6))

    positions = np.arange(len(ATTACKS))
    width = 0.19

    for index, name in enumerate(EXPERIMENTS.values()):
        subset = (
            experiments[experiments["configuration"] == name]
            .set_index("attack")
            .loc[list(ATTACKS)]
        )

        ax.bar(
            positions + (index - 1.5) * width,
            subset["eer_percent"],
            width=width,
            label=name,
            color=COLORS[name]
        )

    ax.set_xticks(positions, ATTACKS)
    ax.set_xlabel("Held-Out Attack")
    ax.set_ylabel("Equal Error Rate (%)")
    ax.set_title("Attack-Specific Generalization Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "attack_eer_comparison.png")


def plot_eer_heatmap(experiments):
    matrix = experiments.pivot(
        index="configuration",
        columns="attack",
        values="eer_percent"
    ).loc[list(EXPERIMENTS.values()), list(ATTACKS)]

    fig, ax = plt.subplots(figsize=(11, 5))

    image = ax.imshow(
        matrix.to_numpy(),
        cmap="YlOrRd",
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(len(ATTACKS)),
        ATTACKS
    )

    ax.set_yticks(
        np.arange(len(matrix.index)),
        matrix.index
    )

    maximum = matrix.to_numpy().max()

    for i in range(len(matrix.index)):
        for j in range(len(ATTACKS)):
            value = matrix.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.4f}%",
                ha="center",
                va="center",
                color="white" if value > maximum * 0.55 else "black",
                fontsize=10
            )

    fig.colorbar(image, ax=ax, label="EER (%)")
    ax.set_title("Attack-Disjoint EER Heatmap")

    save_figure(fig, "attack_eer_heatmap.png")


def plot_learning_curves(epochs):
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9)
    )

    for ax, attack in zip(axes.flat, ATTACKS):
        for name in EXPERIMENTS.values():
            subset = epochs[
                (epochs["attack"] == attack)
                & (epochs["configuration"] == name)
            ].sort_values("epoch")

            ax.plot(
                subset["epoch"],
                subset["validation_eer_percent"],
                marker="o",
                linewidth=2,
                color=COLORS[name],
                label=name
            )

        ax.set_title(f"Held-Out Attack {attack}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation EER (%)")
        ax.set_xticks(range(1, 6))
        ax.grid(alpha=0.2)

    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4
    )

    fig.subplots_adjust(bottom=0.12)

    save_figure(fig, "validation_eer_learning_curves.png")


def plot_threshold_variation(experiments):
    fig, ax = plt.subplots(figsize=(12, 6))

    for name in EXPERIMENTS.values():
        subset = (
            experiments[experiments["configuration"] == name]
            .set_index("attack")
            .loc[list(ATTACKS)]
        )

        ax.plot(
            ATTACKS,
            subset["eer_threshold"],
            marker="o",
            linewidth=2,
            label=name,
            color=COLORS[name]
        )

    ax.set_title("EER Threshold Variation Across Attacks")
    ax.set_xlabel("Held-Out Attack")
    ax.set_ylabel("EER Operating Threshold")
    ax.set_ylim(-0.03, 1.03)
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, "threshold_variation.png")


def plot_training_duration(ranking):
    fig, ax = plt.subplots(figsize=(10, 6))

    names = ranking["configuration"]

    values = (
        ranking["mean_training_duration_seconds"] / 60
    )

    bars = ax.bar(
        names,
        values,
        color=[COLORS[name] for name in names],
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[f"{value:.2f} min" for value in values],
        padding=5
    )

    ax.set_title("Average Training Duration per Fold")
    ax.set_ylabel("Duration (Minutes)")
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "training_duration_comparison.png")


def calculate_augmentation_effect(experiments):
    rows = []

    for representation in ("lfcc", "log_mel"):
        subset = experiments[
            experiments["representation"] == representation
        ]

        for attack in ATTACKS:
            fold = subset[subset["attack"] == attack]

            standard = float(
                fold.loc[
                    ~fold["augmentation"], "eer_percent"
                ].iloc[0]
            )

            augmented = float(
                fold.loc[
                    fold["augmentation"], "eer_percent"
                ].iloc[0]
            )

            rows.append({
                "representation": representation,
                "attack": attack,
                "standard_eer_percent": standard,
                "augmented_eer_percent": augmented,
                "difference_percentage_points":
                    augmented - standard,
                "augmentation_improved":
                    augmented < standard
            })

    return pd.DataFrame(rows)


def main():
    started = time.perf_counter()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    experiments, epochs = load_verified_experiments()

    ranking = calculate_ranking(experiments)

    augmentation = calculate_augmentation_effect(
        experiments
    )

    experiments.to_csv(
        OUTPUT_DIR / "experiment_results.csv",
        index=False
    )

    epochs.to_csv(
        OUTPUT_DIR / "epoch_results.csv",
        index=False
    )

    ranking.to_csv(
        OUTPUT_DIR / "model_ranking.csv",
        index=False
    )

    augmentation.to_csv(
        OUTPUT_DIR / "augmentation_effect.csv",
        index=False
    )

    plot_mean_eer(ranking)
    plot_attack_comparison(experiments)
    plot_eer_heatmap(experiments)
    plot_learning_curves(epochs)
    plot_threshold_variation(experiments)
    plot_training_duration(ranking)

    selected = ranking.iloc[0]

    summary = {
        "total_experiments": len(experiments),
        "total_folds": len(ATTACKS),
        "total_epochs": len(epochs),
        "verified_checkpoints": 24,
        "evaluation_partition_used": False,
        "selection_metric": "mean_attack_disjoint_eer",
        "tie_breaker": "worst_fold_eer",
        "recommended_configuration":
            str(selected["configuration"]),
        "recommended_mean_eer_percent":
            float(selected["mean_eer_percent"]),
        "recommended_worst_eer_percent":
            float(selected["worst_eer_percent"]),
        "recommended_mean_roc_auc_percent":
            float(selected["mean_roc_auc_percent"]),
        "total_training_duration_seconds":
            float(experiments["training_duration_seconds"].sum()),
        "total_training_segment_instances":
            int(experiments["training_segments"].sum() * 5),
        "total_validation_recording_instances":
            int(experiments["validation_recordings"].sum() * 5),
        "ranking": ranking.to_dict(orient="records"),
        "analysis_duration_seconds":
            time.perf_counter() - started,
        "status": "completed"
    }

    write_json(
        OUTPUT_DIR / "comparison_summary.json",
        summary
    )

    print("=" * 76)
    print("DeepTrace AI - Audio V2 Comparative Analysis")
    print("=" * 76)

    print(f"Experiments: {len(experiments)}")
    print(f"Attack-Disjoint Folds: {len(ATTACKS)}")
    print(f"Training Epochs: {len(epochs)}")
    print("Verified Checkpoints: 24/24")
    print("Evaluation Partition Used: False")

    print("\nModel Ranking\n")

    print(
        ranking[
            [
                "rank",
                "configuration",
                "mean_eer_percent",
                "worst_eer_percent",
                "mean_roc_auc_percent"
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print(
        f"\nRecommended Configuration: "
        f"{summary['recommended_configuration']}"
    )

    print(
        f"Mean EER: "
        f"{summary['recommended_mean_eer_percent']:.6f}%"
    )

    print(
        f"Worst-Fold EER: "
        f"{summary['recommended_worst_eer_percent']:.6f}%"
    )

    print(
        f"Total Training Duration: "
        f"{summary['total_training_duration_seconds'] / 3600:.3f} hours"
    )

    print(
        f"Analysis Duration: "
        f"{summary['analysis_duration_seconds']:.3f}s"
    )

    print(f"Output Directory: {OUTPUT_DIR}")
    print("Comparative Analysis: COMPLETED")


if __name__ == "__main__":
    main()