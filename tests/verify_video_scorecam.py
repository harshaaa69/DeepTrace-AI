import csv
import json
import time

import numpy as np

from PIL import Image

from ml.image.config import (
    REPORT_DIR as IMAGE_REPORT_DIR,
)

from ml.video.config import (
    ROOT,
    MANIFEST_DIR,
    REPORT_DIR,
    SEQUENCE_LENGTH,
    IMAGE_SIZE,
)

from ml.video.spatial_encoder import VideoSpatialEncoder

from ml.video.frame_scoring import (
    summarize_frame_scores,
)

from ml.video.explainability import (
    VideoScoreCAM,
    save_score_timeline,
)


def load_image_threshold(encoder):
    path = (
        IMAGE_REPORT_DIR / "threshold_config.json"
    )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        configuration = json.load(file)

    if configuration["dataset_split"] != "validation":
        raise RuntimeError(
            "Invalid image threshold dataset."
        )

    if configuration["checkpoint_epoch"] != encoder.checkpoint_epoch:
        raise RuntimeError(
            "Image checkpoint epoch mismatch."
        )

    threshold = float(
        configuration["optimal_threshold"]
    )

    if not np.isfinite(threshold):
        raise ValueError(
            "Non-finite frame threshold."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Invalid frame threshold."
        )

    return threshold


def load_samples():
    path = (
        MANIFEST_DIR / "video_features_val.csv"
    )

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(
            csv.DictReader(file)
        )

    selected = {}

    for record in records:
        category = record["category"]

        if category not in selected:
            selected[category] = record

    if len(selected) != 5:
        raise RuntimeError(
            "Expected five manipulation categories."
        )

    return selected


def verify_artifacts(result, output_dir):
    artifacts = result["artifacts"]

    for name, relative_path in artifacts.items():
        path = output_dir / relative_path

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing explanation artifact: {name}"
            )

        if path.stat().st_size == 0:
            raise RuntimeError(
                f"Empty explanation artifact: {name}"
            )

    with Image.open(
        output_dir / artifacts["original"]
    ) as original:
        original_array = np.asarray(
            original.convert("RGB")
        )

        original_size = original.size

    for name in (
        "full_overlay",
        "annotated",
    ):
        with Image.open(
            output_dir / artifacts[name]
        ) as image:
            if image.size != original_size:
                raise RuntimeError(
                    f"Full-frame dimensions mismatch: {name}"
                )

    for name in (
        "face",
        "heatmap",
        "face_overlay",
    ):
        with Image.open(
            output_dir / artifacts[name]
        ) as image:
            if image.size != (
                IMAGE_SIZE,
                IMAGE_SIZE,
            ):
                raise RuntimeError(
                    f"Face dimensions mismatch: {name}"
                )

    activation = np.load(
        output_dir / artifacts["activation_map"],
        allow_pickle=False,
    )

    if activation.shape != (
        IMAGE_SIZE,
        IMAGE_SIZE,
    ):
        raise RuntimeError(
            "Activation map dimensions mismatch."
        )

    if not np.isfinite(activation).all():
        raise RuntimeError(
            "Non-finite activation values."
        )

    if np.any(activation < 0) or np.any(activation > 1):
        raise RuntimeError(
            "Activation values outside valid range."
        )

    with Image.open(
        output_dir / artifacts["full_overlay"]
    ) as overlay:
        overlay_array = np.asarray(
            overlay.convert("RGB")
        )

    x1, y1, x2, y2 = result["crop_box"]

    outside_crop = np.ones(
        original_array.shape[:2],
        dtype=bool,
    )

    outside_crop[y1:y2, x1:x2] = False

    if not np.array_equal(
        original_array[outside_crop],
        overlay_array[outside_crop],
    ):
        raise RuntimeError(
            "Overlay modifies pixels outside the facial crop."
        )

    if result["target_class"] != 1:
        raise RuntimeError(
            "Incorrect Score-CAM target class."
        )

    if not result["uniform_activation"]:
        if np.array_equal(
            original_array,
            overlay_array,
        ):
            raise RuntimeError(
                "Non-uniform activation produced no overlay."
            )


def main():
    print(
        "DeepTrace AI - Video Score-CAM Verification"
    )

    print("=" * 72)

    encoder = VideoSpatialEncoder()

    explainer = VideoScoreCAM(
        encoder,
        batch_size=16,
    )

    threshold = load_image_threshold(
        encoder
    )

    samples = load_samples()

    output_root = (
        REPORT_DIR / "scorecam_samples"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Device: {encoder.device}")
    print(f"Image Checkpoint Epoch: {encoder.checkpoint_epoch}")
    print(f"Frame Threshold: {threshold:.6f}")
    print("Score-CAM Target Class: Fake")
    print("Selected Frames Per Video: 3")
    print("Explanation Scope: Image Classifier")
    print("=" * 72)

    all_results = {}

    total_explanations = 0
    total_uniform_maps = 0
    total_explanation_time = 0.0

    start_time = time.perf_counter()

    for category, record in samples.items():
        if (
            record["encoder_checkpoint_sha256"]
            != encoder.checkpoint_hash
        ):
            raise RuntimeError(
                "Encoder checkpoint mismatch."
            )

        with np.load(
            ROOT / record["sequence_path"],
            allow_pickle=False,
        ) as sequence:
            frames = sequence["frames"]
            bounding_boxes = sequence["bounding_boxes"]
            crop_boxes = sequence["crop_boxes"]
            sequence_indices = sequence["frame_indices"]
            sequence_timestamps = sequence["timestamps"]

        with np.load(
            ROOT / record["path"],
            allow_pickle=False,
        ) as feature_data:
            scores = feature_data["frame_fake_scores"]
            indices = feature_data["frame_indices"]
            timestamps = feature_data["timestamps"]

        if not np.array_equal(
            indices,
            sequence_indices,
        ):
            raise RuntimeError(
                "Frame index metadata mismatch."
            )

        if not np.array_equal(
            timestamps,
            sequence_timestamps,
        ):
            raise RuntimeError(
                "Timestamp metadata mismatch."
            )

        if len(frames) != SEQUENCE_LENGTH:
            raise RuntimeError(
                "Invalid facial sequence length."
            )

        summary = summarize_frame_scores(
            scores,
            indices,
            timestamps,
            threshold,
            top_k=3,
        )

        category_dir = (
            output_root / category
        )

        category_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        print("=" * 72)
        print(f"Category: {category}")
        print(f"Sampled Frames: {len(frames)}")
        print(
            f"Above-Threshold Frames: "
            f"{summary['suspicious_frames']}"
        )

        explanations = explainer.explain(
            video_path=ROOT / record["video_path"],
            frames=frames,
            bounding_boxes=bounding_boxes,
            crop_boxes=crop_boxes,
            selected_frames=summary["selected_frames"],
            output_dir=category_dir,
        )

        if len(explanations) != 3:
            raise RuntimeError(
                "Unexpected explanation count."
            )

        for result in explanations:
            verify_artifacts(
                result,
                category_dir,
            )

            total_explanations += 1

            total_explanation_time += (
                result["processing_seconds"]
            )

            total_uniform_maps += int(
                result["uniform_activation"]
            )

            print(
                f"Rank {result['rank']} "
                f"| Frame {result['frame_index']} "
                f"| Time {result['timestamp_seconds']:.3f}s "
                f"| Score {result['fake_score']:.6f} "
                f"| Duration {result['processing_seconds']:.3f}s"
            )

            print(
                f"Activation Range: "
                f"{result['activation_min']:.6f} "
                f"to {result['activation_max']:.6f}"
            )

            print(
                f"Uniform Activation: "
                f"{result['uniform_activation']}"
            )

            print("Artifact Verification: PASSED")

        timeline_path = save_score_timeline(
            summary,
            category_dir / "score_timeline.png",
            title=f"{category} - Frame Score Timeline",
        )

        result = {
            "video_path": record["video_path"],
            "actual_label": int(record["label"]),
            "encoder_checkpoint_sha256": (
                encoder.checkpoint_hash
            ),
            "frame_scoring": summary,
            "explanations": explanations,
            "timeline": timeline_path.name,
        }

        with (
            category_dir / "explanation_report.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                indent=4,
                allow_nan=False,
            )

        all_results[category] = result

        print(f"{category} Score-CAM: PASSED")

    total_duration = (
        time.perf_counter() - start_time
    )

    average_duration = (
        total_explanation_time / total_explanations
    )

    report = {
        "verified_videos": len(all_results),
        "generated_explanations": total_explanations,
        "uniform_activation_maps": total_uniform_maps,
        "average_explanation_seconds": average_duration,
        "total_duration_seconds": total_duration,
        "categories": all_results,
    }

    report_path = (
        output_root / "verification_summary.json"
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

    print("=" * 72)
    print("Video Score-CAM Verification Summary")
    print("=" * 72)

    print(f"Verified Videos: {len(all_results)}")
    print(f"Generated Explanations: {total_explanations}")
    print(f"Uniform Activation Maps: {total_uniform_maps}")
    print(f"Average Explanation Duration: {average_duration:.3f}s")
    print(f"Total Duration: {total_duration:.3f}s")
    print(f"Output Directory: {output_root}")
    print(f"Verification Summary: {report_path}")

    print("Video Score-CAM Verification: PASSED")


if __name__ == "__main__":
    main()