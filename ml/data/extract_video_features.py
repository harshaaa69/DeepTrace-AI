import argparse
import csv
import time
from collections import Counter

import numpy as np

from tqdm import tqdm

from ml.video.config import (
    ROOT,
    MANIFEST_DIR,
    SEQUENCE_MANIFESTS,
    FEATURE_DIR,
    SEQUENCE_LENGTH,
    FEATURE_DIM,
)

from ml.video.spatial_encoder import (
    VideoSpatialEncoder,
)


SPLITS = ("train", "val", "test")


def load_manifest(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(
            csv.DictReader(file)
        )


def select_smoke_samples(records):
    selected = {}

    for record in records:
        category = record["category"]

        if category not in selected:
            selected[category] = record

    return list(
        selected.values()
    )


def save_feature_file(path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        ".tmp"
    )

    with temporary_path.open("wb") as file:
        np.savez(
            file,
            **data,
        )

    temporary_path.replace(path)


def save_manifest(path, records):
    if not records:
        raise RuntimeError(
            "Cannot save an empty feature manifest."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                records[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(records)

    temporary_path.replace(path)


def process_sequence(
    record,
    encoder,
    batch_size,
):
    sequence_path = ROOT / record["path"]

    with np.load(
        sequence_path,
        allow_pickle=False,
    ) as sequence:
        frames = sequence["frames"]

        if len(frames) != SEQUENCE_LENGTH:
            raise RuntimeError(
                "Unexpected sequence length."
            )

        encoded = encoder.encode(
            frames,
            batch_size=batch_size,
        )

        data = {
            "features": encoded["features"],
            "frame_fake_scores": encoded[
                "frame_fake_scores"
            ],
            "frame_indices": sequence[
                "frame_indices"
            ],
            "timestamps": sequence[
                "timestamps"
            ],
            "bounding_boxes": sequence[
                "bounding_boxes"
            ],
            "crop_boxes": sequence[
                "crop_boxes"
            ],
            "detection_scores": sequence[
                "detection_scores"
            ],
            "fps": sequence["fps"],
            "total_video_frames": sequence[
                "total_video_frames"
            ],
            "duration_seconds": sequence[
                "duration_seconds"
            ],
            "encoder_checkpoint_epoch": np.asarray(
                encoder.checkpoint_epoch,
                dtype=np.int64,
            ),
            "encoder_checkpoint_sha256": np.asarray(
                encoder.checkpoint_hash
            ),
        }

    return data


def process_split(
    split,
    encoder,
    batch_size,
    smoke,
):
    records = load_manifest(
        SEQUENCE_MANIFESTS[split]
    )

    if smoke:
        records = select_smoke_samples(
            records
        )

    results = []
    failures = []

    category_counts = Counter()

    start_time = time.perf_counter()

    for record in tqdm(
        records,
        desc=f"Encoding {split.upper()}",
    ):
        try:
            if record["split"] != split:
                raise RuntimeError(
                    "Sequence manifest split mismatch."
                )

            data = process_sequence(
                record,
                encoder,
                batch_size,
            )

            category = record["category"]

            features = data["features"]

            if features.shape != (
                SEQUENCE_LENGTH,
                FEATURE_DIM,
            ):
                raise RuntimeError(
                    "Invalid feature sequence dimensions."
                )

            if smoke:
                print(
                    f"\nCategory: {category} | "
                    f"Features: {features.shape} | "
                    f"Frame Scores: "
                    f"{data['frame_fake_scores'].shape}"
                )

            else:
                output_path = (
                    FEATURE_DIR
                    / split
                    / category
                    / f"{(ROOT / record['video_path']).stem}.npz"
                )

                save_feature_file(
                    output_path,
                    data,
                )

                output_record = {
                    **record,
                    "path": output_path.relative_to(
                        ROOT
                    ).as_posix(),
                    "sequence_path": record["path"],
                    "feature_dim": FEATURE_DIM,
                    "encoder_checkpoint_epoch": (
                        encoder.checkpoint_epoch
                    ),
                    "encoder_checkpoint_sha256": (
                        encoder.checkpoint_hash
                    ),
                }

                results.append(
                    output_record
                )

            category_counts[category] += 1

        except (
            RuntimeError,
            ValueError,
            TypeError,
            OSError,
            KeyError,
        ) as error:
            failures.append(
                {
                    "video": record["video_path"],
                    "reason": str(error),
                }
            )

    elapsed = (
        time.perf_counter() - start_time
    )

    successful = (
        len(records) - len(failures)
    )

    print("-" * 72)
    print(f"Split: {split.upper()}")
    print(f"Input Sequences: {len(records)}")
    print(f"Successful Sequences: {successful}")
    print(f"Failed Sequences: {len(failures)}")
    print(
        f"Total Feature Vectors: "
        f"{successful * SEQUENCE_LENGTH}"
    )
    print(
        f"Category Distribution: "
        f"{dict(category_counts)}"
    )
    print(f"Duration: {elapsed:.2f}s")

    for failure in failures:
        print(
            f"FAILED: {failure['video']} "
            f"| {failure['reason']}"
        )

    if not smoke and not failures:
        manifest_path = (
            MANIFEST_DIR
            / f"video_features_{split}.csv"
        )

        save_manifest(
            manifest_path,
            results,
        )

        print(
            f"Feature Manifest: "
            f"{manifest_path.name}"
        )

    return successful, len(failures)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error(
            "Batch size must be positive."
        )

    print(
        "DeepTrace AI - Video Spatial Feature Extraction"
    )
    print("=" * 72)

    encoder = VideoSpatialEncoder()

    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Extraction'}"
    )
    print(f"Device: {encoder.device}")
    print("Spatial Encoder: EfficientNet-B0")
    print(
        f"Checkpoint Epoch: "
        f"{encoder.checkpoint_epoch}"
    )
    print("Encoder Weights: Frozen")
    print(f"Sequence Length: {SEQUENCE_LENGTH}")
    print(f"Feature Dimension: {FEATURE_DIM}")
    print(f"Batch Size: {args.batch_size}")
    print("=" * 72)

    start_time = time.perf_counter()

    total_successful = 0
    total_failed = 0

    splits = (
        ("train",)
        if args.smoke
        else SPLITS
    )

    for split in splits:
        successful, failed = process_split(
            split,
            encoder,
            args.batch_size,
            args.smoke,
        )

        total_successful += successful
        total_failed += failed

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 72)
    print("Spatial Feature Extraction Summary")
    print("=" * 72)

    print(
        f"Successful Video Sequences: "
        f"{total_successful}"
    )
    print(
        f"Failed Video Sequences: "
        f"{total_failed}"
    )
    print(
        f"Total Feature Vectors: "
        f"{total_successful * SEQUENCE_LENGTH}"
    )
    print(
        f"Feature Sequence Shape: "
        f"({SEQUENCE_LENGTH}, {FEATURE_DIM})"
    )
    print(
        f"Total Duration: "
        f"{elapsed:.2f}s"
    )

    if args.smoke:
        print(
            "Smoke Test: No output files written."
        )

    else:
        print(
            f"Output Directory: {FEATURE_DIR}"
        )

    if total_failed > 0:
        raise SystemExit(
            "Spatial Feature Extraction: FAILED"
        )

    print(
        "Spatial Feature Extraction: PASSED"
    )


if __name__ == "__main__":
    main()