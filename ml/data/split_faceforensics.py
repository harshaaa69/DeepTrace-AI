import csv
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "datasets" / "raw" / "faceforensics"
MANIFESTS = ROOT / "datasets" / "manifests"

CATEGORIES = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def collect_records():
    records = []

    original_dir = (
        DATASET
        / "original_sequences"
        / "youtube"
        / "c23"
        / "videos"
    )

    originals = sorted(original_dir.glob("*.mp4"))

    if not originals:
        raise RuntimeError("No original videos found.")

    original_ids = {path.stem for path in originals}

    for path in originals:
        records.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "label": 0,
                "category": "Original",
                "source_ids": [path.stem],
            }
        )

    for category in CATEGORIES:
        directory = (
            DATASET
            / "manipulated_sequences"
            / category
            / "c23"
            / "videos"
        )

        videos = sorted(directory.glob("*.mp4"))

        if not videos:
            raise RuntimeError(
                f"No videos found for {category}"
            )

        for path in videos:
            source_ids = path.stem.split("_")

            if (
                len(source_ids) != 2
                or not set(source_ids).issubset(original_ids)
            ):
                raise RuntimeError(
                    f"Invalid source IDs: {path.name}"
                )

            records.append(
                {
                    "path": path.relative_to(ROOT).as_posix(),
                    "label": 1,
                    "category": category,
                    "source_ids": source_ids,
                }
            )

    return records, original_ids


def build_source_groups(records, original_ids):
    parent = {
        source_id: source_id
        for source_id in original_ids
    }

    def find(source_id):
        while parent[source_id] != source_id:
            parent[source_id] = parent[parent[source_id]]
            source_id = parent[source_id]

        return source_id

    def union(first, second):
        first_root = find(first)
        second_root = find(second)

        if first_root != second_root:
            smaller = min(first_root, second_root)
            larger = max(first_root, second_root)
            parent[larger] = smaller

    for record in records:
        source_ids = record["source_ids"]

        if len(source_ids) == 2:
            union(source_ids[0], source_ids[1])

    groups = defaultdict(list)

    for record in records:
        group_id = find(record["source_ids"][0])

        record["group_id"] = group_id

        groups[group_id].append(record)

    return groups


def split_groups(groups):
    group_ids = sorted(groups)
    random.Random(SEED).shuffle(group_ids)

    total_groups = len(group_ids)

    train_end = int(total_groups * TRAIN_RATIO)

    val_end = train_end + int(
        total_groups * VAL_RATIO
    )

    assignments = {
        "train": group_ids[:train_end],
        "val": group_ids[train_end:val_end],
        "test": group_ids[val_end:],
    }

    splits = {}

    for split_name, ids in assignments.items():
        splits[split_name] = [
            record
            for group_id in ids
            for record in groups[group_id]
        ]

    return splits


def verify_splits(splits):
    source_sets = {}

    for split_name, records in splits.items():
        if not records:
            raise RuntimeError(
                f"Empty dataset split: {split_name}"
            )

        labels = {record["label"] for record in records}

        if labels != {0, 1}:
            raise RuntimeError(
                f"Missing class in {split_name}"
            )

        source_sets[split_name] = {
            source_id
            for record in records
            for source_id in record["source_ids"]
        }

    train_val = (
        source_sets["train"] & source_sets["val"]
    )

    train_test = (
        source_sets["train"] & source_sets["test"]
    )

    val_test = (
        source_sets["val"] & source_sets["test"]
    )

    if train_val or train_test or val_test:
        raise RuntimeError("Source leakage detected.")

    print("Source ID Overlap: 0")
    print("Dataset Split Verification: PASSED")


def save_manifests(splits):
    MANIFESTS.mkdir(parents=True, exist_ok=True)

    fields = [
        "path",
        "label",
        "category",
        "source_ids",
        "group_id",
        "split",
    ]

    for split_name, records in splits.items():
        output = MANIFESTS / f"faceforensics_{split_name}.csv"

        with output.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fields,
            )

            writer.writeheader()

            for record in records:
                writer.writerow(
                    {
                        **record,
                        "source_ids": "|".join(
                            record["source_ids"]
                        ),
                        "split": split_name,
                    }
                )

        print(
            f"Manifest: {output.relative_to(ROOT)}"
        )


def main():
    print("DeepTrace AI - FaceForensics++ Dataset Splitting")
    print("=" * 60)

    records, original_ids = collect_records()

    groups = build_source_groups(
        records,
        original_ids,
    )

    splits = split_groups(groups)

    print(f"Total Videos: {len(records)}")
    print(f"Original Source IDs: {len(original_ids)}")
    print(f"Independent Source Groups: {len(groups)}")

    for split_name, split_records in splits.items():
        counts = Counter(
            record["label"]
            for record in split_records
        )

        categories = Counter(
            record["category"]
            for record in split_records
        )

        print("-" * 60)
        print(f"Split: {split_name.upper()}")
        print(f"Total Videos: {len(split_records)}")
        print(f"Real Videos: {counts[0]}")
        print(f"Fake Videos: {counts[1]}")

        for category, count in sorted(
            categories.items()
        ):
            print(f"{category}: {count}")

    print("=" * 60)

    verify_splits(splits)
    save_manifests(splits)

    print("Dataset Splitting: COMPLETED")


if __name__ == "__main__":
    main()