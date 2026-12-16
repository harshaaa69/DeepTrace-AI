import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

MANIFESTS = ROOT / "datasets" / "manifests"
OUTPUT = ROOT / "reports"

SPLITS = ["train", "val", "test"]

CATEGORIES = [
    "Original",
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]

IMAGE_SIZE = (224, 224)
SEED = 42


def load_manifest(split):
    path = MANIFESTS / f"image_{split}.csv"

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def verify_images(records, split):
    errors = []
    hashes = set()
    paths = set()
    sources = set()

    for record in tqdm(
        records,
        desc=f"Verifying {split.upper()}",
    ):
        path = ROOT / record["path"]

        if record["path"] in paths:
            errors.append(f"Duplicate path: {path}")

        paths.add(record["path"])

        sources.update(
            record["source_ids"].split("|")
        )

        if record["split"] != split:
            errors.append(
                f"Incorrect split: {path}"
            )

        expected_label = (
            0
            if record["category"] == "Original"
            else 1
        )

        if int(record["label"]) != expected_label:
            errors.append(
                f"Incorrect label: {path}"
            )

        try:
            with Image.open(path) as image:
                image.load()

                if image.size != IMAGE_SIZE:
                    errors.append(
                        f"Invalid dimensions: {path}"
                    )

                if image.mode != "RGB":
                    errors.append(
                        f"Invalid color mode: {path}"
                    )

                digest = hashlib.sha256(
                    image.convert("RGB").tobytes()
                ).hexdigest()

                hashes.add(digest)

        except Exception as error:
            errors.append(
                f"{path}: {error}"
            )

    return errors, hashes, sources


def create_sample_preview(records):
    rng = random.Random(SEED)

    cell_width = 244
    cell_height = 255

    columns = 5
    rows = len(CATEGORIES)

    canvas = Image.new(
        "RGB",
        (
            columns * cell_width,
            rows * cell_height,
        ),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    for row_index, category in enumerate(
        CATEGORIES
    ):
        candidates = [
            record
            for record in records
            if record["category"] == category
        ]

        selected = rng.sample(
            candidates,
            min(columns, len(candidates)),
        )

        for col_index, record in enumerate(
            selected
        ):
            path = ROOT / record["path"]

            with Image.open(path) as image:
                sample = image.convert("RGB")

            x = col_index * cell_width + 10
            y = row_index * cell_height + 10

            canvas.paste(sample, (x, y))

            draw.text(
                (x, y + 228),
                category,
                fill="black",
            )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    preview_path = (
        OUTPUT / "image_dataset_preview.jpg"
    )

    canvas.save(
        preview_path,
        quality=95,
    )

    return preview_path


def main():
    print("DeepTrace AI - Image Dataset Verification")
    print("=" * 60)

    all_errors = []
    hash_sets = {}
    source_sets = {}

    total_images = 0

    for split in SPLITS:
        records = load_manifest(split)

        errors, hashes, sources = verify_images(
            records,
            split,
        )

        labels = Counter(
            int(record["label"])
            for record in records
        )

        hash_sets[split] = hashes
        source_sets[split] = sources

        all_errors.extend(errors)
        total_images += len(records)

        print("-" * 60)
        print(f"Split: {split.upper()}")
        print(f"Total Images: {len(records)}")
        print(f"Real Images: {labels[0]}")
        print(f"Fake Images: {labels[1]}")
        print(f"Unique Image Hashes: {len(hashes)}")
        print(f"Verification Errors: {len(errors)}")

    print("=" * 60)

    pairs = [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]

    for first, second in pairs:
        source_overlap = (
            source_sets[first]
            & source_sets[second]
        )

        hash_overlap = (
            hash_sets[first]
            & hash_sets[second]
        )

        print(
            f"{first.upper()} / "
            f"{second.upper()} Source Overlap: "
            f"{len(source_overlap)}"
        )

        print(
            f"{first.upper()} / "
            f"{second.upper()} Image Hash Overlap: "
            f"{len(hash_overlap)}"
        )

        if source_overlap:
            all_errors.append(
                f"Source leakage: {first}/{second}"
            )

        if hash_overlap:
            all_errors.append(
                f"Exact image overlap: "
                f"{first}/{second}"
            )

    print("=" * 60)
    print(f"Total Images: {total_images}")
    print(f"Total Verification Errors: {len(all_errors)}")

    if all_errors:
        for error in all_errors[:20]:
            print(error)

        print("Image Dataset Verification: FAILED")
        raise SystemExit(1)

    preview = create_sample_preview(
        load_manifest("train")
    )

    print(
        f"Sample Preview: "
        f"{preview.relative_to(ROOT)}"
    )

    print("Image Dataset Verification: PASSED")


if __name__ == "__main__":
    main()