from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "raw" / "faceforensics"

CATEGORIES = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]


def main():
    original_path = (
        DATASET
        / "original_sequences"
        / "youtube"
        / "c23"
        / "videos"
    )

    original_files = sorted(original_path.glob("*.mp4"))
    original_ids = {file.stem for file in original_files}

    print("DeepTrace AI - FaceForensics++ Verification")
    print("=" * 60)
    print(f"Original Videos: {len(original_files)}")
    print(f"Unique Original IDs: {len(original_ids)}")
    print("-" * 60)

    total_fake = 0
    total_matched = 0
    total_unmatched = 0

    for category in CATEGORIES:
        category_path = (
            DATASET
            / "manipulated_sequences"
            / category
            / "c23"
            / "videos"
        )

        video_files = sorted(category_path.glob("*.mp4"))

        matched = 0
        unmatched = 0
        missing_ids = set()

        for video in video_files:
            source_ids = video.stem.split("_")

            if (
                len(source_ids) == 2
                and all(
                    source_id in original_ids
                    for source_id in source_ids
                )
            ):
                matched += 1
            else:
                unmatched += 1
                missing_ids.update(
                    source_id
                    for source_id in source_ids
                    if source_id not in original_ids
                )

        total_fake += len(video_files)
        total_matched += matched
        total_unmatched += unmatched

        print(f"Category: {category}")
        print(f"Total Videos: {len(video_files)}")
        print(f"Matched Videos: {matched}")
        print(f"Unmatched Videos: {unmatched}")
        print(f"Missing Source IDs: {len(missing_ids)}")
        print("-" * 60)

    print(f"Total Real Videos: {len(original_files)}")
    print(f"Total Fake Videos: {total_fake}")
    print(f"Total Videos: {len(original_files) + total_fake}")
    print(f"Matched Fake Videos: {total_matched}")
    print(f"Unmatched Fake Videos: {total_unmatched}")

    if total_unmatched == 0 and total_fake > 0:
        print("Source Consistency Verification: PASSED")
    else:
        print("Source Consistency Verification: REVIEW REQUIRED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()