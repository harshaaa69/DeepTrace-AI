import argparse
import csv
import json
import time

from collections import defaultdict

import librosa
import numpy as np
import soundfile as sf

from tqdm import tqdm

from ml.audio.config import (
    ROOT,
    AUDIO_MANIFESTS,
    REPORT_DIR,
    SAMPLE_RATE,
    SEED,
)


OUTPUT_DIR = REPORT_DIR / "v2" / "diagnostics"

SILENCE_THRESHOLD_DB = -40.0

FEATURE_NAMES = [
    "duration_seconds",
    "rms_amplitude",
    "peak_amplitude",
    "leading_silence_seconds",
    "trailing_silence_seconds",
    "silence_ratio",
    "zero_crossing_rate",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "spectral_flatness",
]


def load_manifest(split):
    if split not in ("train", "dev"):
        raise ValueError(
            "Only training and development data are permitted."
        )

    with AUDIO_MANIFESTS[split].open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def select_smoke_samples(records):
    grouped = defaultdict(list)

    for record in records:
        grouped[record["attack_id"]].append(record)

    generator = np.random.default_rng(SEED)

    selected = []

    for category in sorted(grouped):
        candidates = grouped[category]

        indices = generator.choice(
            len(candidates),
            size=min(5, len(candidates)),
            replace=False,
        )

        selected.extend(
            candidates[int(index)]
            for index in indices
        )

    return selected


def calculate_silence_features(waveform):
    frame_length = 400
    hop_length = 160

    rms = librosa.feature.rms(
        y=waveform,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
        pad_mode="constant",
    )[0]

    peak_rms = float(rms.max())

    if peak_rms <= 0:
        raise ValueError(
            "Completely silent waveform."
        )

    threshold = peak_rms * (
        10 ** (SILENCE_THRESHOLD_DB / 20)
    )

    active = rms > threshold

    active_indices = np.flatnonzero(active)

    if active_indices.size == 0:
        raise RuntimeError(
            "No active audio frames detected."
        )

    duration = len(waveform) / SAMPLE_RATE

    leading_silence = min(
        duration,
        int(active_indices[0])
        * hop_length
        / SAMPLE_RATE,
    )

    last_active_time = (
        int(active_indices[-1])
        * hop_length
        / SAMPLE_RATE
    )

    trailing_silence = max(
        0.0,
        duration - last_active_time - hop_length / SAMPLE_RATE,
    )

    silence_ratio = float(
        np.mean(~active)
    )

    return (
        leading_silence,
        trailing_silence,
        silence_ratio,
    )


def extract_acoustic_features(record):
    path = ROOT / record["path"]

    waveform, sample_rate = sf.read(
        path,
        dtype="float32",
        always_2d=True,
    )

    if sample_rate != SAMPLE_RATE:
        raise RuntimeError(
            "Unexpected sampling rate."
        )

    if waveform.shape[1] != 1:
        raise RuntimeError(
            "Expected mono audio."
        )

    waveform = np.ascontiguousarray(
        waveform[:, 0],
        dtype=np.float32,
    )

    if waveform.size == 0:
        raise ValueError(
            "Empty audio waveform."
        )

    if not np.isfinite(waveform).all():
        raise ValueError(
            "Non-finite audio waveform."
        )

    if len(waveform) != int(record["num_samples"]):
        raise RuntimeError(
            "Recording length mismatch."
        )

    if not np.any(waveform):
        raise ValueError(
            "Completely silent audio."
        )

    (
        leading_silence,
        trailing_silence,
        silence_ratio,
    ) = calculate_silence_features(waveform)

    magnitude = np.abs(
        librosa.stft(
            waveform,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window="hann",
            center=True,
            pad_mode="constant",
        )
    )

    active_frames = np.max(
        magnitude,
        axis=0,
    ) > 1e-8

    if not np.any(active_frames):
        raise RuntimeError(
            "No valid spectral frames."
        )

    centroid = librosa.feature.spectral_centroid(
        S=magnitude,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
    )

    bandwidth = librosa.feature.spectral_bandwidth(
        S=magnitude,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
        centroid=centroid,
    )

    rolloff = librosa.feature.spectral_rolloff(
        S=magnitude,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
        roll_percent=0.85,
    )

    flatness = librosa.feature.spectral_flatness(
        S=magnitude,
        power=2.0,
    )

    zero_crossing_rate = (
        librosa.feature.zero_crossing_rate(
            waveform,
            frame_length=400,
            hop_length=160,
        )
    )

    features = {
        "duration_seconds": (
            len(waveform) / SAMPLE_RATE
        ),
        "rms_amplitude": float(
            np.sqrt(
                np.mean(
                    np.square(
                        waveform,
                        dtype=np.float64,
                    )
                )
            )
        ),
        "peak_amplitude": float(
            np.max(np.abs(waveform))
        ),
        "leading_silence_seconds": leading_silence,
        "trailing_silence_seconds": trailing_silence,
        "silence_ratio": silence_ratio,
        "zero_crossing_rate": float(
            zero_crossing_rate.mean()
        ),
        "spectral_centroid": float(
            centroid[:, active_frames].mean()
        ),
        "spectral_bandwidth": float(
            bandwidth[:, active_frames].mean()
        ),
        "spectral_rolloff": float(
            rolloff[:, active_frames].mean()
        ),
        "spectral_flatness": float(
            flatness[:, active_frames].mean()
        ),
    }

    if not np.isfinite(
        list(features.values())
    ).all():
        raise RuntimeError(
            "Non-finite acoustic features."
        )

    return {
        "audio_id": record["audio_id"],
        "speaker_id": record["speaker_id"],
        "attack_id": record["attack_id"],
        "label": int(record["label"]),
        "class_name": record["class_name"],
        "split": record["split"],
        **features,
    }


def summarize_group(records):
    summary = {
        "recordings": len(records),
        "features": {},
    }

    for name in FEATURE_NAMES:
        values = np.asarray(
            [
                record[name]
                for record in records
            ],
            dtype=np.float64,
        )

        summary["features"][name] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "standard_deviation": float(values.std()),
            "percentile_25": float(
                np.percentile(values, 25)
            ),
            "percentile_75": float(
                np.percentile(values, 75)
            ),
        }

    return summary


def summarize_split(records):
    grouped = defaultdict(list)

    for record in records:
        grouped[record["class_name"]].append(record)

        if record["label"] == 1:
            grouped[record["attack_id"]].append(record)

    return {
        name: summarize_group(group)
        for name, group in sorted(grouped.items())
    }


def print_class_comparison(summary):
    bonafide = summary["bonafide"]
    spoof = summary["spoof"]

    print("-" * 86)

    print(
        f"{'Feature':<34}"
        f"{'Bonafide Mean':>24}"
        f"{'Spoof Mean':>24}"
    )

    print("-" * 86)

    for name in FEATURE_NAMES:
        real_mean = bonafide["features"][name]["mean"]
        fake_mean = spoof["features"][name]["mean"]

        print(
            f"{name:<34}"
            f"{real_mean:>24.6f}"
            f"{fake_mean:>24.6f}"
        )

    print("-" * 86)


def save_features(split, records):
    path = (
        OUTPUT_DIR / f"acoustic_features_{split}.csv"
    )

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)

    temporary_path.replace(path)

    return path


def analyze_split(split, smoke):
    records = load_manifest(split)

    if smoke:
        records = select_smoke_samples(records)

    start_time = time.perf_counter()

    features = []

    for record in tqdm(
        records,
        desc=f"Analyzing {split.upper()} Audio",
    ):
        result = extract_acoustic_features(record)

        features.append(result)

    summary = summarize_split(features)

    elapsed = time.perf_counter() - start_time

    print("=" * 86)
    print(f"Partition: {split.upper()}")
    print(f"Processed Recordings: {len(features)}")
    print(f"Acoustic Features: {len(FEATURE_NAMES)}")

    print_class_comparison(summary)

    print(f"Processing Duration: {elapsed:.3f}s")

    if not smoke:
        output_path = save_features(
            split,
            features,
        )

        print(f"Feature Report: {output_path}")

    return {
        "recordings": len(features),
        "processing_seconds": elapsed,
        "statistics": summary,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    print("DeepTrace AI - Audio V2 Dataset Investigation")
    print("=" * 86)
    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Analysis'}"
    )
    print("Dataset: ASVspoof 2019 LA")
    print("Partitions: Training and Development")
    print("Evaluation Partition: Excluded")
    print(f"Silence Threshold: {SILENCE_THRESHOLD_DB} dB")
    print("Artificial Zero Padding: Not Applied")
    print("=" * 86)

    start_time = time.perf_counter()

    if not args.smoke:
        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

    results = {}

    for split in ("train", "dev"):
        results[split] = analyze_split(
            split,
            args.smoke,
        )

    elapsed = time.perf_counter() - start_time

    total_recordings = sum(
        result["recordings"]
        for result in results.values()
    )

    report = {
        "dataset": "ASVspoof 2019 LA",
        "mode": "smoke" if args.smoke else "full",
        "evaluation_partition_used": False,
        "silence_threshold_db": SILENCE_THRESHOLD_DB,
        "feature_names": FEATURE_NAMES,
        "total_recordings": total_recordings,
        "processing_seconds": elapsed,
        "splits": results,
    }

    print("=" * 86)
    print("Audio Dataset Investigation Summary")
    print("=" * 86)
    print(f"Total Recordings: {total_recordings}")
    print(f"Features Per Recording: {len(FEATURE_NAMES)}")
    print(f"Total Processing Duration: {elapsed:.3f}s")
    print("Evaluation Partition Used: False")

    if not args.smoke:
        report_path = (
            OUTPUT_DIR / "dataset_diagnostics.json"
        )

        temporary_path = report_path.with_suffix(".tmp")

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False,
            )

        temporary_path.replace(report_path)

        print(f"Diagnostic Report: {report_path}")

    else:
        print("Smoke Test: No reports written.")

    print("Audio Dataset Investigation: COMPLETED")


if __name__ == "__main__":
    main()