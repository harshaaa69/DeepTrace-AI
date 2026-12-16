import csv
import json
import time

import numpy as np
import torch

from PIL import Image

from ml.image.config import (
    ROOT,
    VAL_MANIFEST,
    BEST_MODEL_PATH,
    REPORT_DIR,
    CLASS_NAMES,
)

from ml.image.model import create_model
from ml.image.transforms import get_eval_transforms

from ml.explainability.scorecam import (
    ImageScoreCAM,
)

from ml.utils.device import get_device


def load_samples():
    with VAL_MANIFEST.open(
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

    return selected


def create_comparison(image, heatmap, overlay):
    canvas = Image.new(
        "RGB",
        (224 * 3, 224),
        "white",
    )

    canvas.paste(
        image.convert("RGB").resize((224, 224)),
        (0, 0),
    )

    canvas.paste(
        heatmap.convert("RGB").resize((224, 224)),
        (224, 0),
    )

    canvas.paste(
        overlay.convert("RGB").resize((224, 224)),
        (448, 0),
    )

    return canvas


def main():
    print("DeepTrace AI - Score-CAM Verification")
    print("=" * 72)

    device = get_device()

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    with (
        REPORT_DIR / "threshold_config.json"
    ).open(
        "r",
        encoding="utf-8",
    ) as file:
        configuration = json.load(file)

    if (
        configuration["checkpoint_epoch"]
        != checkpoint["epoch"]
    ):
        raise RuntimeError(
            "Threshold and checkpoint mismatch."
        )

    threshold = float(
        configuration["optimal_threshold"]
    )

    model = create_model(
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    explainer = ImageScoreCAM(
        model=model,
        device=device,
        batch_size=16,
    )

    transform = get_eval_transforms()

    output_dir = (
        REPORT_DIR / "scorecam_samples"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    samples = load_samples()

    print(f"Device: {device}")
    print(f"Checkpoint Epoch: {checkpoint['epoch']}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Verification Samples: {len(samples)}")
    print("=" * 72)

    for category, record in samples.items():
        image_path = ROOT / record["path"]

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        transformed_image = transform(image)

        if not isinstance(
            transformed_image,
            torch.Tensor,
        ):
            raise TypeError(
                "Expected a PyTorch tensor after image transformation."
            )

        input_tensor = (
            transformed_image
            .unsqueeze(0)
            .to(device)
        )

        with torch.inference_mode():
            score = float(
                torch.sigmoid(
                    model(input_tensor)
                ).item()
            )

        prediction = int(
            score >= threshold
        )

        actual_label = int(
            record["label"]
        )

        print(f"\nCategory: {category}")
        print(f"Actual Label: {CLASS_NAMES[actual_label]}")
        print(f"Prediction: {CLASS_NAMES[prediction]}")
        print(f"Fake Score: {score:.6f}")

        start_time = time.perf_counter()

        result = explainer.generate(
            image=image,
            target_class=prediction,
        )

        if device.type == "mps":
            torch.mps.synchronize()

        elif device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start_time
        )

        activation_map = result[
            "activation_map"
        ]

        assert activation_map.shape == (
            224, 224
        )

        assert np.isfinite(
            activation_map
        ).all()

        assert activation_map.min() >= 0.0
        assert activation_map.max() <= 1.0

        if np.ptp(activation_map) <= 1e-8:
            print(
                "Warning: Activation map is uniform."
            )

        heatmap = result["heatmap"]
        overlay = result["overlay"]

        category_dir = (
            output_dir / category
        )

        category_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        image.save(
            category_dir / "original.png"
        )

        heatmap.save(
            category_dir / "heatmap.png"
        )

        overlay.save(
            category_dir / "overlay.png"
        )

        comparison = create_comparison(
            image,
            heatmap,
            overlay,
        )

        comparison.save(
            category_dir / "comparison.png"
        )

        print(
            f"Activation Range: "
            f"{activation_map.min():.4f} - "
            f"{activation_map.max():.4f}"
        )

        print(
            f"Score-CAM Duration: "
            f"{elapsed:.2f}s"
        )

        print("Heatmap Generation: PASSED")

    print("=" * 72)
    print(f"Generated Samples: {len(samples)}")
    print(f"Output Directory: {output_dir}")
    print("Score-CAM Verification: PASSED")


if __name__ == "__main__":
    main()