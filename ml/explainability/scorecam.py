from typing import Any

import numpy as np
import torch

from torch import nn
from PIL import Image

from pytorch_grad_cam import ScoreCAM

from pytorch_grad_cam.utils.model_targets import (
    ClassifierOutputTarget,
)

from pytorch_grad_cam.utils.image import (
    show_cam_on_image,
)

from ml.image.transforms import get_eval_transforms


class BinaryScoreCAMWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()

        self.model = model

    def forward(self, images):
        logits = self.model(images)

        return torch.stack(
            [-logits / 2, logits / 2],
            dim=1,
        )


class ImageScoreCAM:
    def __init__(self, model, device, batch_size=16):
        self.model = model
        self.device = device
        self.batch_size = batch_size

        self.model.eval()

        self.wrapper = BinaryScoreCAMWrapper(
            self.model
        ).to(self.device)

        self.wrapper.eval()

        self.target_layers = [
            self.model.get_target_layer()
        ]

        self.transform = get_eval_transforms()

    def generate(self, image, target_class):
        if target_class not in (0, 1):
            raise ValueError(
                "Target class must be 0 or 1."
            )

        image = image.convert("RGB")
        image = image.resize((224, 224))

        input_tensor = (
            self.transform(image)
            .unsqueeze(0)
            .to(self.device)
        )

        targets = [
            ClassifierOutputTarget(
                target_class
            )
        ]

        cam_instance: Any = ScoreCAM(
            model=self.wrapper,
            target_layers=self.target_layers,
        )

        with cam_instance as cam:
            cam.batch_size = self.batch_size

            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=targets,
            )[0]

        grayscale_cam = np.asarray(
            grayscale_cam,
            dtype=np.float32,
        )

        if not np.isfinite(grayscale_cam).all():
            raise RuntimeError(
                "Score-CAM produced invalid values."
            )

        grayscale_cam = np.clip(
            grayscale_cam,
            0.0,
            1.0,
        )

        image_array = (
            np.asarray(
                image,
                dtype=np.float32,
            ) / 255.0
        )

        overlay = show_cam_on_image(
            image_array,
            grayscale_cam,
            use_rgb=True,
            image_weight=0.5,
        )

        heatmap = Image.fromarray(
            np.uint8(
                grayscale_cam * 255
            )
        )

        overlay_image = Image.fromarray(
            overlay
        )

        return {
            "heatmap": heatmap,
            "overlay": overlay_image,
            "activation_map": grayscale_cam,
            "target_class": target_class,
        }