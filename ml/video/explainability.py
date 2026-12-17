import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from PIL import Image, ImageDraw

from ml.explainability.scorecam import ImageScoreCAM


class VideoScoreCAM:
    def __init__(self, encoder, batch_size=16):
        self.encoder = encoder

        self.explainer = ImageScoreCAM(
            model=encoder.model,
            device=encoder.device,
            batch_size=batch_size,
        )

    def read_original_frame(self, capture, frame_index):
        success = capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index),
        )

        if not success:
            raise RuntimeError(
                f"Unable to seek frame {frame_index}."
            )

        success, frame = capture.read()

        if not success or frame is None:
            raise RuntimeError(
                f"Unable to decode frame {frame_index}."
            )

        return Image.fromarray(
            cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )
        )

    def validate_crop_box(self, crop_box, width, height):
        x1, y1, x2, y2 = (
            int(value)
            for value in crop_box
        )

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            raise ValueError(
                "Invalid facial crop coordinates."
            )

        return x1, y1, x2, y2

    def map_activation(
        self,
        original,
        activation_map,
        crop_box,
    ):
        width, height = original.size

        x1, y1, x2, y2 = self.validate_crop_box(
            crop_box,
            width,
            height,
        )

        activation_map = np.asarray(
            activation_map,
            dtype=np.float32,
        )

        if activation_map.ndim != 2:
            raise ValueError(
                "Invalid activation map dimensions."
            )

        if not np.isfinite(activation_map).all():
            raise ValueError(
                "Non-finite activation map."
            )

        resized = cv2.resize(
            activation_map,
            (x2 - x1, y2 - y1),
            interpolation=cv2.INTER_LINEAR,
        )

        full_activation = np.zeros(
            (height, width),
            dtype=np.float32,
        )

        full_activation[y1:y2, x1:x2] = np.clip(
            resized,
            0.0,
            1.0,
        )

        return full_activation

    def create_full_overlay(
        self,
        original,
        activation_map,
    ):
        original_array = np.asarray(
            original,
            dtype=np.float32,
        )

        heatmap_uint8 = np.asarray(
            np.clip(
                activation_map * 255,
                0,
                255,
            ),
            dtype=np.uint8,
        )

        colored_heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET,
        )

        colored_heatmap = cv2.cvtColor(
            colored_heatmap,
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32)

        alpha = (
            activation_map[..., None] * 0.6
        )

        blended = (
            original_array * (1.0 - alpha)
            + colored_heatmap * alpha
        )

        return Image.fromarray(
            np.asarray(
                np.clip(blended, 0, 255),
                dtype=np.uint8,
            )
        )

    def annotate_frame(
        self,
        original,
        bounding_box,
        frame_record,
    ):
        annotated = original.copy()

        draw = ImageDraw.Draw(annotated)

        box = self.validate_crop_box(
            bounding_box,
            *annotated.size,
        )

        color = (
            "#DC2626"
            if frame_record["above_threshold"]
            else "#16A34A"
        )

        draw.rectangle(
            box,
            outline=color,
            width=3,
        )

        label = (
            f"Frame {frame_record['frame_index']} | "
            f"Fake score: {frame_record['fake_score']:.2%}"
        )

        text_box = draw.textbbox(
            (0, 0),
            label,
        )

        text_width = (
            text_box[2] - text_box[0]
        )

        text_height = (
            text_box[3] - text_box[1]
        )

        x = max(
            0,
            min(
                box[0],
                annotated.width - text_width - 12,
            ),
        )

        y = max(
            0,
            box[1] - text_height - 16,
        )

        draw.rectangle(
            (
                x,
                y,
                x + text_width + 12,
                y + text_height + 12,
            ),
            fill="#111827",
        )

        draw.text(
            (
                x + 6,
                y + 6 - text_box[1],
            ),
            label,
            fill="white",
        )

        return annotated

    def create_comparison(
        self,
        original,
        face,
        heatmap,
        face_overlay,
        full_overlay,
        annotated,
        frame_record,
        output_path,
    ):
        images = [
            ("Original Frame", original),
            ("Detected Face", face),
            ("Score-CAM Heatmap", heatmap),
            ("Face Overlay", face_overlay),
            ("Full Frame Overlay", full_overlay),
            ("Annotated Frame", annotated),
        ]

        figure, axes = plt.subplots(
            2,
            3,
            figsize=(15, 9),
        )

        for axis, (title, image) in zip(
            axes.ravel(),
            images,
        ):
            axis.imshow(image)
            axis.set_title(title)
            axis.axis("off")

        figure.suptitle(
            f"Frame {frame_record['frame_index']} | "
            f"Time {frame_record['timestamp_seconds']:.3f}s | "
            f"Fake Score {frame_record['fake_score']:.4f}",
            fontsize=15,
        )

        figure.tight_layout(
            rect=(0, 0.03, 1, 0.95),
        )

        figure.savefig(
            output_path,
            dpi=160,
            bbox_inches="tight",
        )

        plt.close(figure)

    def explain(
        self,
        video_path,
        frames,
        bounding_boxes,
        crop_boxes,
        selected_frames,
        output_dir,
    ):
        video_path = Path(video_path)
        output_dir = Path(output_dir)

        if not video_path.is_file():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        if len(frames) == 0:
            raise ValueError(
                "Empty facial frame sequence."
            )

        if (
            len(frames) != len(bounding_boxes)
            or len(frames) != len(crop_boxes)
        ):
            raise ValueError(
                "Facial sequence metadata mismatch."
            )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        capture = cv2.VideoCapture(
            str(video_path)
        )

        results = []

        try:
            if not capture.isOpened():
                raise RuntimeError(
                    "Unable to open source video."
                )

            for record in selected_frames:
                start_time = time.perf_counter()

                position = int(
                    record["sequence_position"]
                )

                frame_index = int(
                    record["frame_index"]
                )

                if not 0 <= position < len(frames):
                    raise ValueError(
                        "Invalid sequence position."
                    )

                frame_dir = (
                    output_dir
                    / f"frame_{frame_index:06d}"
                )

                frame_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                original = self.read_original_frame(
                    capture,
                    frame_index,
                )

                face = Image.fromarray(
                    frames[position]
                ).convert("RGB")

                bounding_box = bounding_boxes[position]
                crop_box = crop_boxes[position]

                explanation = self.explainer.generate(
                    face,
                    target_class=1,
                )

                activation_map = np.asarray(
                    explanation["activation_map"],
                    dtype=np.float32,
                )

                full_activation = self.map_activation(
                    original,
                    activation_map,
                    crop_box,
                )

                full_overlay = self.create_full_overlay(
                    original,
                    full_activation,
                )

                annotated = self.annotate_frame(
                    original,
                    bounding_box,
                    record,
                )

                artifacts = {
                    "original": "original.png",
                    "face": "face.png",
                    "heatmap": "heatmap.png",
                    "face_overlay": "face_overlay.png",
                    "full_overlay": "full_overlay.png",
                    "annotated": "annotated.png",
                    "comparison": "comparison.png",
                    "activation_map": "activation_map.npy",
                }

                original.save(
                    frame_dir / artifacts["original"]
                )

                face.save(
                    frame_dir / artifacts["face"]
                )

                explanation["heatmap"].save(
                    frame_dir / artifacts["heatmap"]
                )

                explanation["overlay"].save(
                    frame_dir / artifacts["face_overlay"]
                )

                full_overlay.save(
                    frame_dir / artifacts["full_overlay"]
                )

                annotated.save(
                    frame_dir / artifacts["annotated"]
                )

                np.save(
                    frame_dir / artifacts["activation_map"],
                    activation_map,
                )

                self.create_comparison(
                    original=original,
                    face=face,
                    heatmap=explanation["heatmap"],
                    face_overlay=explanation["overlay"],
                    full_overlay=full_overlay,
                    annotated=annotated,
                    frame_record=record,
                    output_path=(
                        frame_dir / artifacts["comparison"]
                    ),
                )

                elapsed = (
                    time.perf_counter() - start_time
                )

                results.append(
                    {
                        **record,
                        "explanation_method": "Score-CAM",
                        "target_class": 1,
                        "target_class_name": "Fake",
                        "explanation_scope": (
                            "EfficientNet-B0 frame classifier"
                        ),
                        "bounding_box": [
                            int(value)
                            for value in bounding_box
                        ],
                        "crop_box": [
                            int(value)
                            for value in crop_box
                        ],
                        "activation_min": float(
                            activation_map.min()
                        ),
                        "activation_max": float(
                            activation_map.max()
                        ),
                        "uniform_activation": bool(
                            np.ptp(activation_map) <= 1e-8
                        ),
                        "processing_seconds": elapsed,
                        "artifacts": {
                            key: (
                                Path(frame_dir.name) / filename
                            ).as_posix()
                            for key, filename
                            in artifacts.items()
                        },
                    }
                )

        finally:
            capture.release()

        return results


def save_score_timeline(
    summary,
    output_path,
    title="Video Frame Classification Timeline",
):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frames = summary["frames"]

    timestamps = np.asarray(
        [
            frame["timestamp_seconds"]
            for frame in frames
        ],
        dtype=np.float64,
    )

    scores = np.asarray(
        [
            frame["fake_score"]
            for frame in frames
        ],
        dtype=np.float64,
    )

    threshold = float(
        summary["frame_threshold"]
    )

    colors = [
        "#DC2626" if score >= threshold
        else "#16A34A"
        for score in scores
    ]

    figure, axis = plt.subplots(
        figsize=(12, 5),
    )

    axis.plot(
        timestamps,
        scores,
        color="#2563EB",
        linewidth=1.3,
        alpha=0.65,
        label="Sampled Frame Fake Score",
    )

    axis.scatter(
        timestamps,
        scores,
        c=colors,
        s=32,
        zorder=3,
    )

    axis.axhline(
        threshold,
        color="#DC2626",
        linestyle="--",
        label=f"Frame Threshold: {threshold:.4f}",
    )

    for frame in summary["selected_frames"]:
        timestamp = frame["timestamp_seconds"]
        score = frame["fake_score"]

        axis.scatter(
            timestamp,
            score,
            s=130,
            facecolors="none",
            edgecolors="#7C3AED",
            linewidths=1.8,
            zorder=4,
        )

        axis.annotate(
            f"Rank {frame['rank']}",
            (timestamp, score),
            xytext=(0, -18),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    axis.set_title(title)
    axis.set_xlabel("Timestamp (seconds)")
    axis.set_ylabel("Frame Fake Score")
    axis.set_ylim(-0.03, 1.08)
    axis.set_xlim(left=0)
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right")

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)

    return output_path