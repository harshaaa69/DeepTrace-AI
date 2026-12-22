from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

from ml.audio_v2.config import (
    SAMPLE_RATE,
    HOP_LENGTH,
    LFCC_COEFFICIENTS,
    SPECTROGRAM_FRAMES,
)

from ml.audio_v2.normalization import (
    get_valid_frame_count,
)


class AudioForensicVisualizer:
    BACKGROUND = "#0f172a"
    PANEL = "#1e293b"
    TEXT = "#f8fafc"
    MUTED = "#94a3b8"
    GRID = "#334155"
    CYAN = "#38bdf8"
    ORANGE = "#fb923c"
    GREEN = "#22c55e"

    def __init__(self, dpi=160):
        self.dpi = dpi

    def style_axis(self, axis):
        axis.set_facecolor(self.PANEL)

        axis.tick_params(
            colors=self.MUTED,
            labelsize=9,
        )

        axis.xaxis.label.set_color(self.MUTED)
        axis.yaxis.label.set_color(self.MUTED)

        for spine in axis.spines.values():
            spine.set_color(self.GRID)

        axis.grid(
            True,
            color=self.GRID,
            alpha=0.45,
            linewidth=0.6,
        )

        axis.set_axisbelow(True)

    def validate_inputs(self, processed, result):
        waveform = processed["waveform"]
        segments = processed["segments"]
        predictions = result["segments"]

        if waveform.ndim != 1 or waveform.size == 0:
            raise ValueError("Invalid audio waveform.")

        if not np.isfinite(waveform).all():
            raise ValueError("Non-finite audio waveform.")

        if not segments:
            raise ValueError("No acoustic segments available.")

        if len(segments) != len(predictions):
            raise ValueError("Segment count mismatch.")

        if (
            processed["metadata"]["source_sha256"]
            != result["metadata"]["source_sha256"]
        ):
            raise ValueError("Source fingerprint mismatch.")

        for segment, prediction in zip(
            segments,
            predictions,
            strict=True,
        ):
            for key in (
                "segment_index",
                "start_sample",
                "end_sample",
                "valid_samples",
            ):
                if segment[key] != prediction[key]:
                    raise ValueError(
                        f"Segment alignment mismatch: {key}"
                    )

            features = segment["features"]

            if features.shape != (
                LFCC_COEFFICIENTS,
                SPECTROGRAM_FRAMES,
            ):
                raise ValueError(
                    "Invalid LFCC feature dimensions."
                )

            if not np.isfinite(features).all():
                raise ValueError("Invalid LFCC features.")

            score = float(prediction["spoof_score"])

            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid segment score.")

    def draw_waveform(self, axis, waveform):
        self.style_axis(axis)

        duration = len(waveform) / SAMPLE_RATE

        if len(waveform) <= 12000:
            timestamps = (
                np.arange(len(waveform))
                / SAMPLE_RATE
            )

            axis.plot(
                timestamps,
                waveform,
                color=self.CYAN,
                linewidth=0.65,
            )

        else:
            block_size = int(
                np.ceil(len(waveform) / 12000)
            )

            complete_blocks = (
                len(waveform) // block_size
            )

            complete = waveform[
                :complete_blocks * block_size
            ].reshape(
                complete_blocks,
                block_size,
            )

            minimum = complete.min(axis=1)
            maximum = complete.max(axis=1)

            timestamps = (
                np.arange(complete_blocks)
                * block_size
                / SAMPLE_RATE
            )

            remaining = waveform[
                complete_blocks * block_size:
            ]

            if remaining.size:
                minimum = np.append(
                    minimum,
                    remaining.min(),
                )

                maximum = np.append(
                    maximum,
                    remaining.max(),
                )

                timestamps = np.append(
                    timestamps,
                    complete_blocks
                    * block_size
                    / SAMPLE_RATE,
                )

            axis.fill_between(
                timestamps,
                minimum,
                maximum,
                color=self.CYAN,
                alpha=0.85,
                linewidth=0,
            )

        axis.set_xlim(0, duration)

        axis.set_title(
            "Decoded Audio Waveform",
            color=self.TEXT,
            fontsize=13,
            fontweight="bold",
            loc="left",
        )

        axis.set_xlabel("Time (seconds)")
        axis.set_ylabel("Amplitude")

    def draw_lfcc(self, figure, axis, segment):
        self.style_axis(axis)

        valid_frames = get_valid_frame_count(
            segment["valid_samples"]
        )

        features = segment["features"][
            :,
            :valid_frames,
        ]

        limit = max(
            float(
                np.percentile(
                    np.abs(features),
                    98,
                )
            ),
            1e-6,
        )

        normalization = TwoSlopeNorm(
            vmin=-limit,
            vcenter=0,
            vmax=limit,
        )

        start = float(segment["start_seconds"])
        end = float(segment["end_seconds"])

        image = axis.imshow(
            features,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="RdBu_r",
            norm=normalization,
            extent=(
                start,
                end,
                -0.5,
                LFCC_COEFFICIENTS - 0.5,
            ),
        )

        axis.grid(False)

        axis.set_title(
            "LFCC Features of Highest-Scoring Segment",
            color=self.TEXT,
            fontsize=13,
            fontweight="bold",
            loc="left",
        )

        axis.set_xlabel("Time (seconds)")
        axis.set_ylabel("LFCC coefficient")

        colorbar = figure.colorbar(
            image,
            ax=axis,
            pad=0.02,
        )

        colorbar.set_label(
            "LFCC value",
            color=self.MUTED,
        )

        colorbar.ax.tick_params(
            colors=self.MUTED,
        )

        colorbar.outline.set_edgecolor(
            self.GRID
        )

    def draw_timeline(self, axis, result):
        self.style_axis(axis)

        segments = result["segments"]

        starts = np.asarray(
            [
                segment["start_seconds"]
                for segment in segments
            ],
            dtype=np.float64,
        )

        ends = np.asarray(
            [
                segment["end_seconds"]
                for segment in segments
            ],
            dtype=np.float64,
        )

        scores = np.asarray(
            [
                segment["spoof_score"]
                for segment in segments
            ],
            dtype=np.float64,
        )

        centers = (starts + ends) / 2

        threshold = float(
            result["decision"]["threshold"]
        )

        recording_score = float(
            result["decision"]["spoof_score"]
        )

        axis.hlines(
            scores,
            starts,
            ends,
            color=self.CYAN,
            linewidth=2,
            alpha=0.55,
        )

        axis.scatter(
            centers,
            scores,
            color=self.CYAN,
            s=35,
            zorder=3,
            label="Segment score",
        )

        axis.axhline(
            threshold,
            color=self.ORANGE,
            linestyle="--",
            linewidth=1.4,
            label="Recording decision threshold",
        )

        axis.axhline(
            recording_score,
            color=self.GREEN,
            linestyle=":",
            linewidth=1.5,
            label="Mean recording score",
        )

        axis.set_xlim(
            0,
            result["metadata"]["duration_seconds"],
        )

        axis.set_ylim(-0.025, 1.025)

        axis.yaxis.set_major_locator(
            MaxNLocator(6)
        )

        axis.set_title(
            "Audio Segment Spoof Scores",
            color=self.TEXT,
            fontsize=13,
            fontweight="bold",
            loc="left",
        )

        axis.set_xlabel("Time (seconds)")
        axis.set_ylabel("Model spoof score")

        legend = axis.legend(
            loc="upper right",
            fontsize=8,
            facecolor=self.PANEL,
            edgecolor=self.GRID,
        )

        for text in legend.get_texts():
            text.set_color(self.TEXT)

    def save_figure(self, figure, path):
        try:
            figure.savefig(
                path,
                dpi=self.dpi,
                facecolor=self.BACKGROUND,
                bbox_inches="tight",
                pad_inches=0.2,
            )

        finally:
            plt.close(figure)

        return path

    def generate(self, processed, result, output_dir):
        self.validate_inputs(
            processed,
            result,
        )

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        waveform = processed["waveform"]

        highest_index = int(
            np.argmax(
                [
                    segment["spoof_score"]
                    for segment in result["segments"]
                ]
            )
        )

        highest_segment = processed["segments"][
            highest_index
        ]

        artifacts = {}

        figure, axis = plt.subplots(
            figsize=(12, 3.5),
            layout="constrained",
            facecolor=self.BACKGROUND,
        )

        self.draw_waveform(
            axis,
            waveform,
        )

        artifacts["waveform"] = self.save_figure(
            figure,
            output_dir / "waveform.png",
        )

        figure, axis = plt.subplots(
            figsize=(12, 4),
            layout="constrained",
            facecolor=self.BACKGROUND,
        )

        self.draw_lfcc(
            figure,
            axis,
            highest_segment,
        )

        artifacts["lfcc_heatmap"] = self.save_figure(
            figure,
            output_dir / "lfcc_heatmap.png",
        )

        figure, axis = plt.subplots(
            figsize=(12, 4),
            layout="constrained",
            facecolor=self.BACKGROUND,
        )

        self.draw_timeline(
            axis,
            result,
        )

        artifacts["segment_timeline"] = self.save_figure(
            figure,
            output_dir / "segment_timeline.png",
        )

        figure, axes = plt.subplots(
            3,
            1,
            figsize=(13, 12),
            layout="constrained",
            facecolor=self.BACKGROUND,
        )

        figure.suptitle(
            "DeepTrace AI | Audio Forensic Analysis",
            color=self.TEXT,
            fontsize=18,
            fontweight="bold",
        )

        self.draw_waveform(
            axes[0],
            waveform,
        )

        self.draw_lfcc(
            figure,
            axes[1],
            highest_segment,
        )

        self.draw_timeline(
            axes[2],
            result,
        )

        artifacts["forensic_overview"] = self.save_figure(
            figure,
            output_dir / "forensic_overview.png",
        )

        return {
            "artifacts": {
                key: str(path)
                for key, path in artifacts.items()
            },
            "artifact_count": len(artifacts),
            "highest_scoring_segment": highest_index,
            "lfcc_valid_frames": get_valid_frame_count(
                highest_segment["valid_samples"]
            ),
            "visualization_type": "supporting_acoustic_evidence",
            "causal_explanation": False,
            "manipulation_localization_verified": False,
        }