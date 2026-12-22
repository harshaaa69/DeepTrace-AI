import time

import numpy as np
import torch

from ml.audio_v2.production_model import (
    ProductionAudioModel,
    DEFAULT_CHECKPOINT,
    DEFAULT_NORMALIZATION,
    DEFAULT_THRESHOLD,
)

from ml.audio_v2.upload_preprocessing import (
    AudioUploadPreprocessor,
)

from ml.audio_v2.config import (
    LFCC_COEFFICIENTS,
    SPECTROGRAM_FRAMES,
)


class AudioUploadInference:
    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        normalization_path=DEFAULT_NORMALIZATION,
        threshold_path=DEFAULT_THRESHOLD,
        device="auto",
        batch_size=32,
    ):
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError(
                "Batch size must be a positive integer."
            )

        self.batch_size = batch_size

        self.production_model = ProductionAudioModel(
            checkpoint_path=checkpoint_path,
            normalization_path=normalization_path,
            threshold_path=threshold_path,
            device=device,
        )

        self.preprocessor = AudioUploadPreprocessor()

    def prepare_batch(self, segments):
        if not segments:
            raise ValueError(
                "Cannot prepare an empty segment batch."
            )

        features = []
        masks = []

        for segment in segments:
            normalized, mask = (
                self.production_model.normalizer.normalize(
                    segment["features"],
                    segment["valid_samples"],
                )
            )

            if normalized.shape != (
                LFCC_COEFFICIENTS,
                SPECTROGRAM_FRAMES,
            ):
                raise RuntimeError(
                    "Invalid normalized feature shape."
                )

            if mask.shape != (SPECTROGRAM_FRAMES,):
                raise RuntimeError(
                    "Invalid feature mask shape."
                )

            if mask.dtype != np.bool_:
                raise RuntimeError(
                    "Invalid feature mask type."
                )

            if not np.isfinite(normalized).all():
                raise RuntimeError(
                    "Non-finite normalized features."
                )

            if not mask.any():
                raise RuntimeError(
                    "Segment contains no valid frames."
                )

            if np.any(normalized[:, ~mask] != 0):
                raise RuntimeError(
                    "Invalid normalized padding."
                )

            features.append(normalized)
            masks.append(mask)

        feature_array = np.ascontiguousarray(
            np.stack(features),
            dtype=np.float32,
        )

        mask_array = np.ascontiguousarray(
            np.stack(masks),
            dtype=np.bool_,
        )

        feature_tensor = torch.from_numpy(
            feature_array
        ).unsqueeze(1)

        mask_tensor = torch.from_numpy(
            mask_array
        )

        return (
            feature_tensor.to(
                self.production_model.device
            ),
            mask_tensor.to(
                self.production_model.device
            ),
        )

    def predict_segments(self, segments):
        if not segments:
            raise ValueError(
                "No audio segments available."
            )

        model = self.production_model.model

        if model.training:
            raise RuntimeError(
                "Model must remain in evaluation mode."
            )

        scores = []

        with torch.inference_mode():
            for start in range(
                0,
                len(segments),
                self.batch_size,
            ):
                batch = segments[
                    start:start + self.batch_size
                ]

                features, masks = self.prepare_batch(
                    batch
                )

                logits = model(features, masks)

                if logits.shape != (len(batch),):
                    raise RuntimeError(
                        "Unexpected model output shape."
                    )

                if not torch.isfinite(logits).all().item():
                    raise RuntimeError(
                        "Non-finite model output."
                    )

                probabilities = (
                    torch.sigmoid(logits)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )

                if not np.isfinite(probabilities).all():
                    raise RuntimeError(
                        "Non-finite segment scores."
                    )

                if np.any(
                    (probabilities < 0)
                    | (probabilities > 1)
                ):
                    raise RuntimeError(
                        "Invalid segment scores."
                    )

                scores.extend(
                    probabilities.tolist()
                )

        if len(scores) != len(segments):
            raise RuntimeError(
                "Segment prediction count mismatch."
            )

        return np.asarray(
            scores,
            dtype=np.float64,
        )

    def aggregate_scores(self, scores):
        values = np.asarray(
            scores,
            dtype=np.float64,
        )

        if values.ndim != 1 or values.size == 0:
            raise ValueError(
                "Expected non-empty segment scores."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Non-finite segment scores."
            )

        if np.any((values < 0) | (values > 1)):
            raise ValueError(
                "Segment scores must be between zero and one."
            )

        return float(
            np.mean(values, dtype=np.float64)
        )

    def classify_score(self, score):
        score = float(score)

        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(
                "Invalid recording score."
            )

        threshold = self.production_model.threshold

        prediction = int(score >= threshold)

        return {
            "prediction": prediction,
            "classification": (
                "Potentially Spoofed"
                if prediction == 1
                else "Bonafide"
            ),
            "spoof_score": score,
            "threshold": threshold,
            "decision_rule": "spoof_score >= threshold",
        }

    def build_segment_results(
        self,
        segments,
        scores,
    ):
        results = []

        for segment, score in zip(
            segments,
            scores,
            strict=True,
        ):
            results.append(
                {
                    "segment_index": int(
                        segment["segment_index"]
                    ),
                    "start_sample": int(
                        segment["start_sample"]
                    ),
                    "end_sample": int(
                        segment["end_sample"]
                    ),
                    "start_seconds": float(
                        segment["start_seconds"]
                    ),
                    "end_seconds": float(
                        segment["end_seconds"]
                    ),
                    "valid_samples": int(
                        segment["valid_samples"]
                    ),
                    "padded_samples": int(
                        segment["padded_samples"]
                    ),
                    "spoof_score": float(score),
                }
            )

        return results

    def analyze(self, audio_path, visualization_dir=None):
        started = time.perf_counter()

        processed = self.preprocessor.process(
            audio_path
        )

        inference_started = time.perf_counter()

        scores = self.predict_segments(
            processed["segments"]
        )

        inference_duration = (
            time.perf_counter() - inference_started
        )

        recording_score = self.aggregate_scores(
            scores
        )

        decision = self.classify_score(
            recording_score
        )

        segment_results = self.build_segment_results(
            processed["segments"],
            scores,
        )

        highest_index = int(np.argmax(scores))
        lowest_index = int(np.argmin(scores))

        result = {
            "status": "completed",
            "media_type": "audio",
            "metadata": processed["metadata"],
            "model": self.production_model.get_metadata(),
            "decision": decision,
            "segment_count": len(segment_results),
            "segments": segment_results,
            "score_summary": {
                "mean": recording_score,
                "minimum": float(np.min(scores)),
                "maximum": float(np.max(scores)),
                "standard_deviation": float(
                    np.std(scores)
                ),
                "highest_scoring_segment": highest_index,
                "lowest_scoring_segment": lowest_index,
            },
            "feature_configuration": (
                processed["feature_configuration"]
            ),
            "timings": {
                **processed["timings"],
                "inference_seconds": inference_duration,
                "total_seconds": (
                    time.perf_counter() - started
                ),
            },
            "limitations": [
                "The model is trained for speech spoof detection.",
                "The spoof score is not a calibrated probability of manipulation.",
                "Segment scores do not establish exact manipulation boundaries.",
                "A bonafide classification does not guarantee authenticity.",
                "Detection performance varies across unseen spoofing methods.",
            ],
        }

        if visualization_dir is not None:
            from ml.audio_v2.visualization import (
                AudioForensicVisualizer,
            )

            visualization_started = time.perf_counter()

            visualizer = AudioForensicVisualizer()

            result["visualizations"] = visualizer.generate(
                processed,
                result,
                visualization_dir,
            )

            result["timings"]["visualization_seconds"] = (
                time.perf_counter()
                - visualization_started
            )

        result["timings"]["total_seconds"] = (
            time.perf_counter() - started
        )

        return result
