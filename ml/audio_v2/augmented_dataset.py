import numpy as np
import torch

from ml.audio.preprocessing import AudioPreprocessor

from ml.audio_v2.config import SEED
from ml.audio_v2.dataset import DeepfakeAudioV2Dataset
from ml.audio_v2.lfcc import LFCCExtractor

from ml.audio_v2.augmentation import (
    AudioAugmenter,
    AUGMENTATION_PROBABILITY,
)

from ml.audio_v2.extract_features import (
    load_waveform,
    prepare_segment,
)


class AugmentedAudioV2Dataset(DeepfakeAudioV2Dataset):
    def __init__(
        self,
        fold_name,
        representation,
        partition="train",
        augmentation_probability=AUGMENTATION_PROBABILITY,
        seed=SEED,
    ):
        if partition != "train":
            raise ValueError(
                "Augmentation is restricted to training."
            )

        if not isinstance(seed, int) or seed < 0:
            raise ValueError("Invalid augmentation seed.")

        super().__init__(
            fold_name=fold_name,
            representation=representation,
            partition=partition,
        )

        self.seed = seed
        self.epoch = 0

        self.augmenter = AudioAugmenter(
            probability=augmentation_probability
        )

        self._extractor = None

        self.reset_statistics()

    def reset_statistics(self):
        self.statistics = {
            "requested_segments": 0,
            "selected_segments": 0,
            "augmented_segments": 0,
            "cached_segments": 0,
            "silent_segments_skipped": 0,
            "operations": {},
        }

    def set_epoch(self, epoch):
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Invalid epoch number.")

        self.epoch = epoch
        self.reset_statistics()

    def get_statistics(self):
        return {
            **self.statistics,
            "operations": dict(
                self.statistics["operations"]
            ),
        }

    def create_generator(self, feature_index):
        sequence = np.random.SeedSequence(
            [
                self.seed,
                self.epoch,
                feature_index,
            ]
        )

        return np.random.default_rng(sequence)

    def get_extractor(self):
        if self._extractor is None:
            if self.representation == "log_mel":
                self._extractor = AudioPreprocessor()

            elif self.representation == "lfcc":
                self._extractor = LFCCExtractor()

            else:
                raise RuntimeError(
                    "Unsupported representation."
                )

        return self._extractor

    def extract_augmented_features(self, waveform):
        extractor = self.get_extractor()

        if isinstance(extractor, AudioPreprocessor):
            return extractor.extract_log_mel(waveform)

        if isinstance(extractor, LFCCExtractor):
            return extractor.extract(waveform)

        raise RuntimeError(
            "Unsupported feature extractor."
        )

    def get_cached_item(self, index):
        self.statistics["cached_segments"] += 1

        return super().__getitem__(index)

    def __getitem__(self, index):
        index = int(index)

        if not 0 <= index < len(self.records):
            raise IndexError(
                "Dataset index outside bounds."
            )

        self.statistics["requested_segments"] += 1

        record = self.records[index]

        feature_index = int(
            record["feature_index"]
        )

        generator = self.create_generator(
            feature_index
        )

        if generator.random() >= self.augmenter.probability:
            return self.get_cached_item(index)

        self.statistics["selected_segments"] += 1

        waveform = load_waveform(record)

        segment = prepare_segment(
            waveform,
            record,
        )

        valid_samples = int(
            record["valid_samples"]
        )

        if not np.any(segment[:valid_samples]):
            self.statistics[
                "silent_segments_skipped"
            ] += 1

            return self.get_cached_item(index)

        generator = self.create_generator(
            feature_index
        )

        augmented, metadata = self.augmenter.augment(
            segment,
            valid_samples,
            generator,
        )

        if not metadata["applied"]:
            return self.get_cached_item(index)

        features = self.extract_augmented_features(
            augmented
        )

        normalized, mask = self.normalizer.normalize(
            features,
            valid_samples,
        )

        if not np.isfinite(normalized).all():
            raise RuntimeError(
                "Non-finite augmented features."
            )

        self.statistics["augmented_segments"] += 1

        for operation in metadata["operations"]:
            name = operation["name"]

            counts = self.statistics["operations"]

            counts[name] = counts.get(name, 0) + 1

        return (
            torch.from_numpy(normalized).unsqueeze(0),
            torch.from_numpy(mask),
            torch.tensor(
                float(record["label"]),
                dtype=torch.float32,
            ),
            torch.tensor(
                float(record["recording_weight"]),
                dtype=torch.float32,
            ),
            index,
        )

    def __getstate__(self):
        state = super().__getstate__()

        state["_extractor"] = None

        return state