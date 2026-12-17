import argparse
import time

import torch

from torch import nn

from ml.utils.device import get_device

from ml.utils.seed import set_seed

from ml.audio_v2.config import SEED

from ml.audio_v2.dataloader import (
    create_audio_v2_loaders,
)

from ml.audio_v2.normalization import (
    FEATURE_DIMENSIONS,
)

from ml.audio_v2.model import (
    ARCHITECTURE,
    EMBEDDING_DIMENSION,
    POOLING_EPSILON,
    MaskedStatisticalPooling,
    create_model,
)


BATCH_SIZE = 32

REPRESENTATIONS = (
    "log_mel",
    "lfcc",
)


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


def verify_statistical_pooling(device):
    pooling = MaskedStatisticalPooling().to(
        device
    )

    features = torch.tensor(
        [
            [
                [
                    [1.0, 3.0, 100.0],
                    [5.0, 7.0, 100.0],
                ]
            ]
        ],
        dtype=torch.float32,
        device=device,
    )

    mask = torch.tensor(
        [
            [True, True, False]
        ],
        dtype=torch.bool,
        device=device,
    )

    output = pooling(
        features,
        mask,
    )

    expected = torch.tensor(
        [
            [
                4.0,
                (5.0 + POOLING_EPSILON) ** 0.5,
            ]
        ],
        dtype=torch.float32,
        device=device,
    )

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
        rtol=1e-6,
    )

    print(
        "Manual Statistical Pooling Verification: PASSED"
    )


def verify_stage_dimensions(
    model,
    features,
    masks,
    representation,
):
    dimension = FEATURE_DIMENSIONS[
        representation
    ]

    model.eval()

    with torch.no_grad():
        output, mask = model.stem(
            features,
            masks,
        )

        assert output.shape == (
            len(features),
            16,
            dimension // 2,
            201,
        )

        assert torch.equal(
            mask,
            masks[:, ::2],
        )

        print(
            f"Stem Output: {tuple(output.shape)}"
        )

        expected_channels = (
            16,
            32,
            64,
            128,
        )

        expected_frequencies = (
            dimension // 2,
            dimension // 4,
            dimension // 8,
            dimension // 16,
        )

        expected_times = (
            201,
            101,
            51,
            26,
        )

        for index, stage in enumerate(
            model.stages
        ):
            previous_mask = mask

            output, mask = stage(
                output,
                mask,
            )

            expected_shape = (
                len(features),
                expected_channels[index],
                expected_frequencies[index],
                expected_times[index],
            )

            assert output.shape == expected_shape

            expected_mask = (
                previous_mask[:, ::stage.stride]
            )

            assert torch.equal(
                mask,
                expected_mask,
            )

            expanded_mask = (
                mask[:, None, None, :]
                .expand_as(output)
            )

            padded = output.masked_select(
                ~expanded_mask
            )

            assert torch.all(
                padded == 0
            ).item()

            assert torch.isfinite(
                output
            ).all().item()

            print(
                f"Residual Stage {index + 1}: "
                f"{tuple(output.shape)}"
            )

        embedding = model.pooling(
            output,
            mask,
        )

        assert embedding.shape == (
            len(features),
            EMBEDDING_DIMENSION,
        )

        assert torch.isfinite(
            embedding
        ).all().item()

        print(
            f"Final Mask Shape: {tuple(mask.shape)}"
        )

        print(
            f"Embedding Shape: {tuple(embedding.shape)}"
        )

    print("Residual Stage Dimensions: PASSED")
    print("Intermediate Mask Propagation: PASSED")
    print("Intermediate Padding Verification: PASSED")


def verify_padding_invariance(
    model,
    representation,
    device,
):
    dimension = FEATURE_DIMENSIONS[
        representation
    ]

    model.eval()

    generator = torch.Generator()

    generator.manual_seed(SEED)

    original = torch.randn(
        1,
        1,
        dimension,
        173,
        generator=generator,
        dtype=torch.float32,
    ).to(device)

    short_mask = torch.ones(
        1,
        173,
        dtype=torch.bool,
        device=device,
    )

    padded = torch.zeros(
        1,
        1,
        dimension,
        401,
        dtype=torch.float32,
        device=device,
    )

    padded[:, :, :, :173] = original

    padded_mask = torch.zeros(
        1,
        401,
        dtype=torch.bool,
        device=device,
    )

    padded_mask[:, :173] = True

    contaminated = padded.clone()

    contaminated[:, :, :, 173:] = 100.0

    with torch.no_grad():
        short_score = model(
            original,
            short_mask,
        )

        padded_score = model(
            padded,
            padded_mask,
        )

        contaminated_score = model(
            contaminated,
            padded_mask,
        )

    padding_length_difference = float(
        (
            short_score - padded_score
        ).abs().max().item()
    )

    padding_value_difference = float(
        (
            padded_score - contaminated_score
        ).abs().max().item()
    )

    assert torch.allclose(
        short_score,
        padded_score,
        atol=1e-4,
        rtol=1e-4,
    )

    assert torch.allclose(
        padded_score,
        contaminated_score,
        atol=1e-6,
        rtol=1e-6,
    )

    print(
        f"Padding Length Logit Difference: "
        f"{padding_length_difference:.10f}"
    )

    print(
        f"Padding Value Logit Difference: "
        f"{padding_value_difference:.10f}"
    )

    print("Padding Length Invariance: PASSED")
    print("Padding Value Invariance: PASSED")


def verify_forward_backward(
    model,
    features,
    masks,
    labels,
    weights,
    positive_weight,
    mean_recording_weight,
    device,
):
    model.train()

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            positive_weight,
            dtype=torch.float32,
            device=device,
        ),
        reduction="none",
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
        weight_decay=0.0001,
    )

    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
        if parameter.requires_grad
    }

    optimizer.zero_grad(
        set_to_none=True
    )

    synchronize(device)

    start_time = time.perf_counter()

    logits = model(
        features,
        masks,
    )

    assert logits.shape == (
        len(features),
    )

    assert torch.isfinite(
        logits
    ).all().item()

    scores = torch.sigmoid(
        logits.detach()
    )

    assert torch.all(
        (scores >= 0) & (scores <= 1)
    ).item()

    individual_losses = criterion(
        logits,
        labels,
    )

    loss = (
        individual_losses * weights
    ).sum() / (
        len(features)
        * mean_recording_weight
    )

    assert torch.isfinite(
        loss
    ).item()

    loss.backward()

    gradient_count = 0

    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all().item()

        gradient_count += 1

    gradient_norm = (
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )
    )

    assert torch.isfinite(
        gradient_norm
    ).item()

    assert gradient_norm.item() > 0

    optimizer.step()

    synchronize(device)

    elapsed = (
        time.perf_counter() - start_time
    )

    maximum_update = 0.0

    updated_tensors = 0

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        assert torch.isfinite(
            parameter
        ).all().item()

        difference = float(
            (
                parameter.detach()
                - initial_parameters[name]
            ).abs().max().item()
        )

        maximum_update = max(
            maximum_update,
            difference,
        )

        if difference > 0:
            updated_tensors += 1

    assert maximum_update > 0

    assert updated_tensors > 0

    print(
        f"Logit Shape: {tuple(logits.shape)}"
    )

    print(
        f"Score Range: "
        f"{scores.min().item():.6f} "
        f"to {scores.max().item():.6f}"
    )

    print(
        f"Weighted BCE Loss: {loss.item():.8f}"
    )

    print(
        f"Gradient Norm: {gradient_norm.item():.8f}"
    )

    print(
        f"Parameter Tensors With Gradients: "
        f"{gradient_count}"
    )

    print(
        f"Updated Parameter Tensors: "
        f"{updated_tensors}"
    )

    print(
        f"Maximum Parameter Update: "
        f"{maximum_update:.10f}"
    )

    print(
        f"Training Step Duration: {elapsed:.3f}s"
    )

    print("Forward Propagation: PASSED")
    print("Weighted Loss Calculation: PASSED")
    print("Backward Propagation: PASSED")
    print("Gradient Stability: PASSED")
    print("Optimizer Parameter Update: PASSED")


def verify_invalid_inputs(
    model,
    representation,
    device,
):
    dimension = FEATURE_DIMENSIONS[
        representation
    ]

    features = torch.zeros(
        1,
        1,
        dimension,
        401,
        dtype=torch.float32,
        device=device,
    )

    valid_mask = torch.ones(
        1,
        401,
        dtype=torch.bool,
        device=device,
    )

    empty_mask = torch.zeros_like(
        valid_mask
    )

    noncontiguous_mask = valid_mask.clone()

    noncontiguous_mask[:, 10] = False

    cases = (
        (
            features[:, :, :-1, :],
            valid_mask,
        ),
        (
            features,
            valid_mask[:, :-1],
        ),
        (
            features,
            valid_mask.float(),
        ),
        (
            features,
            empty_mask,
        ),
        (
            features,
            noncontiguous_mask,
        ),
    )

    model.eval()

    for test_features, test_mask in cases:
        try:
            model(
                test_features,
                test_mask,
            )

        except ValueError:
            continue

        raise AssertionError(
            "Invalid model input accepted."
        )

    print(
        f"Rejected Invalid Input Cases: {len(cases)}"
    )

    print("Invalid Input Rejection: PASSED")


def verify_cpu_inference(
    model,
    features,
    masks,
    representation,
    device,
):
    model.eval()

    cpu_model = create_model(
        representation
    ).cpu()

    cpu_model.load_state_dict(
        {
            name: value.detach().cpu()
            for name, value
            in model.state_dict().items()
        },
        strict=True,
    )

    cpu_model.eval()

    with torch.no_grad():
        reference = model(
            features[:2],
            masks[:2],
        ).cpu()

        cpu_output = cpu_model(
            features[:2].cpu(),
            masks[:2].cpu(),
        )

    difference = float(
        (
            reference - cpu_output
        ).abs().max().item()
    )

    assert torch.isfinite(
        cpu_output
    ).all().item()

    assert torch.allclose(
        reference,
        cpu_output,
        atol=1e-3,
        rtol=1e-3,
    )

    print(
        f"{device.type.upper()} and CPU "
        f"Maximum Logit Difference: {difference:.10f}"
    )

    print("CPU Inference Compatibility: PASSED")


def verify_representation(
    representation,
    device,
):
    set_seed(SEED)

    start_time = time.perf_counter()

    print("=" * 78)
    print(f"Representation: {representation}")

    (
        training_loader,
        _,
        training_dataset,
        _,
    ) = create_audio_v2_loaders(
        fold_name="holdout_A01",
        representation=representation,
        device=device,
        batch_size=BATCH_SIZE,
        num_workers=0,
        seed=SEED,
    )

    (
        features,
        masks,
        labels,
        weights,
        _,
    ) = next(
        iter(training_loader)
    )

    features = features.to(device)

    masks = masks.to(device)

    labels = labels.to(device)

    weights = weights.to(device)

    model = create_model(
        representation
    ).to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    positive_weight = (
        training_dataset.get_positive_weight()
    )

    mean_recording_weight = (
        training_dataset.get_recording_count()
        / len(training_dataset)
    )

    print(f"Architecture: {ARCHITECTURE}")
    print(f"Total Parameters: {total_parameters:,}")
    print(f"Trainable Parameters: {trainable_parameters:,}")
    print(f"Input Shape: {tuple(features.shape)}")
    print(f"Input Mask Shape: {tuple(masks.shape)}")
    print(f"Positive Class Weight: {positive_weight:.8f}")

    print("-" * 78)

    verify_stage_dimensions(
        model,
        features[:4],
        masks[:4],
        representation,
    )

    print("-" * 78)

    verify_padding_invariance(
        model,
        representation,
        device,
    )

    print("-" * 78)

    verify_forward_backward(
        model,
        features,
        masks,
        labels,
        weights,
        positive_weight,
        mean_recording_weight,
        device,
    )

    print("-" * 78)

    verify_invalid_inputs(
        model,
        representation,
        device,
    )

    verify_cpu_inference(
        model,
        features,
        masks,
        representation,
        device,
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print(
        f"Representation Verification Duration: "
        f"{elapsed:.3f}s"
    )

    print("Model Verification: PASSED")

    return total_parameters


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=(
            "auto",
            "cpu",
            "mps",
            "cuda",
        ),
        default="auto",
    )

    args = parser.parse_args()

    device = (
        get_device()
        if args.device == "auto"
        else torch.device(args.device)
    )

    start_time = time.perf_counter()

    print(
        "DeepTrace AI - Audio V2 Residual CNN Verification"
    )

    print("=" * 78)
    print(f"Device: {device}")
    print(f"Batch Size: {BATCH_SIZE}")
    print("Fold: holdout_A01")
    print("Evaluation Partition: Excluded")

    verify_statistical_pooling(
        device
    )

    parameter_counts = {}

    for representation in REPRESENTATIONS:
        parameter_counts[
            representation
        ] = verify_representation(
            representation,
            device,
        )

    assert (
        parameter_counts["log_mel"]
        == parameter_counts["lfcc"]
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 78)

    print(
        "Audio V2 Residual CNN Verification Summary"
    )

    print("=" * 78)

    print(
        f"Verified Representations: "
        f"{len(parameter_counts)}"
    )

    print(
        f"Parameters Per Model: "
        f"{parameter_counts['lfcc']:,}"
    )

    print(
        f"Embedding Dimension: "
        f"{EMBEDDING_DIMENSION}"
    )

    print("Equal Model Capacity: PASSED")
    print("CPU Compatibility: PASSED")
    print(f"Device: {device}")
    print("Evaluation Partition Used: False")
    print("Model Checkpoints Written: False")
    print(f"Total Duration: {elapsed:.3f}s")
    print("Audio V2 Residual CNN Verification: PASSED")


if __name__ == "__main__":
    main()