import platform
import sys

import torch
import torchvision


def main():
    print("DeepTrace AI - Environment Verification")
    print("=" * 50)
    print(f"Python Version: {platform.python_version()}")
    print(f"Operating System: {platform.system()}")
    print(f"Architecture: {platform.machine()}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Torchvision Version: {torchvision.__version__}")
    print(f"MPS Built: {torch.backends.mps.is_built()}")
    print(f"MPS Available: {torch.backends.mps.is_available()}")
    print(f"CUDA Available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Selected Device: {device}")

    try:
        matrix_a = torch.randn(512, 512, device=device)
        matrix_b = torch.randn(512, 512, device=device)
        result = torch.matmul(matrix_a, matrix_b)

        print(f"Output Shape: {tuple(result.shape)}")
        print(f"Output Device: {result.device}")
        print("Tensor Operation: PASSED")

    except Exception as error:
        print(f"Tensor Operation: FAILED - {error}")
        sys.exit(1)

    print("=" * 50)
    print("Environment Verification: PASSED")


if __name__ == "__main__":
    main()