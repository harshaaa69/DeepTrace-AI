from importlib.metadata import version

import cv2
import librosa
import matplotlib
import numpy
import pandas
import scipy
import sklearn
import soundfile
import torch
import torchvision
from PIL import Image
from pytorch_grad_cam import ScoreCAM


def main():
    packages = [
        "torch",
        "torchvision",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "opencv-python",
        "pillow",
        "librosa",
        "soundfile",
        "matplotlib",
        "grad-cam",
    ]

    print("DeepTrace AI - Dependency Verification")
    print("=" * 60)

    for package in packages:
        print(f"{package:<25} {version(package)}")

    print("=" * 60)
    print("Score-CAM Import: PASSED")
    print("Image Processing Imports: PASSED")
    print("Audio Processing Imports: PASSED")
    print("Deep Learning Imports: PASSED")
    print("Dependency Verification: PASSED")


if __name__ == "__main__":
    main()