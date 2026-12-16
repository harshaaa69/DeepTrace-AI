# DeepTrace AI

## Multimodal Deepfake Detection and Explainable Digital Forensics System

DeepTrace AI is an academic major project designed to detect manipulated images, videos and AI-generated speech using media-specific deep learning models.

## Proposed Architecture

| Media | Model | Explainability |
| --- | --- | --- |
| Image | EfficientNet-B0 | Score-CAM |
| Video | EfficientNet-B0 + BiLSTM | Score-CAM on selected frames |
| Audio | Mel-Spectrogram + 2D CNN | Spectrogram and segment-level analysis |

## Technology Stack

- Frontend: Next.js, React, TypeScript, Tailwind CSS
- Backend: Python 3.12, FastAPI
- Database: PostgreSQL
- Deep Learning: PyTorch, Torchvision
- Media Processing: OpenCV, FFmpeg, Librosa
- Explainable AI: Score-CAM

## Project Objectives

- Detect manipulated images, videos and audio.
- Provide interpretable visual predictions.
- Identify suspicious video frames and timestamps.
- Generate digital forensic assessment reports.
- Evaluate performance on unseen media inputs.

## Development Environment

- Python 3.12
- Node.js
- PostgreSQL
- FFmpeg
- Git and GitHub
- Visual Studio Code

## Project Status

Under development. Proposed models are subject to training, testing and validation.

## Disclaimer

DeepTrace AI provides preliminary digital forensic assessments and should not be considered conclusive proof of media authenticity.
