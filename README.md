# Denoiser Speech Enhancement

A professional speech enhancement application using Facebook's Denoiser pretrained model and a U-Net architecture. This project provides a web interface to upload noisy audio and receive an enhanced, clean version.

## Features

- **Fully Offline**: The model weights and page assets are in this repository. No API, no downloads at runtime, and audio never leaves your computer.
- **Speech Enhancement**: Uses Facebook's Denoiser (`dns64`) for high-quality speech reconstruction.
- **Fallback Mode**: Automatically falls back to traditional noise reduction if the deep learning model is unavailable.
- **Visual Analytics**: Generates waveform comparisons and spectrograms for visual verification.
- **Metrics**: Calculates noise reduction percentages and quality scores.

## Project Structure

```
NNDL/
├── app.py              # Flask server and enhancement logic
├── data_loader.py      # Utility for loading audio datasets
├── requirements.txt    # App dependencies
├── requirements-training.txt # Extra dependencies for U-Net training only
├── models/
│   ├── dns64_fp16.pt   # Denoiser weights (half precision)
│   └── unet_model.py   # U-Net architecture implementation
├── utils/
│   ├── audio_processor.py # STFT/ISTFT and normalization
│   └── data_generator.py  # Keras sequence generator for training
├── static/             # Static assets (CSS, JS, images)
└── templates/          # HTML templates
```

## Installation

1. Clone the repository.
2. Install the required dependencies (Python 3.12+; internet is needed only for this step):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # fish: source .venv/bin/activate.fish
   pip install -r requirements.txt
   ```

## Usage

1. Start the Flask server:
   ```bash
   python app.py
   ```
2. Open your browser and navigate to `http://localhost:5000`.
3. Upload a `.wav`, `.mp3`, or `.m4a` file to enhance the speech.

## Technical Details

The project utilizes:
- **Facebook Denoiser**: For state-of-the-art speech enhancement.
- **PyTorch**: For neural network inference.
- **Librosa**: For audio processing and analysis.
- **Flask**: For the web application backend.
- **TensorFlow**: For custom model building and data generation (training code only, not used by the app).

The Denoiser model and weights are by Facebook Research, licensed CC-BY-NC 4.0 (non-commercial use).
