# Environment Setup

The supported one-click Windows package is provided separately from this source repository when third-party redistribution requirements are satisfied.

## Development

1. Install 64-bit CPython 3.13, Git, FFmpeg/ffprobe, and a compatible NVIDIA driver.
2. Create a virtual environment in the project root: `py -3.13 -m venv .venv313`.
3. Install the PyTorch and TorchVision CUDA 12.8 wheels that match your GPU/driver from the official PyTorch instructions: https://pytorch.org/get-started/locally/ .
4. Install the packages in `requirements.txt` and resolve optional dependencies listed in `THIRD_PARTY.md`.
5. Obtain the Lada v0.11.0 runtime if using a development environment and set `LADA_HOME` to its installation directory. This variable is unnecessary inside the staged portable layout.
6. Install FFmpeg/ffprobe and ensure they are on `PATH`.
7. Obtain the three core model files listed in `models/pretrained/README.md` from their permitted upstream distribution and place them under `models/pretrained/`.
8. Run `python -m lab.cli doctor --deep` and `python -m lab.gui`.

The project scripts expect their runtime dependencies and model files to be supplied by the user. Dataset, media, and model weights are intentionally not tracked in this repository. Never commit personal media or credentials.