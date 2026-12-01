# C3P-dar: Conditional Poisson Point Processes for Image-to-Radar Generation

This repository contains the code accompanying the article **C3P-dar:
Conditional Poisson Point Processes for Image-to-Radar Generation**.

> **Provisional release:** This is a temporary code release accompanying the
> article. A revised and expanded release will be available soon.

## Code contributors

This code was developed jointly by
**Lorenz Hermann Huber** ([lorenz.h.huber@campus.tu-berlin.de](mailto:lorenz.h.huber@campus.tu-berlin.de))
and **[Jonas Neuhöfer](https://github.com/JonasNeuhoefer)** ([jonas.neuhoefer@aumovio.com](mailto:jonas.neuhoefer@aumovio.com)).

## Pretrained models

Checkpoints are available on [Hugging Face](https://huggingface.co/LorenzHuber/C3P-dar).

## Setup

Requires Python 3.12. Install [PyTorch and torchvision](https://pytorch.org/get-started/locally/)
for your hardware; our experiments used PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.4.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Install PyTorch and torchvision before continuing.
python -m pip install -r requirements-notebook.txt
python -m pip install -e .
```

For training and evaluation, also install `requirements.txt`. For inference without
Jupyter, use `requirements-inference.txt` instead of `requirements-notebook.txt`.

The RadarGen baseline and preprocessing use [RadarGen](https://github.com/tomerborreda/RadarGen)
and its dependencies:

```bash
git submodule update --init --recursive
```

## Introductory notebook

[notebooks/introduction.ipynb](notebooks/introduction.ipynb) demonstrates preprocessing outputs,
predicted intensity and marks, and radar point-cloud sampling on a MAN TruckScenes example.
It includes preprocessed data and downloads the C3P-dar-Dv3 weights from Hugging Face.

```bash
python -m jupyterlab notebooks/introduction.ipynb
```

The notebook was run on an NVIDIA GH200 with PyTorch 2.5.1.

## Planned improvements for future releases

- [ ] Sample continuous coordinates uniformly within each grid cell, retaining Poisson
  counts per cell. This gives exact sampling of the grid's piecewise-constant intensity
  and removes cell-center quantization.
