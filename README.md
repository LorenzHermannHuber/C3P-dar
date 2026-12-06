# C3P-dar: Conditional Poisson Point Processes for Image-to-Radar Generation

This repository contains the code accompanying the article **C3P-dar:
Conditional Poisson Point Processes for Image-to-Radar Generation**.

> **Provisional release:** This is a temporary code release accompanying the
> article. A revised and expanded release will be available soon.

## Code contributors

This code was developed jointly by
**Lorenz Hermann Huber** ([lorenz.h.huber@campus.tu-berlin.de](mailto:lorenz.h.huber@campus.tu-berlin.de))
and **[Jonas Neuhöfer](https://github.com/JonasNeuhoefer)** ([jonas.neuhoefer@aumovio.com](mailto:jonas.neuhoefer@aumovio.com)).

## Links

- Paper: TODO
- [Pretrained models](https://huggingface.co/LorenzHuber/C3P-dar)
- [MAN TruckScenes](https://www.man.eu/truckscenes)
- [RadarGen](https://github.com/tomerborreda/RadarGen)

## Pretrained models

Checkpoints are available on [Hugging Face](https://huggingface.co/LorenzHuber/C3P-dar).

```bash
python scripts/download_checkpoints.py c3pdar_resnet50 c3pdar_dv3 c3pdar_dit
```

Weights and matching inference configs are saved in `checkpoints/C3P-dar/`.
The DiT command also downloads DC-AE.

For training initialization:

```bash
python scripts/download_checkpoints.py resnet50 dinov3 sana dcae
```

Files are saved at the paths referenced by the training configs.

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

## Introductory notebook

[notebooks/introduction.ipynb](notebooks/introduction.ipynb) demonstrates preprocessing outputs,
predicted intensity and marks, and radar point-cloud sampling on a MAN TruckScenes example.
It includes preprocessed data and downloads the C3P-dar-RN50 weights from Hugging Face.

```bash
python -m jupyterlab notebooks/introduction.ipynb
```

The RN50 example was run on CPU with PyTorch 2.5.1.

## Usage

### Preprocessing setup

Raw-data preprocessing requires UniDepth, UFM, and UniCeption. Initialize the nested
submodules and install the dependencies following [RadarGen’s setup](https://github.com/tomerborreda/RadarGen/blob/20362b1145f462b5c8721f7916ab2fc61d400aea/environment_setup.sh);
adapt its Python/PyTorch versions to the environment above. These dependencies are not needed for the notebook.

```bash
git submodule update --init --recursive
# Set dataset_dir and output_root in configs/preprocessing/truckscenes.yaml.
python -m c3pdar.data.create_hdf5_dataset_scene
```

### Inference

CLI generation and evaluation use the RadarGen submodule. Inputs are preprocessed HDF5 samples;
use `--data-root` to override `data/truckscenes_preprocessed/`.

```bash
git submodule update --init third_party/RadarGen
python scripts/generate.py checkpoints/C3P-dar/c3pdar_resnet50.pth \
    --config checkpoints/C3P-dar/c3pdar_resnet50.yaml \
    --name resnet50 --draws 3 --batch-size 1
```

Predicted fields and sampled clouds are saved in `.eval_raw/resnet50/`.

### Training

Set `data.root` in the training config and download its initialization weights.

```bash
python scripts/train.py configs/resnet50.yaml --name resnet50 --devices 1
```

Run configs, checkpoints, and logs are saved in `outputs/resnet50/`.

### Evaluation

```bash
python scripts/evaluate.py resnet50 --draws 3
```

Generation and evaluation use validation keyframes by default. Metrics are saved in `.eval_metrics/`
and include [RadarGen's reference metrics](https://github.com/tomerborreda/RadarGen/tree/20362b1145f462b5c8721f7916ab2fc61d400aea/evaluation).
Downstream detection (`scripts/detect.py`) additionally requires OpenPCDet, spconv, the TruckScenes
devkit, and the separately supplied VoxelNeXt checkpoint.

## Planned improvements for future releases

- Sample continuous coordinates uniformly within each grid cell, retaining Poisson
  counts per cell. This gives exact sampling of the grid's piecewise-constant intensity
  and removes cell-center quantization.
