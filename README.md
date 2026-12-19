# Hong Kong Skyline Patch Reconstruction with Conditional Flow Matching

U-Net Flow Matching for square-patch reconstruction, with optional Transformer
context encoding and FiLM conditioning, plus a nearest-neighbour baseline.

## Environment Setup

Run all commands from the project root in Ubuntu/WSL:

```bash
conda env create -f environment.yml
conda activate comp3057
```

Tested with Python 3.11 and PyTorch 2.9.1 / CUDA 12.6. An NVIDIA GPU is recommended.

## Dataset and trained models

- Dataset on Hugging Face: https://huggingface.co/datasets/AhiruNeko/Wikimedia-Hong-Kong-skylines/tree/main
- Trained models on Hugging Face: https://huggingface.co/AhiruNeko/COMP3057-Patch-Reconstruction/tree/main

Download `wikimedia.tar.gz` to the project root and extract it:

```bash
mkdir -p dataset
tar -xzf wikimedia.tar.gz -C dataset
```

This creates `dataset/wikimedia/` with 278 photographs and `sources.csv`.
Retain the CSV for attribution and licences. Original source:
[Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Hong_Kong_skylines_(Hong_Kong_Island)).

Save the downloaded models wherever you prefer. Replace the `path/to/model/`
placeholders below with your actual checkpoint paths.

## Train

The following commands use the reported training mask sizes (32 and 64 pixels).
Defaults use 100 epochs, batch size 16, seed 42, and longest-side resizing to 256.

```bash
# Basic
python train.py --config config/train/default.yaml --data-config config/data/default.yaml \
    --data-set 'mask_sizes=[32,64]' --use-transformer false --use-film false

# Transformer only
python train.py --config config/train/default.yaml --data-config config/data/default.yaml \
    --data-set 'mask_sizes=[32,64]' --use-transformer true --use-film false

# FiLM only
python train.py --config config/train/default.yaml --data-config config/data/default.yaml \
    --data-set 'mask_sizes=[32,64]' --use-transformer false --use-film true

# Both modules
python train.py --config config/train/default.yaml --data-config config/data/default.yaml \
    --data-set 'mask_sizes=[32,64]' --use-transformer true --use-film true
```

If GPU memory is insufficient, append
`--set training.batch_size=4 validation.batch_size=4`.
Weights, logs and curves are saved to `outputs/train/<variant>/<timestamp>/`.

## Evaluate

Evaluate a checkpoint; repeat for each model using the same test settings:

```bash
python eval.py --config config/eval/default.yaml \
    --set checkpoint=path/to/model/model.pt
```

Defaults evaluate masks of 32, 64, 96 and 128 pixels with 16 Euler steps and
seed 42. Results in `outputs/eval/` include masked-region MSE, standard deviation,
and comparison images. Metrics use RGB values in `[-1,1]`. Preserve the original
dataset files and filenames to reproduce the test split.

Measure parameter count, inference time and peak GPU memory:

```bash
python eval_cost.py --config config/eval_cost/default.yaml --set \
    checkpoints.basic=path/to/model/basic/model.pt \
    checkpoints.transformer=path/to/model/transformer/model.pt \
    checkpoints.film=path/to/model/film/model.pt \
    checkpoints.transformer_film=path/to/model/transformer_film/model.pt
```

Results are saved to `outputs/eval_cost/`. Timing uses one pass without warmup;
ms/example is amortized batch time. For newly trained weights, replace the
checkpoint paths in these commands with the corresponding `best.pt` paths.

## Interactive demo

```bash
python ui.py --config config/ui/default.yaml --set \
    methods.basic.checkpoint=path/to/model/basic/model.pt \
    methods.module1.checkpoint=path/to/model/transformer/model.pt \
    methods.module2.checkpoint=path/to/model/film/model.pt \
    methods.both.checkpoint=path/to/model/transformer_film/model.pt
```

Open `http://127.0.0.1:7860`. Upload a photograph or select a test image, choose
a method and square mask, then reconstruct. The UI also displays enlarged patches
and a slider for inspecting sampling steps. Control changes are saved to the
supplied UI configuration.

**Each UI startup clears `outputs/ui`; save any examples elsewhere first.**
