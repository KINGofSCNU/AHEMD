# AHEMD

Clean reference implementation of the core model and training pipeline from:

> **From Oracle to Edge: Topology-Preserving Hybrid System Distillation for
> Edge-Deployed Unimodal Motor Imagery Decoding**
>
> Houwen Long, Lufeng Feng, and Weiwei Ding

AHEMD uses paired EEG and fNIRS during training, but retains only a compact
fNIRS model for inference. Its main components are:

- **Source Oracle Network (SON):** a multimodal EEG-fNIRS teacher;
- **Neuro-Coupling Module (NCM):** dynamic cross-modal feature coupling;
- **Target Edge Network (TEN):** the fNIRS-only inference model;
- **Topology-Preserving Relational Alignment (TPRA):** transfers sample
  relations instead of requiring pointwise cross-modal feature matches;
- **Target-aware feedback:** adapts the Oracle to the current TEN learning
  bottlenecks.

## Implementation note

This repository contains a cleaned, reorganized, and corrected
post-publication implementation of the core model and training pipeline. It is
intended primarily as a reference implementation and project showcase.

The results in the published paper were obtained using an earlier research
codebase. Due to subsequent bug fixes, code refactoring, and implementation
improvements, results produced by this repository may differ from those
reported in the paper. This repository should therefore **not** be treated as
an exact reproduction package for the published experiments.

The historical research scripts, reported checkpoints, processed datasets, and
paper files are intentionally not distributed in this repository.

## Repository structure

```text
config.py              Dataset shapes and training configuration
data_loader.py         Subject-wise splitting and data loading
models/                SON, TEN, NCM, Transformer, and baseline modules
losses/                AHEMD distillation and TPRA losses
training.py            Shared training and target-aware feedback steps
train_oracle.py        Train SON and unimodal Oracle ablations
train_ahemd.py         Train AHEMD/TEN variants
train_baselines.py     Train the selected comparison models
evaluate.py            Evaluate a supplied checkpoint
tests/                 Synthetic smoke tests
```

## Environment

The code has been checked with Python 3.9 and PyTorch 2.5.1.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Data layout

Datasets are not included. The loaders expect the following arrays:

```text
data/
├── data_MIND/
│   └── processed/
│       ├── train_eeg.npy
│       ├── train_nirs.npy
│       ├── train_labels.npy
│       └── train_subjects.npy
└── data_HYGRIP/
    └── processed/
        ├── train_eeg.npy
        ├── train_nirs.npy
        ├── train_labels.npy
        └── train_subjects.npy
```

The first dimension of every array must represent trials. EEG and fNIRS arrays
use `(trials, channels, time)`, while labels and subject identifiers are
one-dimensional.

## Training

Train a multimodal Oracle:

```bash
python train_oracle.py --dataset MIND --variant 6
python train_oracle.py --dataset HYGRIP --variant 6
```

Train the full AHEMD/TEN path with a supplied Oracle checkpoint:

```bash
python train_ahemd.py \
  --dataset MIND \
  --variant 3 \
  --oracle-checkpoint checkpoints/runs/son_mind_seed2021.pth
```

Variants 1 and 2 expose the main distillation ablations:

```bash
python train_ahemd.py --dataset HYGRIP --variant 1 \
  --oracle-checkpoint path/to/oracle.pth
python train_ahemd.py --dataset HYGRIP --variant 2 \
  --oracle-checkpoint path/to/oracle.pth
```

New training defaults to the corrected protocol, which:

- keeps held-out subjects out of target-aware feedback;
- preserves the differentiable meta-gradient through the temporary TEN update;
- applies HYGRIP augmentation only to training samples;
- uses a shared subject split for new model comparisons.

## Evaluation

Evaluation requires an explicit checkpoint:

```bash
python evaluate.py \
  --model ten \
  --dataset HYGRIP \
  --protocol corrected \
  --checkpoint path/to/ten_checkpoint.pth
```

Supported model names are `ten`, `son`, `v1`, `v2`, `v4`, `v5`, `eegnet`,
and `m2nn`.

## Validation

The smoke tests cover dynamic sequence lengths and the differentiable
target-aware feedback path. Dataset-dependent checks are skipped when the
private arrays are unavailable.

```bash
python -m unittest discover -s tests -v
python -m compileall -q config.py data_loader.py training.py models losses
```

## Scope

This repository presents the learning architecture and corrected training
logic. It does not claim device-level edge benchmarks: latency, energy,
memory, parameter-count comparisons, and real-device deployment remain
separate validation tasks.
