# SADOS

This project combines the original GHRN graph backbone with the SADOS
adaptation code from TTT1. The implementation is pure PyTorch and does not
import the modified implementation in `GHRN_Reddit`.

## Setup

Python 3.10+ and a PyTorch build suitable for your GPU are recommended:

```bash
pip install -r requirements.txt
```

No DGL installation is required. `pymetis` is needed for the optional
density split. `data/raw/amazon.mat` is included. The seven other dataset
configs need their corresponding raw graph files.

## Run

From this project directory:

```bash
python -m experiments.pretrain --config configs/amazon.yaml --device cuda
python -m experiments.adapt_sados --config configs/amazon.yaml --device cuda
```

For a brief pipeline check, use `--baseline-epochs 1 --epochs 1` on the
pretraining command and `--epochs 1` on adaptation. These runs do not
represent trained results.

Each TTA round prints test AUROC, AUPRC and F1. Target labels are used only
for reporting, never for PA pruning, gradient updates or checkpoint
selection. The default TTA mode adapts on test nodes.

## Outputs

- `checkpoints/<dataset>/bwgnn_baseline_<split>_seed<seed>.pt`
- `checkpoints/<dataset>/ghrn_source_<split>_seed<seed>.pt`
- `checkpoints/<dataset>/sados_ghrn_tta_<split>_seed<seed>.pt`
- Separate baseline, GHRN and TTA CSV histories in `logs/csv`.

Run `python -m unittest discover -s tests -v` for unit checks.

Original references: [GHRN paper](https://blacksingular.github.io/papers/www23-GHRN.pdf)
and [official implementation](https://github.com/blacksingular/GHRN).
