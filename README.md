# TTT_GHRN

This repository provides a PyTorch implementation that combines the GHRN graph anomaly detection backbone with SADOS-style test-time adaptation. 

## Citation

## Citation

```bibtex
@inproceedings{xiao2026testtime,
  title     = {Test-Time Graph Anomaly Detection via Shifted Augmentation with Dynamic Objective Scheduling},
  author    = {Xiao, Chunjing and Fan, Ruobing and Zhao, Tian and Zhou, Fan and Tang, Chong and Ma, Ying},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Datasets

The repository provides YAML configurations for the following graph anomaly detection datasets:

- [Amazon](https://github.com/YingtongDou/CARE-GNN)
- [Reddit](https://github.com/blacksingular/GHRN) 
- [Questions](https://github.com/squareRoot3/Rethinking-Anomaly-Detection)
- [T-Finance](https://github.com/squareRoot3/Rethinking-Anomaly-Detection)
- [T-Social](https://github.com/zaczeng816/BWGNN)
- [Tolokers](https://github.com/squareRoot3/Rethinking-Anomaly-Detection)
- [Weibo](https://github.com/squareRoot3/Rethinking-Anomaly-Detection)
- [YelpChi](https://github.com/YingtongDou/CARE-GNN)

Dataset splits and preprocessing options are configured in `configs/*.yaml`.

## Environment

Python 3.10 or later and a PyTorch build compatible with your hardware are recommended. Install dependencies from the repository root:

```bash
pip install -r requirements.txt
```

The implementation does not require DGL. `pymetis` is used for the optional density-based graph split.

## Usage

Run commands from the project root.

### Source pretraining

For example, to pretrain on Amazon using a GPU:

```bash
python -m experiments.pretrain --config configs/amazon.yaml --device cuda
```

This stage trains a baseline BWGNN, constructs the refined graph, and trains the GHRN detector. Configuration files control the dataset, model, split, and training hyperparameters.

### Test-time adaptation

After pretraining, run SADOS adaptation with the same configuration:

```bash
python -m experiments.adapt_sados --config configs/amazon.yaml --device cuda
```

The adaptation stage reports AUROC, AUPRC, and F1 for each round. Target labels are used for metric reporting only; they are not used for graph pruning, gradient updates, or checkpoint selection.

### Experiment scripts

The `scripts/` directory contains shell scripts for pretraining, adaptation, baseline comparisons, ablations, and sensitivity experiments. The `experiments/` package also includes utilities for comparing backbones, inspecting reliable samples, and evaluating source-only models.

For a short pipeline smoke run, pass `--baseline-epochs 1 --epochs 1` to pretraining and `--epochs 1` to adaptation. These settings are intended only to check execution and do not represent trained results.

## Outputs

Generated artifacts are organized as follows:

- `checkpoints/<dataset>/bwgnn_baseline_<split>_seed<seed>.pt`: source-trained BWGNN baseline.
- `checkpoints/<dataset>/ghrn_source_<split>_seed<seed>.pt`: source GHRN model and saved refined graph.
- `checkpoints/<dataset>/sados_ghrn_tta_<split>_seed<seed>.pt`: test-time adapted model.
- `logs/csv/`: per-epoch baseline, GHRN, and adaptation metrics.
- `ablations/results/`: ablation metrics and, where applicable, prediction histories.

## Evaluation and tests

Run the unit checks from the project root:

```bash
python -m unittest discover -s tests -v
```

