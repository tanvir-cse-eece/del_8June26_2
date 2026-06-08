# Experiment Plan

## Primary Questions

1. Does joint multi-source training improve macro-F1 over independent
   single-source training when only 10% of each real dataset is available?
2. Does the spectral branch improve domain robustness relative to a time-only
   encoder?
3. Does supervised contrastive regularization improve calibration and
   low-data performance?
4. What physical batch size maximizes L4 throughput while remaining below the
   configured 94% peak-memory ceiling?

## Required Runs

Run at least three seeds for each row:

| Run | Time branch | Frequency branch | Contrastive loss |
|---|---:|---:|---:|
| Time-CNN baseline | yes | no | no |
| ST encoder ablation | yes | yes | no |
| RealRF-10 proposed | yes | yes | yes |
| Frequency-only | no | yes | yes |

Use:

```bash
python scripts/run_matrix.py --config configs/train/l4.yaml
```

For publication-quality uncertainty, change `seed` to three predetermined
values and report mean plus standard deviation. Do not select seeds based on
performance.

## Metrics

Report for each source:

- accuracy;
- balanced accuracy;
- macro-F1;
- weighted F1;
- expected calibration error;
- examples per second;
- peak GPU memory;
- average GPU utilization and power.

Primary ranking metric: mean of per-source macro-F1 values. Do not pool all
predictions into one global accuracy because source label spaces differ.

## Additional Transfer Test

For each target source:

1. Pretrain the encoder on the other two sources.
2. Freeze the encoder.
3. Train only a target head with 1%, 5%, and 10% of the target training split.
4. Compare against a target-only encoder trained from scratch.

This test is the clearest evidence that the shared representation transfers
across RF domains. The current core code supports source selection and frozen
encoder experiments with a small configuration extension; complete these runs
before claiming cross-source generalization.

## Statistical Reporting

- Three fixed seeds minimum.
- Mean and standard deviation for every primary metric.
- Paired comparison across seeds for the proposed model versus the strongest
  ablation.
- State that INRIA splits are temporal windows from one recording per device.
- State all source licenses and the exact 10% selection unit.

## Result Gate

Do not submit the manuscript until:

- all manifests verify;
- all three full source preparations finish;
- the L4 batch tuner completes;
- every required run has a checkpoint and metrics file;
- results are reproduced from a clean process;
- tables in `paper/main.tex` contain measured values rather than placeholders.

