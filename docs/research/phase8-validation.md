# Phase 8 validation review

**Decision pending.** Local checks establish whether the code behaves as
expected on the inputs exercised. Only the [Kaggle validation sequence](../../README.md#validate-the-screening-workflow)
can establish live recovery, costs and baseline performance.

## Published reference points

Use these CIFAR-100-LT ResNet-32 results to investigate unexpected gaps.
Both papers use a head-to-tail ratio of 100, equivalent to our retained
minimum-to-maximum ratio of 0.01. The papers use test evaluation.
Our development split holds back 2,131 examples from the retained training
pool, leaving 8,716 for fitting. It has unequal validation support.
Compare macro recall across classes, never raw validation accuracy against
balanced test accuracy. Neither table supplies a target for our rarest
33 classes.

| Source | Reported setting | CIFAR-100-LT reference |
| --- | --- | --- |
| [Menon et al., Table 3, §6.2 and Appendix D](https://arxiv.org/pdf/2007.07314#page=9) | Five trials, 200 epochs, batch 128, momentum SGD, crop and flip, learning rate drops at epochs 160 and 180 | Balanced accuracy of 38.36% for CE, 41.76% for post-hoc LA and 43.89% for adjusted training loss at strength 1. Converted from balanced error by subtracting from 100%. |
| [Ren et al., Table 2 and training details](https://arxiv.org/pdf/2007.10740#page=7) | End-to-end training for 13,000 updates, batch 512, Nesterov SGD with warmup and cosine decay | Top-1 accuracy of 45.3% for CE, 42.3% for class-balanced weighting and 42.6% for class-balanced sampling. |

The strength-one training loss uses the same logit shift as BS up to a
class-independent constant. Ren's weighting and sampling results give
context for WCE and ROS. Their combined BALMS method includes additional
components and cannot stand in for standalone BS. Even CE differs by
6.94 percentage points between these references. Training budgets, sampling,
augmentation and evaluation all need checking before interpreting any gap.
Our 50-epoch run has 3,450 updates and our 200-epoch run has 13,800, using
batch 128, ordinary momentum SGD and a warmup followed by cosine decay.

Sources checked 2026-12-27. No local trained-model comparison is available yet.

## Acceptance evidence

- **Data and arithmetic.** Both real development checks passed. Fit and
  validation sizes were 9,928 and 2,478 for CIFAR-10-LT and 8,716 and
  2,131 for CIFAR-100-LT. Three CPU updates per trainable method exercise
  the pipeline. No score from this check is a research result.
- **Recovery.** In a synthetic CPU run, stopping after epoch 5 and
  resuming produced the same final weights as uninterrupted training
  through epoch 10. Local Git and simulated assets exercised log pushes,
  retry and reuse. Live GitHub and Kaggle recovery remain unverified.
- **Performance.** Record the GPU model, measured diagnostic overhead,
  peak memory, checkpoint and publication times. Investigate unexplained
  overhead separately from data loading and time waiting for a relaunch.
- **Baseline review.** Record the source revision and experiment names,
  check learning curves and group recall, then compare the five baselines
  at both budgets. Record reversals and whether they would have changed
  which methods advance. Expand to matched seeds 1 and 2 if unclear.
  Single-seed evidence is preliminary. No baseline ranking has been established.

Keep 50 epochs exploratory. Advance promising or uncertain methods to 200
epochs. Evaluate 100 epochs if early results repeatedly miss gains. Keep
the official test set reserved for frozen final evaluation.

## Local test evidence

After cleanup, all 103 tests passed with normal CPU scheduling, including
the two multi-worker cases. This run did not reproduce the earlier clock
assertion.

Before test cleanup, the suite included an archived Stage B test that
compared the redesigned model source with an older digest. The historical
study tests were removed from the active suite. The [archived workflow](https://github.com/Dzzz83/MoE_Imbalance/blob/4b7df64abd8b4f5bc945a7f29b703887b51b81c7/docs/OT_ABLATION.md)
preserves the original integrity check.

PyTorch raised an internal non-monotonic clock assertion during worker
startup in `test_streams_and_consumed_draws[2]`. The focused suite also
encountered it in `test_recovery[2-ce]`, which passed on a separate retry.
Both tests passed together using the following Linux command. PyTorch
warned about running two workers on a single core. This isolates the
observed failure without establishing its underlying hardware cause.

```bash
taskset --cpu-list 0 .venv/bin/python -m pytest -q 'tests/test_phase4.py::test_streams_and_consumed_draws[2]' 'tests/test_phase4.py::test_recovery[2-ce]'
```
