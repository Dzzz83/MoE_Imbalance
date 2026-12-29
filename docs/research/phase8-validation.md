# Phase 8 validation review

**Phase 8 accepted for development.** Keep 50 epochs for exploration.
Advance promising and uncertain candidates to 200 epochs. The same two
methods led both metrics at both budgets on every seed, but their order
changed on Tail. An early Tail gain alone can also disappear. Revisit
100 epochs if future comparisons repeatedly miss late gains.

## Matched validation results

[Published snapshot](https://github.com/Dzzz83/MoE_Imbalance/tree/39909f95ce938f11818a1b7cc876762b79c4be76/managed/experiments)
covers `phase8-screen-v2` (seed 0, 50 epochs, dfcc41f),
`phase8-verification` (adds seeds 1 and 2 at 50) and `phase8-long`
(all three at 200). The latter plans pin e639544. All 30 identities
match on training code digest, recipe and train/validation hashes.
Both budgets use the same CIFAR-100-LT validation split, with fresh
training schedules. LA uses the matching CE predictions.

Balanced accuracy (BA) and macro Tail recall are percentages, ordered
highest first. Parentheses give percentage points relative to CE, computed
before rounding. Means weight seeds equally.

| Epochs | Seed | Metric | Ranking and gain over CE |
| --- | --- | --- | --- |
| 50 | 0 | BA | BS 35.31 (+4.85) → LA 35.03 (+4.57) → CE 30.46 → ROS 25.48 (-4.98) → WCE 16.30 (-14.16) |
| 50 | 0 | Tail | BS 20.96 (+15.66) → LA 14.14 (+8.84) → ROS 5.56 (+0.25) → CE 5.30 = WCE 5.30 (+0.00) |
| 50 | 1 | BA | BS 36.49 (+7.94) → LA 33.00 (+4.45) → CE 28.55 → ROS 24.88 (-3.67) → WCE 17.86 (-10.68) |
| 50 | 1 | Tail | BS 25.00 (+19.44) → LA 16.41 (+10.86) → WCE 8.33 (+2.78) → CE 5.56 = ROS 5.56 (+0.00) |
| 50 | 2 | BA | LA 32.29 (+3.00) → BS 31.70 (+2.41) → CE 29.29 → ROS 26.33 (-2.97) → WCE 17.89 (-11.40) |
| 50 | 2 | Tail | LA 16.92 (+11.11) → BS 15.91 (+10.10) → WCE 12.12 (+6.31) → ROS 6.82 (+1.01) → CE 5.81 |
| 50 | Mean | BA | BS 34.50 (+5.07) → LA 33.44 (+4.01) → CE 29.43 → ROS 25.56 (-3.87) → WCE 17.35 (-12.08) |
| 50 | Mean | Tail | BS 20.62 (+15.07) → LA 15.82 (+10.27) → WCE 8.59 (+3.03) → ROS 5.98 (+0.42) → CE 5.56 |
| 200 | 0 | BA | BS 40.41 (+3.94) → LA 39.35 (+2.89) → CE 36.46 → ROS 30.61 (-5.85) → WCE 26.02 (-10.44) |
| 200 | 0 | Tail | LA 22.47 (+11.62) → BS 20.96 (+10.10) → CE 10.86 → ROS 8.08 (-2.78) → WCE 4.80 (-6.06) |
| 200 | 1 | BA | BS 40.95 (+2.04) → LA 40.19 (+1.28) → CE 38.91 → ROS 28.13 (-10.78) → WCE 25.00 (-13.91) |
| 200 | 1 | Tail | BS 24.49 (+8.84) → LA 23.23 (+7.58) → CE 15.66 → ROS 5.05 (-10.61) → WCE 3.54 (-12.12) |
| 200 | 2 | BA | LA 38.76 (+1.51) → BS 37.52 (+0.27) → CE 37.25 → ROS 31.36 (-5.89) → WCE 28.11 (-9.14) |
| 200 | 2 | Tail | BS 19.95 (+9.34) → LA 18.43 (+7.83) → ROS 12.88 (+2.27) → CE 10.61 → WCE 9.09 (-1.52) |
| 200 | Mean | BA | BS 39.63 (+2.08) → LA 39.44 (+1.89) → CE 37.54 → ROS 30.03 (-7.51) → WCE 26.38 (-11.16) |
| 200 | Mean | Tail | BS 21.80 (+9.43) → LA 21.38 (+9.01) → CE 12.37 → ROS 8.67 (-3.70) → WCE 5.81 (-6.57) |

The BA order held within each seed. The Tail leader switched on seeds
0 and 2. At 200 epochs BS leads LA by only 0.19 points in mean BA and
0.42 in Tail. Three seeds on one split give little basis for preferring
one consistently. Keep both. WCE moved from third to last on mean Tail
and ROS lost its small mean advantage over CE. Neither would advance
on joint performance at either budget. These are development comparisons,
with no official test evaluation.

## Learning behaviour

Mean class recall (%) by group across the three seeds.

| Method | Head 50 → 200 | Medium 50 → 200 | Tail 50 → 200 |
| --- | --- | --- | --- |
| CE | 57.51 → 65.51 | 25.36 → 34.83 | 5.56 → 12.37 |
| ROS | 43.78 → 55.79 | 26.89 → 25.77 | 5.98 → 8.67 |
| WCE | 22.58 → 49.41 | 20.79 → 23.99 | 8.59 → 5.81 |
| LA | 50.56 → 59.99 | 33.93 → 37.01 | 15.82 → 21.38 |
| BS | 49.39 → 59.01 | 33.52 → 38.11 | 20.62 → 21.80 |

Mean BA rose from epoch 100 to 200 for all four trained methods.
WCE's mean final training accuracy rose from 29.87% at the short budget
to 85.28% at the long budget. Its largest recovery was on Head, while
Tail declined. ROS reached 99.30% training accuracy on its sampled
stream at 200 epochs but lagged CE on all three validation groups.
Extra epochs alone did not close either gap.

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

Against the Menon results above, our 200-epoch mean BA is lower by
0.82 points for CE, 2.32 for LA and 4.26 for BS. Ren also reports
weighting and sampling below CE, though our deficits are larger. The
smaller fitting pool, sparse validation support and recipe differences
limit comparison. The group and training curves above describe the gaps
without isolating their causes.

## Acceptance evidence

- **Data and arithmetic.** Both real development checks passed. Fit and
  validation sizes were 9,928 and 2,478 for CIFAR-10-LT and 8,716 and
  2,131 for CIFAR-100-LT. Three CPU updates per trainable method exercise
  the pipeline. No score from this check is a research result.
- **Recovery.** In a synthetic CPU run, stopping after epoch 5 and
  resuming produced the same final weights as uninterrupted training
  through epoch 10. Local Git and simulated assets exercised log pushes,
  retry and reuse. The live [screening log](https://github.com/Dzzz83/MoE_Imbalance/blob/39909f95ce938f11818a1b7cc876762b79c4be76/managed/experiments/phase8-screen-v2/training.log)
  records the CE pause at 5 and resumes after 5 and 10. Its history
  contains epochs 1–50 exactly once. The later screening timing record
  lists CE reuse followed by LA, ROS, WCE and BS publication in order.
- **Integrity.** All 24 training histories have consecutive epochs,
  finite losses and 69 updates per epoch. All 30 evaluations are complete.
  Published record hashes matched the files and prediction hashes matched
  their asset manifests. Checkpoints are listed for each trained fit.
  This review did not download release binaries or repeat training.
- **Cost.** On Tesla T4 the 10-batch diagnostic benchmark measured
  3.16% overhead. Peak reported GPU memory was 356.2 MiB. Mean training
  time by method ranged from 330–336 seconds at 50 epochs and
  1,320–1,335 seconds at 200. The two long sessions recorded about
  197 seconds of checkpoint writes and 482 seconds of publication
  combined, about 4.3% of training time together. These are component
  timings, not total notebook runtime. The initial CE session lacks
  separate publication timings. No substantial unexplained slowdown
  was apparent.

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
