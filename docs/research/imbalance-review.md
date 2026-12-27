# Where the CIFAR-100-LT gains come from

The strongest repeatable direction in the assignment study was class balancing. The incremental value of choosing *which* examples to emphasize within each class was small. This evidence supports changing the research question. It leaves the trainable-backbone C1 comparison open.

## Evidence

Three-seed means in percent. I averaged the saved per-seed metrics for seeds 0–2, using the original 30 Tail classes (fewer than 20 retained images). Compare rows within each block. The historical evaluation, classifier continuations and C2 feature fits have different protocols. The historical scores are already published and the test set should stay closed during development.

| Study and condition | Balanced | Head | Medium | Tail |
|---|---:|---:|---:|---:|
| Historical baseline | 38.64 | 65.87 | 37.01 | 8.78 |
| Historical class balancing | 38.99 | 65.75 | 37.65 | 9.34 |
| Historical Sinkhorn | 38.98 | 65.76 | 37.61 | 9.34 |
| Assignment start | 36.99 | 62.86 | 34.57 | 9.63 |
| Assignment class balancing | 38.46 | 60.50 | 37.65 | 13.70 |
| Assignment prototype OT | 38.71 | 60.64 | 37.89 | 14.07 |
| Assignment strong OT | 38.50 | 60.58 | 37.68 | 13.70 |
| Assignment easy weighting | 38.78 | 60.40 | 37.70 | 14.81 |
| Matched Stage B easy rank | 38.73 | 60.41 | 37.55 | 14.81 |
| C2 real class balancing | 37.75 | 61.27 | 36.90 | 11.30 |
| C2 duplicate class balancing | 37.89 | 61.02 | 37.09 | 11.85 |
| C2 SMOTE class balancing | 37.62 | 61.62 | 36.51 | 10.93 |
| C2 SMOTE OT | 37.74 | 61.43 | 36.54 | 11.48 |

Sources in local Git are the historical tag `archive/2026-12-26/prototype-weighting-results` under `runs`, and commits `0d4cf3e`, `451349a`, `bfe976e` under `reports/runs/seed{0,1,2}`. Use metrics.json and the assignment class-balanced starting_metrics.json. The historical classifier learning rate was 0.00002 versus 0.002 for assignment. Both the training population and evaluation changed, so this comparison cannot isolate a learning-rate effect.

- Class-balanced continuation versus start gained 0.47/1.23/2.72 balanced points and 1.11/2.78/8.33 Tail points. This includes extra optimization. Compare against a same-budget unweighted continuation to isolate balancing.
- OT versus class balancing gained 0.007/0.073/0.652 balanced points and 0/0/1.11 Tail points. The [audit](https://github.com/Dzzz83/MoE_Imbalance/blob/51c7829d505143bd556ff1f3038b6559751e3428/reports/weight_audit.json) shows 7/4/6 active Tail classes. Two clusters of five real samples are impossible for many classes. The highest-weight quarter averaged 14.5/16.9/15.0 confidence percentile points above its class mean on active classes. This is an association. Shared classifier competition can affect inactive classes indirectly.
- Easy rank versus class balancing changed Tail recall by −1.11/+3.33/+1.11 points. Only classes 74, 85 and 70 changed recall, respectively. Class 85 had one development example. Its seed-1 flip contributed +0.333 balanced and +1.111 Tail points to the three-seed means. All other changes together contributed about −0.066 balanced points and zero Tail points. This is a sensitivity calculation with fixed denominators. The [split](https://github.com/Dzzz83/MoE_Imbalance/blob/51c7829d505143bd556ff1f3038b6559751e3428/reports/split/split.json) contains 51 Tail images across 15 singleton, nine two-image and six three-image classes.
- [C2](https://github.com/Dzzz83/MoE_Imbalance/blob/bfe976ed08c30c691f45c386cfb83c6fc036a18b/reports/readable_report.json) failed all three claim screens. SMOTE OT trailed its shuffle mean by 0.138 balanced points. Interpolation stays inside the same-class convex hull. For an affine head, each pairwise margin interpolates linearly too. This can change optimization but cannot supply an unseen feature direction. The [34-class diagnostic](https://github.com/Dzzz83/MoE_Imbalance/blob/f2de29bb74ffbcefe1820668156a29cf6186cff2/reports/study_summary.json) recovered only 0.064 of 0.619 lost points with known correction. Its restricted population limits extrapolation.

## Proposed research decision

Keep the existing [screen](https://github.com/Dzzz83/MoE_Imbalance/blob/4b7df64abd8b4f5bc945a7f29b703887b51b81c7/docs/OT_ABLATION.md#measurements-and-decision-rules) intact. C1 can close the OT question with trainable features. For a new study, predeclare a joint target of at least one percentage point on both metrics against each designated comparator. With 30 Tail classes, one Tail point contributes only 0.30 balanced points if other recalls stay fixed.

First compare raw logits with logits minus log fitting class frequency on the same CE checkpoints. Record true-class rank, top-five recall, rival class group, and correct-to-wrong as well as wrong-to-correct transitions. Use the development set for evaluation only. Compare against class-balanced continuation, a matched unweighted continuation and [Balanced Softmax](https://arxiv.org/pdf/2007.10740) trained from scratch. [Logit adjustment](https://arxiv.org/pdf/2007.07314) already addresses prior bias. Its unit-strength training form overlaps Balanced Softmax. Count that once.

If true labels frequently rank near the top and prior correction still leaves consistent rival classes, investigate whether rival identity is stable across independent augmentations of fitting images. Test a pairwise penalty only for stable rivals against frequency adjustment, ordinary hard negatives and shuffled rivals. If true labels usually rank far below the top, prioritize a representation baseline such as [Balanced Contrastive Learning](https://arxiv.org/pdf/2207.09052). Neither pattern proves the underlying cause. Novelty requires a focused prior-art review before implementation.

Freeze decisions before confirmation. Use fresh fitting-only baselines on split 44, disclose overlap with split 43, and seek replication at another imbalance factor or dataset before broad claims. Training seeds share development images. Avoid treating repeated predictions as independent observations.

Reviewed 2026-12-26 from saved reports and selected primary papers. No training, checkpoint inference or new test evaluation.
