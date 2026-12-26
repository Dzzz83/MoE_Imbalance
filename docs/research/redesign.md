# Research proposal for long-tailed CIFAR-100

Discussion draft, 2026-12-26. No implementation or training scheduled. The existing [Stage C protocol](../PLAN.md) remains intact. C1 answers a separate question about trainable features and can be parked during this redesign. Do not count it as completed. Keep the controlled-bias study closed.

## Claim and scope

Can a single ResNet-32 recover rare-class recall without sacrificing enough frequent-class accuracy to erase the overall gain? For the first study, keep the representation fixed and isolate classifier estimation. Keep a standard linear head and independent single-image inference. Treat Ridge and Sinkhorn as replaceable hypotheses.

Proposed target for each prespecified primary comparator is a mean paired gain of at least **1.00 percentage point in both 100-class balanced accuracy and macro Tail recall**, using the same candidate and seeds for both. A 1-point Tail gain contributes 0.30 balanced points. The other 70 classes must average another 1 point if Tail gains exactly 1. Report Head, Medium, overall accuracy, every class, runtime and fitting cost. Flag Head losses over 1 point for explicit trade-off review.

Use the [prior review](imbalance-review.md) and the archived study at Git revision `08a6739:docs/archive/ridge-sinkhorn-study.md` as evidence for why controls matter. The locked residual Ridge router used no OT. Its 44.70/16.94 beat uniform logits at 42.70/15.83 but lost to fixed_010 at 44.73/23.33 on the same outer fold. Keep that fold closed. Do not reuse archived code or compare these numbers with current single-model results.

## Baseline ladder

1. On each identical CE backbone compare the original head, post-hoc logits minus log fitting priors, the existing class-balanced continuation, a fresh class-balanced linear CE head and class-balanced Ridge. Record initialization, feature normalization, optimizer budget and whether augmentation is used. The [decoupling study](https://arxiv.org/pdf/1910.09217) motivates fresh classifier training. Call a cached deterministic variant a local control.
2. Primary comparisons for the single-model claim are post-hoc adjustment, fresh balanced CE head, balanced Ridge and end-to-end [Balanced Softmax](https://arxiv.org/pdf/2007.10740). The last requires new matched training and tests practical competitiveness. [Training-time logit adjustment](https://arxiv.org/pdf/2007.07314) at strength 1 gives the same softmax objective given identical counts. Post-hoc adjustment is distinct. Report CE and the continuation even if stronger than expected.
3. For a transfer paper include the nearest published transfer method or a documented reproduction and a competitive representation learner such as [BCL](https://arxiv.org/pdf/2207.09052). Compare training resources explicitly. For an ensemble study instead, require the same expert pool with uniform, fixed mixtures and a global fitted mixture. Never pool the two tracks.

## Cheapest experiment first

Reuse three split-43 fitting-only checkpoints after archive and cache identity checks. Compute fitting-only feature transforms. On development data record true-label rank, top-5 recall, margin to the top rival, rival group and paired recovered/lost examples by group before and after prior adjustment and head replacement. Count only switches of correctness toward net gains.

For any proposed restriction on which predictions can change, compute an optimistic development bound by correcting every eligible error and losing no correct answers. Average by class, then group. A bound below target rules out that restricted mechanism on this sample. Low top-5 recall alone does not rule out a different classifier. If all heads fail on the same examples and true classes rank poorly, investigate representation learning before adding transport.

## Candidate for discussion

Hypothesis — a class with four fitting images cannot estimate its 64-dimensional within-class variation reliably. Some frequent classes may supply useful directions of variation. A global donor constraint could help if independent matching repeatedly selects the same misleading donors. It could hurt when one donor really is useful to many recipients.

**Falsify the premise first.** Within fitting data only, temporarily treat Head classes as rare, with 4, 8 or 12 support examples. For joint transport, partition Head classes into two deterministic groups and swap recipient and donor roles. Exclude recipient classes from donors. Use remaining recipient images to estimate reference within-class covariance. Repeat five fixed support draws. Compare trace-normalized covariance error in Frobenius norm against pooled, nearest and independent soft matching. Aggregate within recipient before averaging classes. The backbone has seen these images, so this is an optimistic diagnostic of statistic estimation. It cannot establish rare-class performance. If similarity fails to beat pooling consistently, drop similarity transfer. If independent matching is as good as coupled matching, drop Sinkhorn.

**Proposed classifier.** Use L2-normalized features and fitting-only class means. For each Tail recipient c and Head donor h, use cosine distance between means. Fit an entropic [Sinkhorn coupling](https://arxiv.org/pdf/1306.0895) with uniform recipient and donor marginals. Row-normalize the plan to obtain donor fractions q. Let S_c be the q-weighted sum of trace-normalized donor covariances. Handle zero traces explicitly. Keep all 100 classes in the classification loss.

For one-hot targets, score class c by w_cᵀx + b_c. Minimize

    sum_i a_i ||Wᵀx_i + b − y_i||² + λ ||W||²_F
        + γ sum_{c in Tail} w_cᵀ S_c w_c

where a_i = 1/(100 n_label(i)) uses fitting counts. Do not penalize intercepts. Solve 100 small positive-definite systems with λ > 0. The final term discourages the recipient score from varying along borrowed directions. It can also suppress genuine distinguishing features. Inspect margins and score norms. This is a proposed regularizer, with no guarantee it improves classification.

**Important algebra check.** Applying each transferred covariance to every output equally with equal recipient mass would make the aggregate penalty depend only on the fixed donor marginal. Changing the coupling would then have no effect. The output-specific penalty avoids this cancellation. Verify with two recipients, distinct diagonal covariances and swapped assignments. Equal covariances must give identical solutions. At γ = 0 recover ordinary Ridge.

**Controls.** Compare γ = 0, isotropic Tail-only shrinkage, pooled covariance, nearest donor, independent row softmax with the same cost and temperature, shuffled recipient rows, and Sinkhorn. Match penalty trace and tuning budgets. Report donor concentration before balancing, coupling entropy, marginal residuals, assignment stability, weight changes and prediction flips. To credit OT, require a reproducible advantage over independent matching and shuffling. A joint target win over common baselines alone cannot identify its contribution.

[Label-Aware Distribution Calibration](https://arxiv.org/pdf/2111.04901) already borrows statistics from similar Head classes. Before a novelty claim, compare the precise objective against covariance transfer, implicit semantic augmentation, anisotropic regularization and OT-based class transfer. Derive equivalences to noise injection and rule out trivial rescaling. Combining two known algorithms is insufficient evidence of novelty.

## Failure decisions

| Observation | Next check and decision |
|---|---|
| Controls fail to reproduce | Check checkpoint hashes, label order, fitting counts, feature normalization, BN state and per-class denominators. Stop interpretation. |
| Solver unstable | Verify positive regularization, finite inputs, linear-system residuals and log-domain marginal errors. Compare tiny cases with a direct reference. |
| Same outputs across couplings | Check cancellation, nearly identical covariances, diffuse weights and penalty scale. If all correct, simplify. |
| Better covariance estimate, worse recall | Inspect suppression of true-class scores and rival margins. Stop if the variation is discriminative. |
| Tail up, balanced down | Account for class-wise gained and lost recall. Compare simple prior adjustment at a matched trade-off on development data. |
| One image or one seed drives the win | Show paired class contributions and sensitivity. Do not tune to that image. |
| Gains vanish on confirmation | Report an unconfirmed result. Do not reuse confirmation for tuning. |

## Evidence and budget

Use preparation seed 42, imbalance factor 0.01, original class groups and matched training seeds 0/1/2. Split 43 is exploratory with 8,716 fitting and 2,131 development images, only 51 in Tail. Keep all development images out of fitted state. One singleton flip moves a seed by 1 balanced point and 3.33 Tail points. Report all paired differences, mean, sample SD, class contributions and singleton sensitivity. Avoid significance claims from three seeds.

Start with cached diagnostics and no new backbone training. Freeze transforms, support draws, solver tolerances, small equal tuning budgets and selection rule before model comparisons. Select by the minimum of the two gains across primary controls, breaking ties by simplicity. Require the joint mean target and positive paired changes on both metrics together in at least two of three seeds per comparator for advancement. These are proposed resource decisions, not tests of significance.

For confirmation use fresh split-44 fitting-only models and no retuning. The populations overlap. If successful, freeze the complete recipe, retrain on the full retained pool and evaluate fixed final checkpoints on the official test set. Disclose historical test exposure. Report paired uncertainty using the same image indices across methods and seeds within each class, separately from training-seed variability. Replicate at a second imbalance factor or dataset before broad claims.

Before implementation agree on single model versus ensemble, mandatory comparators, acceptable Head loss, compute budget and whether using both algorithms is a research constraint. Preserve the old plan until the new scope is adopted.
