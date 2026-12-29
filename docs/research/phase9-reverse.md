# Can frequent classes identify useful rivals for rare classes?

Test one change to Balanced Softmax (BS). Use training images of the
more frequent class to estimate how strongly it competes with a rarer
class. Reallocate the existing margins using that evidence. The signal
predicts some errors retrospectively. Its value for learning is unknown.

## Fixed development evidence

I used all 30 [Phase 8 reports](https://github.com/Dzzz83/MoE_Imbalance/tree/39909f95ce938f11818a1b7cc876762b79c4be76/managed/runs).
The [diagnosis script](../../scripts/phase9_diagnosis.py) checks report hashes
and support. Each row below averages seeds 0–2. H, M and T are percentages
of all Tail predictions going to wrong classes in each group, averaging
within each true class first. They sum to 100 minus Tail recall. FP counts
all incorrect predictions of any Tail class, including within Tail.
Inflow averages the percentage predicted Tail over the 67 non-Tail classes.

| Epochs | Fit | H | M | T | FP | Inflow % |
|---:|---|---:|---:|---:|---:|---:|
|50|CE|74.58|18.01|1.85|13.3|0.98|
|50|ROS|67.51|20.12|6.40|57.3|3.48|
|50|WCE|38.22|35.19|18.01|335.3|16.60|
|50|LA|44.11|25.08|14.98|234.7|12.53|
|50|BS|33.42|21.04|24.92|343.0|17.30|
|200|CE|71.04|13.22|3.37|45.7|3.04|
|200|ROS|73.91|12.54|4.88|39.3|2.13|
|200|WCE|76.35|15.15|2.69|39.3|2.18|
|200|LA|38.89|19.87|19.87|280.0|16.15|
|200|BS|40.82|17.09|20.29|316.0|16.56|

At 200 epochs Head absorbs more Tail errors than either other group
for BS and LA on every seed. Both already send about one in six non-Tail
predictions to Tail under class weighting. Increasing the prior correction
globally risks further losses there. On mean Tail class recall, BS beat,
tied and lost to LA on 8/21/4 classes at 50 and 6/21/6 at 200.
Both scored zero throughout on 16 and 13 classes respectively.
Relative to CE at 200, BS improved 12 classes and hurt two, LA improved
14 and hurt one. The 33 Tail classes have only 63 validation images,
including 15 singleton classes. One singleton flip in one seed moves
mean Tail by 1.01 points and BA by 0.33.

I checked SHA-256, source IDs, labels, argmax and confusion matrices for
18 CE, LA and BS prediction assets. Of 189 Tail image–seed observations,
BS and LA both missed 128 at 50 and 120 at 200. They selected the same
wrong label on 54 and 42 respectively. At 200, the true class ranked
second in 16 and top five in 38 of BS's 72 Tail-to-Head errors.
A boundary change alone may leave many failures intact. The same
images recur across seeds, so these counts carry no independence claim.

### Probes on the three verified 200-epoch BS checkpoints

The [frozen cosine centroid probe](../../pipeline/evaluation/representation.py)
changes mean BA from 39.63 to 39.71 and Tail from 21.80 to 23.06%.
Tail changes by 0.00, −0.51 and +4.29 points. Seed 2 drives the gain.
The result leaves feature quality unresolved and gives little reason to
replace the classifier outright.

For each training image, exclude its true class and apply softmax to
the remaining raw logits. For each Tail label i, rank the 33 Head classes
j by mean probability assigned to i on training images labelled j.
On validation Tail-to-Head mistakes, count whether the predicted Head
is in the first eight. Compare with simply taking the eight most frequent.

| Seed | Reverse hits | Frequency hits | Errors |
|---:|---:|---:|---:|
|0|14|9|24|
|1|18|10|24|
|2|15|10|24|

This exploratory test uses frozen weights and clean fitting images.
The training method uses changing weights and augmented images. Common
visual features, class difficulty or global prediction bias could explain
some of the association. The top-eight cutoff is absent from the loss.

## Prior work and limits

- [Menon et al., §§3 and 5, Eq. 11](https://arxiv.org/pdf/2007.07314#page=7)
  give the pairwise margin framework and global prior exponent. Unit
  strength coincides with [Ren et al.'s BS](https://arxiv.org/pdf/2007.10740#page=4).
  The proposed pairwise changes need not be log ratios of one prior,
  so their consistency guarantee does not carry over. Ren et al. also
  warn about combining BS with class-balanced sampling. Keep natural draws.
  See the [protocol comparison](phase8-validation.md#published-reference-points)
  for different CIFAR training schedules and test populations.
- [CP-Mix, §4.1](https://arxiv.org/pdf/2411.07621#page=5) already estimates
  class pairs from training mistakes and mixes images. Our proposal uses
  soft evidence from the reverse direction even on correct examples,
  with no synthesis. The closest loss found is the
  [CILA preprint, §§4–5](https://arxiv.org/pdf/2610.27728#page=3).
  It corrects competing logits per instance when they exceed the target.
  Its main tables include noise injection, so reported gains cannot
  establish the isolated effect of confusion adjustment here. Its CIFAR,
  ImageNet-LT and iNaturalist evaluations do not reproduce this split.
- [Kang et al., §5.2](https://arxiv.org/pdf/1910.09217#page=6) compare
  frozen classifiers on ImageNet-LT with ResNeXt-50. Their evidence
  motivates separating representation and classifier effects. Our
  ResNet-32 probe above gives mixed evidence for a centroid replacement.
  The [earlier local study](imbalance-review.md) also found weak incremental
  effects of within-class selection under a different protocol.

These sources establish related mechanisms. They do not demonstrate novelty
or independent replication of this combination. Before a publication claim,
compare against contemporary confusion losses and isolate rival identity
with a shuffled assignment preserving the same per-target margin distribution.

## Locked first experiment

For target i and rival j define g = max(0, log(n_j/n_i)) using fitting counts.
Let s be the previous epoch's mean wrong-class probability of i on j images
as above. Within each i take m as the mean s over strictly more frequent
rivals. Set a = s/(s+m), with zero for 0/0. Let b be the g-weighted mean
of a over rivals. Apply cross entropy to

    z_j + log(n_j) + 0.5 g (a − b)

With no eligible rival or in epoch one, use BS. The correction sums to
zero per target and cannot exceed half the original positive gap in
magnitude. Gradient mass can still change. The fixed 0.5 bounds the
effect while testing the direction. No validation-tuned grid. Accumulate
detached logits' conditional probabilities during ordinary SGD, reset
sums after each epoch, checkpoint the next margin and infer on raw logits.
See [implementation](../../pipeline/training/reverse.py).

The primary candidate is reverse. Removing redistribution gives BS exactly.
The single uniform control bs125 multiplies log counts by 1.25, halfway
between BS and the largest relative increase above. No other strengths.
Compare both with all five fundamentals and inspect the direct paired
reverse versus bs125 rows. Use the [roadmap criteria](../PLAN.md#research-goal).

Advance a stable but uncertain screen to three seeds. Check per-seed BA,
Tail, Head, Medium, inflow, Tail-to-Head rate, singleton sensitivity,
runtime and memory. Stop for invalid results or numerical failure.
Carry promising or ambiguous results to 200. Retire this mechanism if
either control matches or beats both means there. If Tail-to-Head errors
do not fall against BS, reject the proposed explanation even if scores
improve. If gains rest on singletons, treat them as unresolved pending
folds. A successful screen alone supports no test claim.

## Replay

Use the pinned snapshot above as a separate directory. For reports only
run the first command. For probes place each published BS and LA prediction
asset at its run root as predictions.npz and each 200-epoch BS checkpoint
beside its fitting config as final.pt. Asset IDs and hashes are in each
published.json. Use the prepared CIFAR-100 development split.

```bash
python -m scripts.phase9_diagnosis ../phase8-results/managed/runs
python -m scripts.phase9_diagnosis ../phase8-results/managed/runs --prepared data/prepared/cifar100_if0.01
python -m pipeline.evaluation.representation PATH_TO_FINAL_PT data/prepared/cifar100_if0.01 probe.json
```

Research and local probes performed 2026-12-29. No official test scoring.

## Validation and cost

All 108 tests passed locally with the reporting extra and worker
communication available. The sandboxed two-worker CE check stalled.
The launcher now suppresses timing uploader output alongside install
and training output. The prepared CIFAR-100 checker passed on 8,716
training and 2,131 validation rows. A separate two-epoch CPU smoke fit
(seed 0, 138 updates, 26.07 training seconds) had maximum absolute
correction 0 then 0.5147 and exactly reproduced all saved logits from
the final model. No matched candidate scores yet.

Phase 8 training digest began 8a02f60d. The new digest begins 7c6e42b3.
Refit all controls. Six seed-0 fits at the [prior T4 rates](phase8-validation.md#acceptance-evidence)
suggest 33–34 minutes training before extra method overhead, preparation
and publication. Verification adds 12 fits if reuse succeeds. The long
comparison requires 18 fresh fits, roughly 6.6 hours at previous rates.
