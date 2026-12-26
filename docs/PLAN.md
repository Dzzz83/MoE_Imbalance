# Project redesign roadmap

## Current checkpoint

**Phase 2 · Evaluation · Statistical reliability under discussion**

Next, discuss reliability across matched seeds and sparse validation classes, then
success criteria and reporting before planning implementation.

### Phase 2 decisions

- For the redesigned experiments, rank classes by descending retained
  count before the validation split. Freeze membership across all methods
  regardless of sampling or synthesis. Break ties by ascending class index.
- Assign the first and last floor(K/3) classes to Head and Tail respectively.
  Medium gets the remainder. Head/Medium/Tail sizes are 3/4/3 for CIFAR-10
  and 33/34/33 for CIFAR-100. Keep historical results under their original
  definitions.
- Balanced accuracy is mean per-class recall over all classes. Tail accuracy
  is mean per-class recall over Tail classes. Use equal class weights for
  both validation and test.
- Collect overall accuracy, Head and Medium macro recall, macro F1,
  Tail precision, per-class recall, confusion matrix, cross-entropy loss
  and top-5 accuracy as secondary metrics. Only balanced accuracy and
  Tail accuracy are primary.
- Record training time, additional method preparation time, peak GPU
  memory, trainable parameter count and inference time.
- Validation support under the agreed grouping is 63 images across 33
  Tail classes in CIFAR-100 (15 classes with one image each), and 53
  across three in CIFAR-10 (27, 16 and 10 images).

### Phase 1 decisions

- Support CIFAR-100 and CIFAR-10 with imbalance factor 0.01
  (smallest class divided by largest, equivalent to 100:1).
- Construct the imbalanced training pool first with data seed 42.
  Keep the original test set unchanged and reserved for final evaluation.
- Use a fixed stratified 80/20 training and validation split within that
  pool, with at least one validation image per class. Initialize a separate
  random generator with split seed 42. All methods share the same split.
- Use matched training seeds 0, 1 and 2. These runs vary training randomness
  while keeping the images fixed. Additional splits are optional future work.
- Store original images. For both datasets, apply a random 32×32 crop
  with 4 pixels of padding and a random horizontal flip (probability 0.5)
  each time a training image is loaded. Skip both for validation and test.
  Convert images to tensors and apply dataset-specific normalization
  on all splits.

- Keep raw data under data/raw/<dataset> and prepared data under
  data/prepared/<dataset>_if0.01. Store train, validation and test NPZs,
  metadata.json and three diagnostic PNGs outside Git.

The [preparation guide](../README.md#prepare-the-redesigned-cifar-datasets)
records the commands, exponential counts, rounding and verified loader
interface. The legacy training CLI still expects its original file format.
Phase 1 passed 21 focused CPU tests on artificial data, including both
full-size split profiles, corruption and overlap rejection, and legacy
baseline integration. Four preparation tests also passed after the figure
adjustment. Real data and Kaggle execution remain unverified.

## Research goal

Develop a publishable method for imbalanced image classification. Aim to
improve both balanced accuracy and macro Tail recall by at least **one
percentage point** over fundamental baselines with the same candidate.
Define the exact comparison and confirmation rules in Phase 2.

Build and verify the shared experimental framework first. Start with
fundamental baselines. Expand comparisons to more advanced methods only
after a candidate beats the fundamental baselines. Leave oversampling,
distribution optimization and synthesis open for Phase 9. Ridge and
Sinkhorn are optional tools.

## Roadmap

| Phase | Topic | Decisions and deliverables | Status |
| --- | --- | --- | --- |
| 1 | Data pipeline | Dataset preparation, imbalance, splitting and augmentation | Complete |
| 2 | Evaluation | Metrics, statistical reliability and success criteria | In discussion |
| 3 | Model architecture | Backbone, classifier and initialization | Pending |
| 4 | Training pipeline | Optimizer, schedule, training budget and reproducibility | Pending |
| 5 | Fundamental baselines | Baseline definitions and fair comparison protocols | Pending |
| 6 | Debugging and diagnostics | Checks to detect and explain training and performance problems | Pending |
| 7 | Experiment management | Configurations, checkpoints, logging and results | Pending |
| 8 | Validation | End-to-end correctness and baseline reproducibility | Pending |
| 9 | Research methods | Literature review, hypotheses, candidate methods and ablations | Deferred until phases 1–8 are verified |

## How to work through each phase

1. Inspect the existing implementation and discuss one decision at a time.
2. Record agreed choices, their rationale and remaining questions here.
3. Write the detailed plan for the agreed scope only. Include affected
   files, ordered changes, tests and observable completion criteria.
4. Implement the agreed plan, reusing working components. Update affected
   configurations, tests and documentation together.
5. Verify the result against the criteria. Record evidence and limitations.
   Resolve blockers before marking the phase complete and moving on.

If a phase spans multiple chats, update the checkpoint before stopping.
Keep the current phase, agreed decisions, outstanding work and next action
clear enough to resume from this file alone. Keep lasting decisions in the
roadmap or link to their authoritative documentation. Replace stale tasks
and move completed implementation details out of the active plan.

## Previous experiments

The [frozen OT ablation protocol](OT_ABLATION.md) preserves the earlier
data split, decision rules and recovery commands. C2 completed all 30 fits.
C1 is unverified and paused during the redesign. Do not resume either
study as part of the shared infrastructure work.
