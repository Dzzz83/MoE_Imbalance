"""Pair saved evaluations by source image and training seed."""

import json
from dataclasses import dataclass

import numpy as np

from pipeline.evaluation.metrics import PRIMARY, SCORES, class_groups
from pipeline.evaluation.runs import COSTS, FOLDS, Result, read_result
from pipeline.prepare import CLASSES, fold_membership
from pipeline.runtime import file_sha256


def pool(folds, counts):
    if len(folds) != len(FOLDS):
        raise ValueError("Expected five held-out partitions")
    indices = np.concatenate([fold.indices for fold in folds])
    labels = np.concatenate([fold.labels for fold in folds])
    if (np.unique(indices).size != len(indices)
            or not np.array_equal(np.bincount(labels), counts)):
        raise ValueError("Folds do not cover each retained image exactly once")
    membership = np.concatenate([np.full(len(f.indices), i) for i, f in enumerate(folds)])
    order = indices.argsort()
    if not np.array_equal(membership[order], fold_membership(labels[order], len(counts))):
        raise ValueError("Fold membership disagrees with the stratified split")
    return Result.aligned(indices, labels, np.concatenate([f.logits for f in folds]), counts)


def check_pair(left, right):
    if (not np.array_equal(left.indices, right.indices)
            or not np.array_equal(left.labels, right.labels)):
        raise ValueError("Source indices or labels differ across matched runs")


def bootstrap(pairs, counts, draws, seed):
    """Resample per-image correctness differences averaged across matched seeds."""
    rng = np.random.default_rng(seed)
    delta = np.mean([a.correct.astype(float) - b.correct for a, b in pairs], axis=0)
    groups = class_groups(counts)
    samples = np.empty((draws, len(groups)))
    for i in range(len(groups)):
        values = delta[pairs[0][0].labels == i]
        samples[:, i] = rng.choice(values, (draws, len(values))).mean(axis=1)
    return {
        key: np.percentile(100 * matrix.mean(axis=1), [2.5, 97.5]).tolist()
        for key, matrix in zip(PRIMARY, (samples, samples[:, groups == "tail"]))
    }


@dataclass
class Study:
    dataset: str
    budget: str
    split: str
    counts: list
    results: dict
    rows: list
    histories: dict
    classifiers: dict
    notes: list
    seeds: list


def read_study(root, dataset, budget, split, methods, *, records=None):
    partitions = FOLDS if split == "cv" else (split,)
    population = None
    seen = set()
    ce_hashes, la_sources = {}, {}
    results, histories, rows, notes = {}, {}, [], []
    reference = {}
    classifiers = {}
    seeds = set()
    if records is None:
        records = [(p, None) for p in sorted(root.rglob("run.json"))]
    for path, alias in records:
        info = json.loads(path.read_text())
        method, seed, part = alias or info["method"], info["seed"], info["partition"]
        if (info["dataset"] != dataset or info["budget"] != budget
                or method not in methods or part not in partitions):
            continue
        key = method, seed, part
        if key in seen:
            raise ValueError(f"Duplicate result {key}")
        seen.add(key)
        seeds.add(seed)
        counts = info["retained_counts"]
        identity = (counts, info["source_hashes"])
        if population is None:
            population = identity
        if len(counts) != CLASSES[dataset] or identity != population:
            raise ValueError("Incompatible populations or split identity")
        history = json.loads((path.parent / "history.json").read_text())
        if info.get("classifier"):
            classifiers[key] = info["classifier"]
        if history:
            histories[key] = history
        row = dict(method=method, seed=seed, partition=part, failure=info["failure"],
                   **dict.fromkeys((*SCORES, *COSTS)))
        row.update(info["costs"])
        rows.append(row)
        if info["failure"] is not None:
            notes.append(f"Failed {key}: {info['failure']}")
            continue
        result = read_result(path.parent, info)
        if method == "ce":
            ce_hashes[seed, part] = file_sha256(path)
        if method == "la" and "ce_source" in info:
            la_sources[seed, part] = info["ce_source"]["run_sha256"]
        if part in reference:
            check_pair(reference[part], result)
        else:
            reference[part] = result
        results[key] = result
        row.update({k: result.metrics[k] for k in SCORES})
    for key, digest in la_sources.items():
        if key in ce_hashes and digest != ce_hashes[key]:
            raise ValueError("LA was derived from a different CE run")
    if not seen:
        raise ValueError("No records for the requested dataset, budget, methods and split")
    counts = population[0]
    for method in methods:
        for seed in sorted(seeds):
            missing = [p for p in partitions if (method, seed, p) not in results]
            if missing:
                notes.append(f"Unavailable {method} seed {seed}: {', '.join(missing)}")
            elif split == "cv":
                result = pool([results[method, seed, p] for p in partitions], counts)
                results[method, seed, split] = result
                rows.append(dict(method=method, seed=seed, partition=split, failure=None,
                                 **{k: result.metrics[k] for k in SCORES},
                                 **{k: None for k in COSTS}))
    return Study(dataset, budget, split, counts, results, rows, histories, classifiers, notes, sorted(seeds))


def differences(candidate, baseline):
    return {key: (candidate.metrics[key] - baseline.metrics[key])
            * (1 if key == "cross_entropy" else 100) for key in SCORES}


def compare(study, candidate, baseline, draws, bootstrap_seed):
    pairs, gains, contributions = [], [], []
    paired_changes = []
    parts = (*FOLDS, "cv") if study.split == "cv" else (study.split,)
    for seed in study.seeds:
        for part in parts:
            a = study.results.get((candidate, seed, part))
            b = study.results.get((baseline, seed, part))
            if a is None or b is None:
                continue
            check_pair(a, b)
            row = dict(candidate=candidate, baseline=baseline, seed=seed, partition=part,
                       **differences(a, b))
            if part == study.split:
                pairs.append((a, b))
                paired_changes.append(row)
            singleton_ba = singleton_tail = 0.
            k = len(study.counts)
            for x, y in zip(a.metrics["per_class"], b.metrics["per_class"]):
                change = 100 * (x["recall"] - y["recall"])
                tail = change / (k // 3) if x["group"] == "tail" else 0.
                contributions.append(dict(candidate=candidate, baseline=baseline, seed=seed,
                                          partition=part, class_index=x["class_index"],
                                          group=x["group"], support=x["support"], recall_pp=change,
                                          balanced_pp=change / k, tail_pp=tail))
                if x["support"] == 1:
                    singleton_ba += change / k
                    singleton_tail += tail
            gains.append(dict(**row, singleton_balanced_pp=singleton_ba,
                              singleton_tail_pp=singleton_tail))
    if not pairs:
        study.notes.append(f"No complete matched pairs for {candidate} versus {baseline}")
        return gains, contributions, []
    intervals = bootstrap(pairs, study.counts, draws, bootstrap_seed) if study.split == "test" else {}
    summary = []
    for metric in SCORES:
        changes = np.array([row[metric] for row in paired_changes])
        low, high = intervals.get(metric, (None, None))
        summary.append(dict(candidate=candidate, baseline=baseline, metric=metric,
                            unit="nats" if metric == "cross_entropy" else "pp",
                            seeds=len(pairs), mean=float(changes.mean()),
                            sample_sd=float(changes.std(ddof=1)) if len(pairs) > 1 else None,
                            positive=int((changes > 0).sum()), low95=low, high95=high))
    return gains, contributions, summary


FUNDAMENTAL = ("ce", "ros", "wce", "la", "bs")


def joint_comparison(study, candidate):
    """Compare means on one common seed set, using pooled results for CV."""
    methods = (candidate, *FUNDAMENTAL)
    seeds = [s for s in study.seeds if all((m, s, study.split) in study.results for m in methods)]
    complete = bool(seeds) and seeds == study.seeds
    if study.split == "cv":
        complete = complete and set(seeds) == {0, 1, 2}
    if study.split == "test":
        complete = complete and 3 <= len(seeds) <= 5

    rows = []
    for metric in PRIMARY:
        row = dict(candidate=candidate, metric=metric, matched_seeds=",".join(map(str, seeds)),
                   complete=complete, leaders=None, best_mean=None, candidate_mean=None,
                   margin_pp=None, target_met=None)
        if seeds:
            means = {m: float(np.mean([study.results[m, s, study.split].metrics[metric]
                                       for s in seeds])) for m in methods}
            best = max(means[m] for m in FUNDAMENTAL)
            leaders = [m for m in FUNDAMENTAL if abs(means[m] - best) <= 1e-14]
            row.update(leaders=",".join(leaders), best_mean=best, candidate_mean=means[candidate],
                       margin_pp=100 * (means[candidate] - best))
        rows.append(row)
    if complete and study.dataset == "cifar100":
        met = all(row["margin_pp"] >= 1 - 1e-12 for row in rows)
        for row in rows:
            row["target_met"] = met
    return rows
