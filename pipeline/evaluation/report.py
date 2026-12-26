"""Compare saved runs for one dataset, training budget and evaluation split."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pipeline.evaluation.compare import FUNDAMENTAL, compare, joint_comparison, read_study
from pipeline.evaluation.diagnostics import summarize
from pipeline.evaluation.metrics import PRIMARY, SCORES
from pipeline.evaluation.runs import COSTS, write_csv
from pipeline.prepare import CLASSES


def method_summary(study):
    rows = []
    for method in sorted({r["method"] for r in study.rows}):
        records = [r for r in study.rows if r["method"] == method and r["failure"] is None]
        for metric in (*SCORES, *COSTS):
            # Cross-validation costs describe individual fits, not pooled predictions.
            part = "folds" if study.split == "cv" and metric in COSTS else study.split
            values = [r[metric] for r in records if r[metric] is not None and
                      (r["partition"] != "cv" if part == "folds" else r["partition"] == part)]
            rows.append(dict(method=method, partition=part, metric=metric, n=len(values),
                             mean=np.mean(values) if values else None,
                             sample_sd=np.std(values, ddof=1) if len(values) > 1 else None))
    return rows


def build_report(root, output, *, dataset, budget, split, candidate, baselines,
                 draws=2000, bootstrap_seed=42, figures=False, plots=()):
    methods = [candidate, *baselines]
    if not baselines or len(set(methods)) != len(methods) or draws < 1:
        raise ValueError("Use distinct methods, at least one baseline and positive bootstrap draws")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    study = read_study(Path(root), dataset, budget, split, methods)
    gains, contributions, summaries, decisions = [], [], [], []
    text = [f"# {dataset} / {budget} / {split}", "",
            f"Candidate **{candidate}**. Changes are candidate minus baseline in percentage points.",
            "Sample SD describes training seeds. A dash means unavailable.", ""]
    if split == "test":
        text += [f"Paired 95% image intervals use {draws} within-class draws (seed {bootstrap_seed}).",
                 "They condition on the fitted models.", ""]
    if split == "cv":
        text += ["Scores pool held-out predictions per seed. Folds share training images.", ""]
    text += ["| Baseline | Seeds | BA gain ± SD | Tail gain ± SD | Both improved | 1 pp target |",
             "|---|---:|---:|---:|---|---|"]
    for baseline in baselines:
        rows, classes, stats = compare(study, candidate, baseline, draws, bootstrap_seed)
        gains.extend(rows)
        contributions.extend(classes)
        summaries.extend(stats)
        if not stats:
            continue
        primary = [row for row in stats if row["metric"] in PRIMARY]
        means = [r["mean"] for r in primary]
        better = all(x > 0 for x in means)
        target = all(x >= 1 - 1e-12 for x in means) if dataset == "cifar100" else None
        n = primary[0]["seeds"]
        decisions.append(dict(candidate=candidate, baseline=baseline, matched_seeds=n,
                              both_improved=better, target_met=target))
        cells = []
        for r in primary:
            sd = "—" if r["sample_sd"] is None else f'{r["sample_sd"]:.3f}'
            cell = f'{r["mean"]:+.3f} ± {sd}'
            if split == "test":
                cell += f' [{r["low95"]:+.3f}, {r["high95"]:+.3f}]'
            cells.append(cell)
        flag = "—" if target is None else ("yes" if target else "no")
        text.append(f"| {baseline} | {n} | {' | '.join(cells)} | {'yes' if better else 'no'} | {flag} |")

    joint = []
    if set(FUNDAMENTAL).issubset(baselines):
        joint = joint_comparison(study, candidate)
        first = joint[0]
        text += ["", "## Comparison with the five fundamental baselines", "",
                 f"Matched seeds {first['matched_seeds'] or 'unavailable'}."]
        if not first["complete"]:
            text.append("Incomplete coverage. No joint decision.")
        for row in joint:
            if row["leaders"]:
                text.append(f"- {row['metric']} against {row['leaders']} "
                            f"({row['best_mean']:.3%}) gives {row['margin_pp']:+.3f} pp.")
        if first["target_met"] is not None:
            stage = "Final" if split == "test" else "Development"
            verdict = "met" if first["target_met"] else "missed"
            text.append(f"\n{stage} joint one-point target {verdict}.")
        elif dataset == "cifar10":
            text.append("CIFAR-10 measures generalization only.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        for name, rows in (("runs", study.rows), ("methods", method_summary(study)),
                           ("gains", gains), ("contributions", contributions),
                           ("paired", summaries), ("comparisons", decisions), ("joint", joint)):
            write_csv(folder / f"{name}.csv", rows)
        summarize(study, folder, text)
        if figures or plots:
            from pipeline.evaluation.figures import render
            render(study, folder, candidate, baselines, plots)
        else:
            study.notes.append("No figures requested.")
        text += ["", "Target flags describe observed means only. Review missing pairs and seed variability.",
                 "See runs.csv and methods.csv for scores and resource costs. Blank measurements are unavailable."]
        if study.notes:
            text += ["", "## Coverage and omissions", "", *[f"- {note}" for note in study.notes]]
        (folder / "summary.md").write_text("\n".join(text) + "\n")
        folder.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", choices=CLASSES, required=True)
    parser.add_argument("--budget", required=True)
    parser.add_argument("--split", choices=("validation", "cv", "test"), required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baselines", nargs="+", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figures", action="store_true")
    mode.add_argument("--no-figures", dest="figures", action="store_false")
    mode.add_argument("--plots", nargs="+", choices=("loss", "scores", "gradients", "gaps",
                                                     "sampling", "classifier", "confusion"))
    parser.set_defaults(figures=False)
    print(build_report(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
