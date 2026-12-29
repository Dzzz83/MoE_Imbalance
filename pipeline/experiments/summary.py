"""Matched summaries from precisely the records referenced by an experiment."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeline.evaluation.compare import FUNDAMENTAL, compare, joint_comparison, read_study
from pipeline.evaluation.report import method_summary
from pipeline.evaluation.runs import FOLDS, write_csv
from pipeline.experiments.storage import load
from pipeline.runtime import atomic_write_json


def summarize(plan, jobs, statuses, out):
    parts = plan["partitions"]
    split = "cv" if parts == list(FOLDS) else parts[0]
    records, missing, costs = [], [], []
    for key, job in jobs.items():
        if statuses[key][0] != "completed":
            missing.append(job.label)
        elif split == "full":
            if key[0] != "la":
                costs.append(dict(method=key[0], seed=key[1], **load(job.work / "costs.json")))
        else:
            records.append((job.report / "run.json", key[0]))
    data = dict(stage=plan["stage"], split=split, missing=missing, planned=plan["seeds"],
                preliminary=bool(missing), matched=[], methods=[], joint=[], paired=[], runs=costs)
    if records:
        study = read_study(None, plan["dataset"], plan["budget"], split, plan["methods"], records=records)
        matched = [s for s in plan["seeds"] if all((m, s, split) in study.results for m in plan["methods"])]
        data.update(matched=matched, runs=study.rows)
        if matched:
            rows = [r for r in study.rows if r["seed"] in matched]
            data["methods"] = method_summary(replace(study, rows=rows))
            common = replace(study, seeds=plan["seeds"],
                             results={k: v for k, v in study.results.items() if k[1] in matched})
            for candidate in plan["methods"]:
                if candidate in FUNDAMENTAL:
                    continue
                controls = FUNDAMENTAL
                if candidate == "reverse":
                    controls = (*controls, "bs125")
                for baseline in controls:
                    if baseline in plan["methods"]:
                        _, _, comparisons = compare(common, candidate, baseline, 2000, 42)
                        data["paired"].extend(comparisons)
                if set(FUNDAMENTAL) <= set(plan["methods"]):
                    data["joint"].extend(joint_comparison(common, candidate))
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        for table in ("methods", "joint", "runs", "paired"):
            dest = out / f"{table}.csv"
            if data[table]:
                source = Path(tmp) / dest.name
                write_csv(source, data[table])
                source.replace(dest)
            else:
                dest.unlink(missing_ok=True)
    atomic_write_json(out / "summary.json", data)
    return data


def display(data):
    state = "preliminary" if data["preliminary"] else "complete"
    if data["split"] == "full":
        print(f"Full-pool training {state}. Official test requires separate evaluation.")
        return
    print(f"{data['stage']} {state} | matched seeds {len(data['matched'])}/{len(data['planned'])}"
          f" | missing {len(data['missing'])}")
    table = {}
    for row in data["methods"]:
        table.setdefault(row["method"], {})[row["metric"]] = row
    if table:
        print("Method | BA | Head | Medium | Tail (%) | seconds/fit")
    for method, values in table.items():
        cells = [method]
        for metric in ("balanced_accuracy", "head_recall", "medium_recall", "tail_recall"):
            r = values[metric]
            cells.append(f"{100*r['mean']:.2f}" + (f" ± {100*r['sample_sd']:.2f}" if r["n"] > 1 else ""))
        seconds = values["training_seconds"]["mean"]
        cells.append("—" if seconds is None else f"{seconds:.1f}")
        print(" | ".join(cells))
    for r in data["joint"]:
        print(f"{r['candidate']} {r['metric']} vs {r['leaders']} {r['margin_pp']:+.2f} pp")
        if r["metric"] == "tail_recall" and r["target_met"] is not None:
            stage = "Official test" if data["split"] == "test" else "Development"
            print(stage, "joint target", "met" if r["target_met"] else "missed")
