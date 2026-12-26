"""Regenerate headless plots from evaluation records."""

import numpy as np
from matplotlib.figure import Figure


def render(study, output, candidate, baselines, plots=()):
    prefix = f"{study.dataset.upper()}  /  {study.budget}  /  {study.split}"
    folder = output / "figures"
    folder.mkdir()

    def save(fig, title, name, formats=("png", "pdf")):
        fig.suptitle(f"{prefix}\n{title}", fontsize=12)
        for fmt in formats:
            fig.savefig(folder / f"{name}.{fmt}", dpi=150)
        fig.clear()

    def chart(xlabel, ylabel):
        fig = Figure(figsize=(8, 5), layout="constrained")
        ax = fig.subplots()
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        return fig, ax

    def wanted(kind):
        return not plots or kind in plots

    for identity, rows in study.histories.items():
        method, seed, part = identity
        label = f"{method} · seed {seed} · {part}"

        def curves(kind, unit, series):
            if not wanted(kind):
                return
            fig, ax = chart("Epoch", unit)
            for key, values in series.items():
                points = [(row["epoch"], v) for row, v in zip(rows, values) if v is not None]
                if points:
                    x, y = zip(*points)
                    ax.plot(x, y, label=key.replace("_", " "), marker="." if len(x) < 10 else None)
            if ax.lines:
                ax.legend()
                formats = ("png", "pdf") if kind in ("loss", "scores") else ("png",)
                save(fig, label, f"{method}_{seed}_{part}_{kind}", formats)

        if part != "test":
            curves("loss", "Loss", {k: [r.get(k) for r in rows] for k in ("loss", "validation_loss")})
            curves("scores", "Validation score (%)",
                   {k: [100*r[k] if r.get(k) is not None else None for r in rows]
                    for k in ("balanced_accuracy", "tail_recall")})
        curves("gradients", "Gradient L2 norm",
               {k: [r.get(k) for r in rows] for k in ("gradient_mean", "gradient_max")})
        curves("gaps", "Fit minus held-out (pp)",
               {k: [r.get("gap_pp", {}).get(k) for r in rows]
                for k in ("balanced_accuracy", "head_recall", "medium_recall", "tail_recall")})
        curves("sampling", "Fraction",
               {f"{g} {k}": [r.get("sampling_groups", {}).get(g, {}).get(k) for r in rows]
                for g in ("head", "medium", "tail") for k in ("coverage", "normalized_ess")})
        if wanted("classifier") and identity in study.classifiers:
            fig, ax = chart("Class index", "Classifier parameter")
            for key, values in study.classifiers[identity].items():
                ax.plot(values, label=key.replace("_", " "))
            ax.legend()
            save(fig, label, f"{method}_{seed}_{part}_classifier", ("png",))

    if plots and not wanted("confusion"):
        return
    by_method = {}
    for method in [*baselines, candidate]:
        by_method[method] = {s: study.results[method, s, study.split] for s in study.seeds
                             if (method, s, study.split) in study.results}
    common = sorted(set.intersection(*(set(r) for r in by_method.values())))
    if not common:
        study.notes.append("Skipped multi-method plots: no seed complete for all methods.")
        return
    caption = f"Matched seeds {', '.join(map(str, common))}"
    k = len(study.counts)
    recalls, scores = {}, {}
    for method, results in by_method.items():
        metrics = [results[s].metrics for s in common]
        matrix = np.mean([m["confusion"] for m in metrics], axis=0)
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        recalls[method] = 100 * normalized.diagonal()
        scores[method] = {key: 100 * np.mean([m[key] for m in metrics])
                          for key in ("head_recall", "medium_recall", "tail_recall", "balanced_accuracy")}
        fig = Figure(figsize=(7, 6), layout="constrained")
        ax = fig.subplots()
        image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        fig.colorbar(image, ax=ax, label="Fraction of true class")
        ax.set(xlabel="Predicted class", ylabel="True class")
        save(fig, f"{method} · {caption}", f"confusion_{method}")

    if plots:
        return
    for frequency in (False, True):
        fig, ax = chart("Retained images (log scale)" if frequency else "Class index", "Recall (%)")
        for method, values in recalls.items():
            if frequency:
                ax.scatter(study.counts, values, s=22, alpha=.75, label=method)
                ax.set_xscale("log")
            else:
                ax.plot(range(k), values, label=method, linewidth=1.3, marker="." if k == 10 else None)
        ax.legend()
        save(fig, caption, "frequency" if frequency else "recall")

    for base in baselines:
        fig, ax = chart("Class index", "Recall difference (pp)")
        diff = recalls[candidate] - recalls[base]
        ax.bar(range(k), diff, color=np.where(diff >= 0, "#107765", "#b44519"))
        ax.axhline(0, color="black", lw=.8)
        save(fig, f"{candidate} minus {base} · {caption}", f"difference_{base}")

    fig, ax = chart("Frequency group", "Macro recall (%)")
    width = .8 / len(scores)
    for i, (method, values) in enumerate(scores.items()):
        ax.bar(np.arange(3) - .4 + (i + .5) * width,
               [values[key] for key in ("head_recall", "medium_recall", "tail_recall")],
               width, label=method)
    ax.set_xticks(range(3), ["Head", "Medium", "Tail"])
    ax.legend()
    save(fig, caption, "groups")
    fig, ax = chart("Balanced accuracy (%)", "Tail recall (%)")
    for method, values in scores.items():
        ax.scatter(values["balanced_accuracy"], values["tail_recall"], label=method, s=70)
    ax.legend()
    save(fig, caption, "tradeoff")
