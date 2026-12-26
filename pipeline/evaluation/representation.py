"""Optional validation-only probe of a frozen backbone, separate from study scores."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pipeline.evaluation.metrics import compute_metrics, group_means
from pipeline.model import create_experiment_model
from pipeline.prepare import load_train_validation
from pipeline.runtime import resolve_device, write_json
from pipeline.training.baselines import fit_counts
from pipeline.training.diagnostics import fit_view
from pipeline.training.recovery import read_checkpoint


def normalize(features):
    norms = features.norm(dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Zero or nonfinite feature or prototype norm")
    return features / norms


def prototype_scores(fit, labels, validation, classes):
    unit = normalize(fit)
    centers = torch.stack([unit[labels == i].mean(0) for i in range(classes)])
    return (normalize(validation) @ normalize(centers).T).numpy()


def norm_summary(features, data):
    norms = features.norm(dim=1).numpy()
    means = [float(norms[data.labels == i].mean()) for i in range(len(data.retained_counts))]
    return dict(per_class=means, groups=group_means({"feature_norm": means}, data.retained_counts))


@torch.inference_mode()
def probe(checkpoint, folder, output, device="cpu"):
    checkpoint, output = Path(checkpoint), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if checkpoint.name != "final.pt":
        raise ValueError("Use the final validation checkpoint")
    config = json.loads((checkpoint.parent / "config.json").read_text())["config"]
    if config["partition"] != "validation":
        raise ValueError("Only fixed validation fits are supported")
    saved = read_checkpoint(checkpoint, config, complete=True)
    name = config["dataset"]
    train, validation = load_train_validation(folder, name)
    if (train.source_hashes != config["source_hashes"] or len(train) != config["training_size"]
            or fit_counts(train.labels, config["classes"]) != config["fit_counts"]):
        raise ValueError("Checkpoint and prepared data disagree")
    device = resolve_device(device)
    model = create_experiment_model(name, config["seed"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval().to(device)

    def extract(data):
        batches = DataLoader(data, batch_size=config["evaluation_batch_size"], shuffle=False)
        return torch.cat([model.backbone(x.to(device)).cpu() for x, _ in batches])

    fit, held = extract(fit_view(train)), extract(validation)
    logits = prototype_scores(fit, train.labels, held, config["classes"])
    linear = model.fc(held.to(device)).cpu().numpy()

    def summarize(scores):
        metrics = compute_metrics(scores, validation.labels, validation.retained_counts)
        return {k: metrics[k] for k in ("balanced_accuracy", "head_recall", "medium_recall", "tail_recall")}

    result = dict(config=config, fit_norms=norm_summary(fit, train),
                  validation_norms=norm_summary(held, validation),
                  linear=summarize(linear), cosine_ncm=summarize(logits))
    write_json(output, result)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    print(probe(**vars(parser.parse_args())))
