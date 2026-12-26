"""Create shared inputs, invoke one training method, and save its final model."""

import argparse
import json
from pathlib import Path

from pipeline.config_paths import config_path
from pipeline.data import load_training_data
from pipeline.methods import baseline, finetuning, reweighting
from pipeline.model import create_model
from pipeline.runtime import resolve_device, save_checkpoint, seed_everything, write_json

# A method supplies its training function and its own option preparation function.
METHODS = {
    "sava_finetuning": (finetuning.train_sava, finetuning.prepare_sava_options),
    "baseline": (baseline.train, baseline.prepare_method_options),
    "reweighting": (reweighting.train, reweighting.prepare_method_options),
    "uniform_finetuning": (finetuning.train_uniform, finetuning.prepare_uniform_options),
    "ot_finetuning": (finetuning.train_ot, finetuning.prepare_ot_options),
    "prototype_finetuning": (finetuning.train_prototype, finetuning.prepare_prototype_options),
}


def resolve_config(config):
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    allowed = {"method", "train_data", "seed", "batch_size", "num_workers", "method_options"}
    unknown = config.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown configuration settings: {', '.join(sorted(unknown))}")
    default_config = {
        "seed": 0,
        "batch_size": 128,
        "num_workers": 4,
        "method_options": {},
    }
    training_config = default_config | config
    if not isinstance(training_config.get("method"), str) or training_config["method"] not in METHODS:
        raise ValueError(f"Unknown method; available methods: {', '.join(METHODS)}")
    if not isinstance(training_config.get("train_data"), str) or not training_config["train_data"]:
        raise ValueError("train_data must be a prepared-data file path")
    for name, minimum in (("seed", 0), ("batch_size", 1), ("num_workers", 0)):
        if type(training_config[name]) is not int or training_config[name] < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if training_config["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32")
    if not isinstance(training_config["method_options"], dict):
        raise ValueError("method_options must be a JSON object")
    _, prepare_method_options = METHODS[training_config["method"]]
    training_config["method_options"] = prepare_method_options(
        training_config["method_options"]
    )
    return training_config


def run_training(config, output_dir, device="cpu"):
    config = resolve_config(config)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output folder already exists: {output_dir}")
    device = resolve_device(device)
    train_data = load_training_data(config["train_data"])
    seed_everything(config["seed"])
    model = create_model().to(device)
    output_dir.mkdir(parents=True)
    write_json(output_dir / "config.json", config)
    train_method, _ = METHODS[config["method"]]
    history = train_method(model, train_data, config, output_dir, device)
    write_json(output_dir / "history.json", history)
    checkpoint_path = output_dir / "final.pt"
    save_checkpoint(checkpoint_path, model, config, train_data)
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        config = json.loads(config_path(args.config).read_text())
        checkpoint = run_training(config, args.output_dir, args.device)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(f"Saved final checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
