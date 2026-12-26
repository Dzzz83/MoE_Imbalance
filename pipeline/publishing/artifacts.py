"""Allowlisted study archives, with reconstruction verified before installation."""

import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from zipfile import ZipFile

from pipeline.runtime import file_sha256


ASSIGNMENT_RUN_FILES = {
    "config.json", "weights.pt", "weight_diagnostics.json", "starting_metrics.json",
    "history.json", "metrics.json", "final.pt", "complete.json",
    "prototype_weight_diagnostics.json", "assignment_finetuning_diagnostics.json",
}


def is_assignment_asset_path(relative):
    parts = PurePosixPath(relative).parts
    if len(parts) == 3 and parts[0] == "diagnostics" and parts[1] in {"seed0", "seed1", "seed2"}:
        return parts[2] in {"scores.pt", "assignment_audit.json"}
    conditions = {"class_balanced", "ot", "strong_ot", "easy_strong", "boundary_strong", "hard_strong"}
    conditions.update(f"shuffled_strong_ot_shuffle{s}" for s in (0, 1, 2))
    return (len(parts) == 4 and parts[0] == "runs" and parts[1] in {"seed0", "seed1", "seed2"}
            and parts[2] in conditions and parts[3] in ASSIGNMENT_RUN_FILES)


def assignment_asset_paths(root, seed=None):
    return cached_asset_paths(root, seed, is_assignment_asset_path)


def is_simple_controls_asset_path(relative):
    parts = PurePosixPath(relative).parts
    if len(parts) == 3 and parts[0] == "diagnostics" and parts[1] in {"seed0", "seed1", "seed2"}:
        return parts[2] in {"geometry.pt", "controls.json"}
    conditions = {"cluster_balanced", "prototype_distance", "easy_rank",
                  "cluster_rank_strong", "distance_rank_strong"}
    return (len(parts) == 4 and parts[0] == "runs" and parts[1] in {"seed0", "seed1", "seed2"}
            and parts[2] in conditions and parts[3] in ASSIGNMENT_RUN_FILES)


def cached_asset_paths(root, seed, accept_path):
    paths = []
    for current in ([seed] if seed is not None else (0, 1, 2)):
        folders = [root / f"diagnostics/seed{current}"]
        folders.extend(p for p in sorted((root / f"runs/seed{current}").glob("*"))
                       if (p / "complete.json").is_file())
        for folder in folders:
            for path in sorted(folder.glob("*")):
                relative = path.relative_to(root).as_posix()
                if path.is_file() and accept_path(relative):
                    paths.append(relative)
    return paths


def is_controlled_bias_asset_path(relative):
    from pipeline.controlled_bias_reporting import GATE_ONE, GATE_TWO
    from pipeline.run_controlled_bias import RUN_FILES

    parts = PurePosixPath(relative).parts
    if parts in (("preparation", "sampling.pt"), ("preparation", "sampling.json"), ("preparation", "complete.json")):
        return True
    if len(parts) == 3 and parts[0] == "diagnostics" and parts[1] in {"seed0", "seed1", "seed2"}:
        return parts[2] in {"geometry.pt", "weights.pt", "diagnostics.json"}
    return (len(parts) == 4 and parts[0] == "runs" and parts[1] in {"seed0", "seed1", "seed2"}
            and parts[2] in GATE_ONE + GATE_TWO and parts[3] in RUN_FILES | {"complete.json"})


def controlled_bias_asset_paths(study, seed=None):
    # Every incremental archive includes all frozen preparation. A receipt for
    # seed 0 must not refer to missing seed-1/2 weight or geometry files on restore.
    folders = [study / "preparation"]
    folders.extend(study / f"diagnostics/seed{i}" for i in (0, 1, 2))
    for current in ([seed] if seed is not None else (0, 1, 2)):
        folders.extend(folder for folder in (study / f"runs/seed{current}").glob("*")
                       if (folder / "complete.json").is_file())

    paths = []
    for folder in folders:
        for path in folder.glob("*"):
            relative = path.relative_to(study).as_posix()
            if path.is_file() and is_controlled_bias_asset_path(relative):
                paths.append(relative)
    return sorted(paths)


def is_followup_asset_path(relative):
    from pipeline.experiments.followups.weights import FEATURE_CONDITIONS, IMAGE_CONDITIONS
    from pipeline.run_ot_followups import FEATURE_RUN_FILES

    parts = PurePosixPath(relative).parts
    if PurePosixPath(relative).is_absolute() or ".." in parts:
        return False
    if len(parts) == 3 and parts[0] == "diagnostics" and parts[1] in {"seed0", "seed1", "seed2"}:
        return parts[2] in {"preparation.pt", "preparation_report.json"}
    if len(parts) == 6 and parts[:2] == ("attempts", "runs") and re.fullmatch(r"attempt[1-9][0-9]*", parts[4]):
        parts = ("runs", parts[2], parts[3], parts[5])
    return (len(parts) == 4 and parts[0] == "runs" and parts[1] in {"seed0", "seed1", "seed2"}
            and parts[2] in FEATURE_CONDITIONS + IMAGE_CONDITIONS
            and parts[3] in FEATURE_RUN_FILES | {"complete.json", "failure.json"})


def followup_asset_paths(study, seed=None):
    # All three preparations are needed even when only one seed has finished.
    # Include failed attempts so recovery survives the end of a Kaggle session.
    paths = []
    for path in sorted(study.rglob("*")):
        relative = path.relative_to(study).as_posix()
        if path.is_file() and is_followup_asset_path(relative):
            parts = PurePosixPath(relative).parts
            run_seed = parts[2] if parts[0] == "attempts" else parts[1]
            if parts[0] == "diagnostics" or seed is None or run_seed == f"seed{seed}":
                paths.append(relative)
    return paths


def restore_cached_study(published_root, local, download_asset, accept_path, run_files=None):
    """Restore a report tree and only its allowlisted, receipted binary artifacts."""
    if run_files is None:
        run_files = ASSIGNMENT_RUN_FILES
    if local.exists():
        return local
    published = published_root / "reports/study_config.json"
    if not published.is_file():
        return local
    manifest = json.loads((published_root / "manifest.json").read_text())
    for relative, digest in manifest["report_hashes"].items():
        parts = PurePosixPath(relative).parts
        if (not parts or ".." in parts or PurePosixPath(relative).is_absolute()
                or file_sha256(published_root / "reports" / relative) != digest):
            raise ValueError(f"Published cached-study report changed: {relative}")
    asset_report = published_root / "reports/study_assets.json"
    if not asset_report.is_file():
        raise ValueError("Published assignment study has no reusable continuation assets")
    assets = json.loads(asset_report.read_text())
    selected = [assets["complete"]] if "complete" in assets else list(assets["seeds"].values())
    local.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cached-study-restore-", dir=local.parent) as temporary:
        staged = Path(temporary) / "study"
        shutil.copytree(published_root / "reports", staged)
        for index, asset in enumerate(selected):
            archive_path = Path(temporary) / f"asset{index}.zip"
            download_asset(asset["asset_id"], archive_path)
            if file_sha256(archive_path) != asset["sha256"]:
                raise ValueError("Assignment continuation archive checksum mismatch")
            with ZipFile(archive_path) as archive:
                names = archive.namelist()
                if (len(names) != len(set(names)) or sorted(names) != sorted(asset["paths"])
                        or any(not accept_path(name) for name in names)):
                    raise ValueError("Unexpected assignment continuation archive entries")
                for name in names:
                    contents = archive.read(name)
                    target = staged / name
                    if target.suffix == ".json" and (not target.is_file() or target.read_bytes() != contents):
                        raise ValueError(f"Continuation archive disagrees with published JSON: {name}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(contents)
        # Each completed published run must actually have its binary artifacts.
        for receipt in staged.glob("runs/*/*/complete.json"):
            saved = json.loads(receipt.read_text())
            for name, digest in saved["files"].items():
                if name not in run_files or not (receipt.parent / name).is_file():
                    raise ValueError("Incomplete published continuation archive")
                if file_sha256(receipt.parent / name) != digest:
                    raise ValueError("Changed published continuation artifact")
        staged.rename(local)
    return local
