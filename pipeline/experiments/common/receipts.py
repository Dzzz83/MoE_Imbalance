"""Verify completed runs without resuming interrupted optimizers."""

import json

from pipeline.runtime import atomic_write_json, file_sha256


def completed_run(output_dir, identity):
    """Reuse only completed, unchanged runs; never resume an interrupted optimizer."""
    if not output_dir.exists():
        return False
    receipt_path = output_dir / "complete.json"
    if not receipt_path.exists():
        raise FileExistsError(f"Incomplete run exists: {output_dir}; preserve it and choose a new study folder")
    receipt = json.loads(receipt_path.read_text())
    if receipt["inputs"] != identity:
        raise ValueError(f"Run inputs changed: {output_dir}")
    for name, digest in receipt["files"].items():
        if file_sha256(output_dir / name) != digest:
            raise ValueError(f"Completed run file changed: {output_dir / name}")
    return True


def finish_run(output_dir, identity):
    atomic_write_json(output_dir / "complete.json", {
        "inputs": identity,
        "files": {p.name: file_sha256(p) for p in output_dir.iterdir() if p.is_file()},
    })
