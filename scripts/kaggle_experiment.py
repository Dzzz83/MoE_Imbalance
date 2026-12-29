"""Bootstrap a pinned experiment from a thin Kaggle notebook."""

import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def git(folder, *args, env=None):
    result = subprocess.run(["git", *args], cwd=folder, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Git {args[0]} failed. Check credentials, connectivity and the pinned revision.")
    return result.stdout.strip()


def checkout(repo, workspace, label, env):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", label):
        raise ValueError("Invalid experiment name")
    results = workspace / "results"
    source = workspace / "source"
    for directory in (results, source):
        directory.mkdir()
        git(directory, "init", "-q")
        git(directory, "remote", "add", "origin", repo)
    if git(results, "ls-remote", "--heads", "origin", "results", env=env):
        git(results, "fetch", "--depth=1", "origin", "refs/heads/results", env=env)
        git(results, "checkout", "-b", "results", "FETCH_HEAD")
    else:
        git(results, "checkout", "--orphan", "results")
    pin = results / "managed" / "experiments" / label / "plan.json"
    ref = json.loads(pin.read_text())["revision"] if pin.exists() else "refs/heads/master"
    if pin.exists() and not re.fullmatch("[0-9a-f]{40}", ref):
        raise ValueError("Invalid source pin")
    git(source, "fetch", "--depth=1", "origin", ref, env=env)
    git(source, "checkout", "--detach", "FETCH_HEAD")
    return source, results


# Run in the pinned checkout, including for experiments predating timing uploads.
# The bootstrap must remain self-contained when pasted into a notebook.
TIMING_UPLOAD = """
import json
import math
import sys
from pathlib import Path
from uuid import UUID, uuid4

from pipeline.experiments import storage
from pipeline.experiments.publication import push, retry
from pipeline.runtime import atomic_write_json


def timings(folder, allowed):
    path = folder / "timings.jsonl"
    rows = []
    if path.is_file():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            operation, seconds = row["operation"], row["seconds"]
            if operation not in allowed or not math.isfinite(seconds) or seconds < 0:
                raise ValueError("Invalid timing record")
            rows.append(dict(operation=operation, seconds=seconds))
    return rows


def reused_jobs(folder, jobs):
    # Event reasons can contain private exception details. Publish only known labels.
    path = folder / "events.jsonl"
    if not path.exists():
        return []
    events = map(json.loads, path.read_text().splitlines())
    reused = {event["job"] for event in events
              if event["previous"] == event["state"] == "completed"}
    return [job.label for job in jobs if job.label in reused]


root, checkout = map(Path, sys.argv[1:3])
paths = []
for label in sys.argv[3:]:
    local = storage.experiment_dir(root, label)
    remote = storage.experiment_dir(checkout / "managed", label)
    if not (local / "timings.jsonl").exists():
        continue
    plan = storage.load(local / "plan.json")
    if plan != storage.load(remote / "plan.json"):
        raise ValueError("Timing records belong to a different experiment")
    jobs = storage.jobs(root, plan).values()
    operations = {"plan", "progress"} | {"publish " + job.label for job in jobs}
    record = dict(publication=timings(local, operations), checkpoints={}, reused=reused_jobs(local, jobs))
    for job in jobs:
        rows = timings(job.work, {"checkpoint"})
        if rows:
            record["checkpoints"][job.label] = [row["seconds"] for row in rows]
    session = local / "timing-session"
    if not session.exists():
        session.write_text(uuid4().hex)
    dest = remote / "timings" / (UUID(session.read_text()).hex + ".json")
    dest.parent.mkdir(exist_ok=True)
    atomic_write_json(dest, record)
    paths.append(dest)
if paths:
    retry(lambda: push(checkout, paths))
"""


def publish_timings(source, results, env, labels, root=Path("/kaggle/working/managed")):
    # The final publication duration is only known after the worker returns.
    subprocess.run([sys.executable, "-c", TIMING_UPLOAD, str(root), str(results), *labels],
                   cwd=source, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def launch(repository, experiment, *, name=None, methods=(), seeds=(), keep=(), publish=True,
           score_final=False, pause_ce=False, benchmark=False):
    from kaggle_secrets import UserSecretsClient

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or not re.fullmatch(r"[\w-]+", experiment):
        raise ValueError("Expected owner/repository and an experiment filename stem")
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_COUNT="1",
               GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
               GIT_CONFIG_VALUE_0=f"Authorization: Basic {auth}")
    label = name or experiment
    with TemporaryDirectory() as tmp:
        source, results = checkout(f"https://github.com/{repository}.git", Path(tmp), label, env)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "PyYAML>=6", "requests>=2.31"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        options = dict(repository=repository, experiment=experiment, name=label, methods=methods,
                       seeds=seeds, keep=keep, publish=publish, score_final=score_final,
                       pause_ce=pause_ce, benchmark=benchmark, results=str(results))
        subprocess.run([sys.executable, "-m", "pipeline.experiments.kaggle", json.dumps(options)],
                       cwd=source, env=dict(env, EXPERIMENT_TOKEN=token), check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if publish:
            labels = [label, label + "-test"] if score_final else [label]
            publish_timings(source, results, env, labels)
