"""Incremental results-branch commits and checksum-addressed release assets."""

import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from pipeline.evaluation.compare import FUNDAMENTAL
from pipeline.experiments.progress import timed
from pipeline.experiments.storage import load, save_once
from pipeline.runtime import atomic_write_json, file_sha256


class TransientError(Exception):
    pass


def retry(action):
    for attempt in range(4):
        try:
            return action()
        except (TransientError, requests.Timeout, requests.ConnectionError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


class Assets:
    """Release assets never enter the Git index."""

    def __init__(self, slug, token, revision):
        self.api = f"https://api.github.com/repos/{slug}/releases"
        self.upload = f"https://uploads.github.com/repos/{slug}/releases"
        self.headers = {"Authorization": f"Bearer {token}"}
        self.revision = revision

    def request(self, url, *, missing=False, method="GET", **kwargs):
        headers = {**self.headers, **kwargs.pop("headers", {})}
        response = requests.request(method, url, headers=headers,
                                    timeout=(10, 120), **kwargs)
        if response.status_code == 404 and missing:
            return None
        if response.status_code in (408, 429) or response.status_code >= 500:
            raise TransientError(f"GitHub returned {response.status_code}")
        response.raise_for_status()
        return response

    def upload_file(self, job, path):
        checksum = file_sha256(path)
        filename = checksum + path.suffix
        tag = "managed-" + job.key.split("/")[-1]
        response = self.request(f"{self.api}/tags/{tag}", missing=True)
        if response is None:
            response = self.request(self.api, method="POST", json=dict(tag_name=tag, target_commitish=self.revision,
                                                       prerelease=True, make_latest="false"))
        release = response.json()
        for item in release["assets"]:
            if item["name"] == filename:
                if item["size"] != path.stat().st_size or item["state"] != "uploaded":
                    raise ValueError("Incomplete existing release asset")
                return dict(id=item["id"], sha256=checksum)
        with path.open("rb") as stream:
            item = self.request(f"{self.upload}/{release['id']}/assets?name={filename}",
                                method="POST", data=stream, headers={"Content-Type": "application/octet-stream"}).json()
        return dict(id=item["id"], sha256=checksum)

    def download(self, asset, path):
        response = self.request(f"{self.api}/assets/{int(asset['id'])}",
                                headers={"Accept": "application/octet-stream"})
        path.write_bytes(response.content)
        if file_sha256(path) != asset["sha256"]:
            raise ValueError("Release asset checksum mismatch")


def push(checkout, paths):
    """Only commit selected records. Never force-push or stage a working directory."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=checkout, capture_output=True, text=True)
    paths = [str(path.relative_to(checkout)) for path in paths]
    git("add", "--", *paths).check_returncode()
    diff = git("diff", "--cached", "--quiet", "--", *paths)
    if diff.returncode == 1:
        git("-c", "user.name=Experiment runner", "-c", "user.email=runner@users.noreply.github.com",
            "commit", "-m", "results: record matched experiment progress", "--", *paths).check_returncode()
    else:
        diff.check_returncode()
    sent = git("push", "origin", "HEAD:refs/heads/results")
    if sent.returncode:
        reason = sent.stderr.lower()
        if any(x in reason for x in ("403", "401", "authentication", "permission", "denied")):
            raise PermissionError("GitHub refused publication. Check repository permissions.")
        if "rejected" in reason or "non-fast-forward" in reason:
            raise RuntimeError("Results branch advanced. Relaunch with a fresh results checkout.")
        raise TransientError("Could not push results")


def restore(job, source, assets):
    manifest = load(source / "published.json")
    if load(source / "identity.json")["settings"] != job.settings:
        raise ValueError("Published fit identity mismatch")
    for key in manifest["records"]:
        if Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError("Invalid record path")
    if job.folder.exists():
        # Detect conflicting local records before treating a remote run as reusable.
        if (job.folder / "pruned.json").exists():
            return
        for key, checksum in manifest["records"].items():
            path = job.folder / key
            if path.is_file() and file_sha256(path) != checksum:
                raise ValueError("Published and local records disagree")
        return
    job.folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=job.folder.parent) as tmp:
        folder = Path(tmp)
        for key, checksum in manifest["records"].items():
            path = source / key
            if not path.resolve().is_relative_to(source.resolve()) or file_sha256(path) != checksum:
                raise ValueError("Invalid published record")
            (folder / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, folder / key)
        for key, asset in manifest["assets"].items():
            if key == "checkpoint" and job.settings["partition"] != "full":
                continue
            path = job.work / "final.pt" if key == "checkpoint" else job.report / "predictions.npz"
            target = folder / path.relative_to(job.folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            assets.download(asset, target)
        atomic_write_json(folder / "published.json", manifest)
        folder.rename(job.folder)


class Publisher:
    def __init__(self, checkout, assets, keep=()):
        self.checkout = Path(checkout)
        self.assets = assets
        self.keep = set(keep)
        self.published = set()

    def start(self, label, plan, tasks, out):
        self.published.clear()
        self.plan = plan
        self.output = self.checkout / "managed" / "experiments" / label
        path = self.output / "plan.json"
        save_once(path, plan)
        paths = [path]
        if (out / "benchmark.json").exists() and not (self.output / "benchmark.json").exists():
            dest = self.output / "benchmark.json"
            shutil.copyfile(out / "benchmark.json", dest)
            paths.append(dest)
        with timed(out, "plan"):
            retry(lambda: push(self.checkout, paths))
        for job in tasks.values():
            source = self.checkout / "managed" / "runs" / job.key
            if (source / "published.json").exists():
                retry(lambda: restore(job, source, self.assets))
                self.published.add(job.key)
        pending = out / "pending.json"
        if pending.exists():
            job = next(j for j in tasks.values() if j.key == load(pending)["key"])
            if job.inspect()[0] not in ("completed", "failed"):
                raise ValueError("Pending publication is missing valid local outputs")
            self.publish(label, job, out)

    def publish_log(self, path):
        dest = self.output / path.name
        shutil.copyfile(path, dest)
        with timed(path.parent, "progress"):
            retry(lambda: push(self.checkout, [dest]))

    def publish(self, label, job, out):
        pending = out / "pending.json"
        summary = self.output / "summary.json"
        if (job.key in self.published and not pending.exists() and summary.exists()
                and summary.read_bytes() == (out / "summary.json").read_bytes()):
            return
        save_once(pending, {"key": job.key})
        with timed(out, f"publish {job.label}"):
            retry(lambda: self._publish(job, out))
        self.published.add(job.key)
        pending.unlink()

    def _publish(self, job, out):
        target = self.checkout / "managed" / "runs" / job.key
        paths = []
        if not (target / "published.json").exists():
            manifest = {"assets": {}, "records": {}}
            files = [job.folder / "identity.json", job.folder / "failure.json", job.folder / "final.json",
                     job.work / "config.json", job.work / "failure.json"]
            if job.report.exists():
                files += [job.report / key for key in ("run.json", "metrics.json", "history.json", "per_class.csv")]
            else:
                files += [job.work / key for key in ("classifier.json", "history.json", "costs.json")]
            for source in files:
                if source.is_file():
                    key = str(source.relative_to(job.folder))
                    dest = target / key
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, dest)
                    manifest["records"][key] = file_sha256(dest)
            predictions = job.report / "predictions.npz"
            if predictions.exists():
                manifest["assets"]["predictions"] = self.assets.upload_file(job, predictions)
            variant = job.settings["variant"]
            retain = (variant in FUNDAMENTAL or variant in self.keep or job.settings["partition"] == "full"
                      or self.plan["stage"] in ("confirmation", "final"))
            final = job.work / "final.pt"
            if retain and final.exists():
                manifest["assets"]["checkpoint"] = self.assets.upload_file(job, final)
            atomic_write_json(target / "published.json", manifest)
        else:
            manifest = load(target / "published.json")
            if any(file_sha256(job.folder / key) != checksum for key, checksum in manifest["records"].items()):
                raise ValueError("Refusing to replace different published results")
        paths.extend(target / key for key in manifest["records"])
        paths.append(target / "published.json")
        dest = self.output / "summary.json"
        shutil.copyfile(out / "summary.json", dest)
        paths.append(dest)
        log = out / "training.log"
        if log.exists():
            dest = self.output / log.name
            if dest.exists() and not log.read_text().startswith(dest.read_text()):
                raise ValueError("Refusing to overwrite newer training progress")
            shutil.copyfile(log, dest)
            paths.append(dest)
        push(self.checkout, paths)
