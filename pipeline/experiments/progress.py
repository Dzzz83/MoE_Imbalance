"""Compact Kaggle progress, separate from completed scientific records."""

import json
from contextlib import contextmanager
from time import monotonic


class Paused(Exception):
    """The requested recovery exercise reached its saved epoch boundary."""


@contextmanager
def timed(folder, operation):
    start = monotonic()
    try:
        yield
    finally:
        with (folder / "timings.jsonl").open("a") as stream:
            print(json.dumps(dict(operation=operation, seconds=monotonic() - start)), file=stream)


class TrainingLog:
    def __init__(self, out, remote, pause):
        self.path = out / "training.log"
        self.remote = remote
        self.pause = pause
        self.delivery_failed = False
        if remote:
            published = remote.output / self.path.name
            if published.exists():
                previous = published.read_text()
                current = self.path.read_text() if self.path.exists() else ""
                if previous.startswith(current):
                    self.path.write_text(previous)
                elif not current.startswith(previous):
                    raise ValueError("Local and published training logs diverged")

    def write(self, job, message):
        with self.path.open("a") as stream:
            print(f"{job.label} | {message}", file=stream)

    def flush(self):
        if self.remote:
            self.delivery_failed = True
            self.remote.publish_log(self.path)
            self.delivery_failed = False

    def epoch(self, job, row, remaining):
        epoch = row["epoch"]
        if epoch not in (1, 3, 5) and epoch % 10:
            return
        message = (f"epoch {epoch}/{job.settings['epochs']} loss {row['loss']:.4f} "
                   f"train {row['training_accuracy']:.2%}")
        for key, label in (("validation_accuracy", "val"), ("balanced_accuracy", "BA"),
                           ("tail_recall", "Tail")):
            if row.get(key) is not None:
                message += f" {label} {row[key]:.2%}"
        pause = self.pause and epoch == 5
        self.write(job, message + (f" ETA {remaining:.0f}s" if not pause else " paused"))
        self.flush()
        if pause:
            raise Paused
