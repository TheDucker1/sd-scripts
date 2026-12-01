"""Copy completed local checkpoints and previews to mounted Google Drive while Colab training runs.

All live training writes stay on Colab SSD. A background worker copies completed
checkpoints (writing complete.json last) and write-once run files (configs and
preview images/metadata) directly to /content/drive via shutil.copyfile + os.sync.
Growing logs (console.log, metrics.jsonl, tensorboard) are intentionally skipped
to avoid repeatedly overwriting files on Colab Drive FUSE.
"""

import hashlib
import os
import re
import shutil
import time
from pathlib import Path


CHECKPOINT_FILES = ("adapter_model.safetensors", "adapter_config.json", "training_state.pt", "complete.json")
UPLOAD_MARKER = ".drive-confirmed"
RUN_FILES_MARKER = ".drive-run-files-confirmed"
MANAGED_MARKER = ".sd-scripts-managed"


def checkpoint_step(name):
    match = re.fullmatch(r"step-(\d+)", name)
    return int(match[1]) if match else None


def completed_checkpoints(root):
    root = Path(root)
    if not root.is_dir():
        return []
    checkpoints = (path for path in root.iterdir() if checkpoint_step(path.name) is not None
                   and path.is_dir() and not path.is_symlink()
                   and all((path / name).is_file() for name in CHECKPOINT_FILES))
    return sorted(checkpoints, key=lambda path: checkpoint_step(path.name))


def file_signature(path):
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    return str(path.stat().st_size), checksum


def _sync_filesystem():
    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass


class DriveCheckpointPublisher:
    def __init__(self, output_dir, keep_last):
        if not isinstance(keep_last, int) or keep_last < 0:
            raise ValueError("KEEP_LAST must be a nonnegative integer")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        run_key = hashlib.sha256(str(self.output_dir).encode("utf-8")).hexdigest()[:16]
        self.staging_dir = Path("/content/anima-checkpoint-staging") / run_key
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.copied_run_files = set()

    def _ensure_mount_ready(self):
        if not self.output_dir.is_dir():
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def publish(self, checkpoint):
        self._ensure_mount_ready()
        final_dir = self.output_dir / checkpoint.name
        final_dir.mkdir(parents=True, exist_ok=True)
        marker = final_dir / MANAGED_MARKER
        if not marker.is_file():
            marker.write_text("managed\n", encoding="utf-8")

        # Copy payload files first and complete.json last so an interrupted copy
        # is never treated as a completed checkpoint on resume.
        for name in CHECKPOINT_FILES:
            source = checkpoint / name
            target = final_dir / name
            expected_size = source.stat().st_size
            if target.is_file() and target.stat().st_size == expected_size:
                continue
            shutil.copyfile(source, target)

        _sync_filesystem()
        (checkpoint / UPLOAD_MARKER).write_text(str(final_dir), encoding="utf-8")
        print(f"Drive verified {checkpoint.name} (all four files)", flush=True)

    def prune(self):
        confirmed = [path for path in completed_checkpoints(self.staging_dir) if (path / UPLOAD_MARKER).is_file()]
        for old in confirmed[:-1]:
            if old.resolve().parent == self.staging_dir.resolve():
                shutil.rmtree(old)

        if self.keep_last and self.output_dir.is_dir():
            managed = [
                path for path in self.output_dir.iterdir()
                if checkpoint_step(path.name) is not None
                and path.is_dir()
                and not path.is_symlink()
                and (path / MANAGED_MARKER).is_file()
            ]
            managed.sort(key=lambda path: checkpoint_step(path.name))
            for old in managed[:-self.keep_last]:
                shutil.rmtree(old)

    def publish_pending(self, run_dir=None):
        processed = False
        for checkpoint in completed_checkpoints(self.staging_dir):
            uploaded = (checkpoint / UPLOAD_MARKER).is_file()
            run_files_uploaded = run_dir is None or (checkpoint / RUN_FILES_MARKER).is_file()
            if uploaded and run_files_uploaded:
                continue
            if not uploaded:
                print(f"Copying {checkpoint.name} from Colab SSD to Drive", flush=True)
                self.publish(checkpoint)
            if not run_files_uploaded:
                self.sync_run_files(run_dir)
                (checkpoint / RUN_FILES_MARKER).write_text("verified\n", encoding="utf-8")
            processed = True
        if processed:
            try:
                self.prune()
            except OSError as error:
                print(f"Checkpoint copied. Retention will retry after the next copy: {error}", flush=True)

    def sync_run_files(self, run_dir):
        """Copy write-once configs and preview images/metadata to Drive."""
        self._ensure_mount_ready()
        run_dir = Path(run_dir).resolve()
        paths = [run_dir / name for name in ("config.json", "launch_config.json")]
        paths += list((run_dir / "samples").rglob("*.jpg")) + list((run_dir / "samples").rglob("*.json"))

        copied = 0
        for path in paths:
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(run_dir)
            key = str(relative)
            if key in self.copied_run_files:
                continue
            destination = self.output_dir / relative
            expected_size = path.stat().st_size
            if destination.is_file() and destination.stat().st_size == expected_size:
                self.copied_run_files.add(key)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            self.copied_run_files.add(key)
            copied += 1

        if copied:
            _sync_filesystem()
            print(f"Drive synchronized {copied} run files (configs and previews)", flush=True)

    def watch(self, stop, run_dir=None, sync_interval=None):
        # Accept the old notebook's sync_interval argument for compatibility.
        delay = 30
        finish_retries = 0
        while True:
            finishing = stop.is_set()
            try:
                self.publish_pending(run_dir)
                if finishing and run_dir is not None:
                    self.sync_run_files(run_dir)
                    _sync_filesystem()
            except OSError as error:
                if finishing:
                    finish_retries += 1
                    if finish_retries > 2:
                        print(
                            f"Drive mount unavailable on exit ({error}); "
                            f"leaving queued checkpoints on SSD in {self.staging_dir}.",
                            flush=True,
                        )
                        return
                print(
                    f"Drive mount unavailable or I/O error ({error}); "
                    f"retrying queued saves in {delay}s. SSD checkpoints remain queued.",
                    flush=True,
                )
                time.sleep(delay)
                delay = min(delay * 2, 300)
                continue
            delay = 30
            if finishing:
                return
            stop.wait(2)
