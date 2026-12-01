"""Check direct SSD-to-Drive checkpoint/preview copying and retention."""

import errno
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools.colab.drive_checkpoints import (
    CHECKPOINT_FILES,
    MANAGED_MARKER,
    RUN_FILES_MARKER,
    UPLOAD_MARKER,
    DriveCheckpointPublisher,
    completed_checkpoints,
)


class TestDriveCheckpointPublisher(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.drive_dir = self.root / "drive-run"
        self.drive_dir.mkdir()
        self.staging_dir = self.root / "ssd-staging"
        self.staging_dir.mkdir()
        self.checkpoint = self.staging_dir / "step-000002"
        self.checkpoint.mkdir()
        for name in CHECKPOINT_FILES:
            (self.checkpoint / name).write_bytes(name.encode())

        self.publisher = DriveCheckpointPublisher.__new__(DriveCheckpointPublisher)
        self.publisher.output_dir = self.drive_dir
        self.publisher.staging_dir = self.staging_dir
        self.publisher.keep_last = 1
        self.publisher.copied_run_files = set()

    def test_publishes_directly_with_complete_json_last(self):
        copied_order = []
        real_copy = __import__("shutil").copyfile

        def track_copy(src, dst):
            copied_order.append(Path(src).name)
            return real_copy(src, dst)

        with mock.patch("tools.colab.drive_checkpoints.shutil.copyfile", side_effect=track_copy):
            self.publisher.publish(self.checkpoint)

        self.assertEqual(copied_order, list(CHECKPOINT_FILES))
        self.assertEqual(copied_order[-1], "complete.json")
        published = self.drive_dir / "step-000002"
        self.assertTrue((published / MANAGED_MARKER).is_file())
        self.assertTrue((self.checkpoint / UPLOAD_MARKER).is_file())
        self.assertEqual([p.name for p in completed_checkpoints(self.drive_dir)], ["step-000002"])

    def test_sync_run_files_copies_configs_and_previews_and_ignores_logs(self):
        run = self.root / "local-run"
        run.mkdir()
        (run / "launch_config.json").write_text('{"ok": true}\n', encoding="utf-8")
        (run / "console.log").write_text("growing log\n", encoding="utf-8")
        (run / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
        tb = run / "tensorboard"
        tb.mkdir()
        (tb / "events.out.tfevents.1").write_bytes(b"tb")
        sample = run / "samples" / "step-000300" / "pair-000.jpg"
        sample.parent.mkdir(parents=True)
        sample.write_bytes(b"preview-jpg")
        sample.with_suffix(".json").write_text('{"seed": 1}\n', encoding="utf-8")

        self.publisher.sync_run_files(run)

        self.assertTrue((self.drive_dir / "launch_config.json").is_file())
        self.assertEqual((self.drive_dir / "samples" / "step-000300" / "pair-000.jpg").read_bytes(), b"preview-jpg")
        self.assertEqual((self.drive_dir / "samples" / "step-000300" / "pair-000.json").read_text(), '{"seed": 1}\n')
        self.assertFalse((self.drive_dir / "console.log").exists())
        self.assertFalse((self.drive_dir / "metrics.jsonl").exists())
        self.assertFalse((self.drive_dir / "tensorboard").exists())

    def test_publish_pending_and_prune_keep_last(self):
        run = self.root / "local-run"
        run.mkdir()
        (run / "launch_config.json").write_text("{}\n", encoding="utf-8")

        self.publisher.publish_pending(run)
        self.assertTrue((self.checkpoint / UPLOAD_MARKER).is_file())
        self.assertTrue((self.checkpoint / RUN_FILES_MARKER).is_file())

        next_ckpt = self.staging_dir / "step-000003"
        next_ckpt.mkdir()
        for name in CHECKPOINT_FILES:
            (next_ckpt / name).write_bytes(b"next save")
        self.publisher.publish_pending(run)

        self.assertFalse(self.checkpoint.exists())
        self.assertFalse((self.drive_dir / "step-000002").exists())
        self.assertTrue((self.drive_dir / "step-000003").is_dir())

    def test_retention_preserves_unmanaged_manual_backups(self):
        manual = self.drive_dir / "step-000000"
        manual.mkdir()
        old = self.drive_dir / "step-000001"
        old.mkdir()
        (old / MANAGED_MARKER).write_text("managed\n", encoding="utf-8")
        latest = self.drive_dir / "step-000002"
        latest.mkdir()
        (latest / MANAGED_MARKER).write_text("managed\n", encoding="utf-8")

        self.publisher.prune()
        self.assertTrue(manual.is_dir())
        self.assertFalse(old.exists())
        self.assertTrue(latest.is_dir())

    @mock.patch("tools.colab.drive_checkpoints.time.sleep")
    def test_watch_retries_fuse_io_error_without_crashing_and_drains_on_exit(self, sleep):
        self.publisher.publish_pending = mock.Mock(
            side_effect=[OSError(errno.EIO, "Input/output error"), None, None]
        )
        self.publisher.sync_run_files = mock.Mock()
        stop = mock.Mock()
        stop.is_set.side_effect = [False, False, True]
        self.publisher.watch(stop, self.root, sync_interval=60)
        self.assertEqual(self.publisher.publish_pending.call_count, 3)
        self.publisher.sync_run_files.assert_called_once_with(self.root)
        sleep.assert_called_once_with(30)


if __name__ == "__main__":
    unittest.main()
