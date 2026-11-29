"""Synthetic manual folder/nested tar fixtures; no HF calls or real models."""

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import tarfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from library.danbooru_index import IMAGE_DTYPE, file_sha256, load_artist_index, write_index_arrays
from library.moss_image_artist_dataset import MossArtistPairs
from tools.colab.prepare_artist_archive import download_metadata_file, eligible_post, fetch_missing_posts, prepare_archive


class TestPrepareArtistArchive(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "danbooru-artists-512.tar"
        self.output, self.cache = self.root / "staged", self.root / "metadata-cache"
        self.revision = "a" * 40
        # Artist A has 21 pairs, B only 15. An A outlier has no date partner.
        self.ids = list(range(100, 108)) + list(range(200, 206))
        self.records = {i: (1700000000 + ((i - 100) if i < 107 else 800) * 86400, "a")
                        for i in range(100, 108)}
        self.records.update({i: (1700000000 + (i - 200) * 86400, "b") for i in range(200, 206)})
        self.payloads = {}
        for post_id in self.ids + [300, 1000]:
            buffer = io.BytesIO()
            Image.new("RGB", (64, 64), (post_id % 256, post_id // 256, 30)).save(buffer, format="PNG")
            self.payloads[post_id] = buffer.getvalue()

    @staticmethod
    def add(archive, name, payload):
        member = tarfile.TarInfo(name)
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))

    def pack(self, embedded=True, corrupt_index=False):
        rows = np.zeros(len(self.ids), dtype=IMAGE_DTYPE)
        rows["id"] = self.ids
        for row in rows:
            row["timestamp"], artist = self.records[int(row["id"])]
            row["artist"] = {"a": 0, "b": 1}[artist]
        rows["width"], rows["height"], rows["offset"], rows["size"] = 1024, 1024, 512, 100
        index = self.root / "source-index.npz"
        write_index_arrays(index, images=rows, artists=np.asarray(["a", "b"]))
        manifest = dict(version=1, complete=True, repo_id="nyanko7/danbooru2023", revision=self.revision,
                        index_file="artist-index.npz", index_sha256=file_sha256(index),
                        archives=[dict(size=10240)], pair_max_days=365, image_count=len(rows), artist_count=2)
        with tarfile.open(self.source, "w") as outer:
            for number, ids in ((0, self.ids[::2] + [300]), (1, self.ids[1::2]), (102, [1000])):
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode="w") as inner:
                    for post_id in ids:
                        self.add(inner, f"images/{post_id}.png", self.payloads[post_id])
                self.add(outer, f"danbooru-artists-512/shards/{number:05d}/images.tar", buffer.getvalue())
            self.add(outer, "danbooru-artists-512/progress.json", b'{"phase":"paused"}')
            self.add(outer, "danbooru-artists-512/.download/00002/original/data-0002.tar", b"scratch, not a tar")
            self.add(outer, "danbooru-artists-512/shards/.00103.partial/images.tar", b"unfinished, not a tar")
            if embedded:
                self.add(outer, "danbooru-artists-512/.download-index/manifest.json", json.dumps(manifest).encode())
                self.add(outer, "danbooru-artists-512/.download-index/artist-index.npz",
                         b"bad metadata" if corrupt_index else index.read_bytes())

    def test_hidden_full_index_reused_and_nested_images_paired_from_actual_inventory(self):
        self.pack()
        with mock.patch("tools.colab.prepare_artist_archive.fetch_missing_posts", side_effect=AssertionError("Fetched metadata")):
            manifest = prepare_archive(self.source, self.output, self.cache)
        self.assertEqual(manifest["image_count"], 7)
        self.assertEqual(manifest["artist_count"], 1)
        self.assertEqual(manifest["selection_summary"]["selected_unordered_pairs"], 21)
        _, rows, names = load_artist_index(self.output)
        self.assertEqual(rows["id"].tolist(), list(range(100, 107)))
        self.assertEqual(names.tolist(), ["a"])
        self.assertTrue(np.all(rows["width"] == 64))  # Actual resized dimensions, not original metadata.
        processor = SimpleNamespace(subsets=[SimpleNamespace(max_member_bytes=4096)],
                                    params=SimpleNamespace(world_size=1, repeat=False))
        dataset = MossArtistPairs(self.output, processor, cache_bytes=0)
        self.addCleanup(dataset.local_tar.close)
        for position, row in enumerate(rows):
            self.assertEqual(dataset.fetch(position), self.payloads[int(row["id"])])
            for partner in range(int(dataset.left[position]), int(dataset.right[position])):
                self.assertEqual(rows[position]["artist"], rows[partner]["artist"])
                self.assertLessEqual(abs(int(row["timestamp"]) - int(rows[partner]["timestamp"])), 365 * 86400)

    def test_missing_index_fetches_metadata_only_for_available_shards(self):
        self.pack(embedded=False)
        source = dict(repo_id="nyanko7/danbooru2023", revision=self.revision)
        with mock.patch("tools.colab.prepare_artist_archive.fetch_missing_posts", return_value=(self.records, source)) as fetch:
            manifest = prepare_archive(self.source, self.output, self.cache)
        self.assertEqual(fetch.call_args.args[0], set(self.ids) | {300, 1000})
        self.assertEqual(manifest["selection_summary"]["available_shards"], [0, 1, 102])
        self.assertEqual(manifest["image_count"], 7)

    def test_complete_shard_above_101_participates_in_qualification(self):
        self.pack(embedded=False)
        source = dict(repo_id="nyanko7/danbooru2023", revision=self.revision)
        records = dict(self.records)
        records[1000] = (1700000000 + 86400, "a")
        with mock.patch("tools.colab.prepare_artist_archive.fetch_missing_posts", return_value=(records, source)):
            manifest = prepare_archive(self.source, self.output, self.cache)
        _, rows, _ = load_artist_index(self.output)
        self.assertIn(1000, rows["id"])
        self.assertEqual(manifest["image_count"], 8)
        self.assertEqual(manifest["selection_summary"]["selected_unordered_pairs"], 28)

    def test_completed_stage_and_restage_keep_stable_index(self):
        self.pack()
        first = prepare_archive(self.source, self.output, self.cache)
        with mock.patch("tools.colab.prepare_artist_archive.inspect_folder_tar", side_effect=AssertionError("Scanned again")):
            self.assertEqual(prepare_archive(self.source, self.output, self.cache), first)
        second = prepare_archive(self.source, self.root / "new-runtime", self.cache)
        self.assertEqual(first["index_sha256"], second["index_sha256"])
        with self.assertRaisesRegex(ValueError, "different archive/settings"):
            prepare_archive(self.source, self.output, self.cache, min_pairs=21)

    def test_corrupt_embedded_index_never_publishes_ready_manifest(self):
        self.pack(corrupt_index=True)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prepare_archive(self.source, self.output, self.cache)
        self.assertFalse((self.output / "manifest.json").exists())

    def test_flat_numeric_images_work_without_repacking(self):
        with tarfile.open(self.source, "w") as outer:
            for post_id in range(100, 107):
                self.add(outer, f"whole-folder/images/{post_id}.png", self.payloads[post_id])
        source = dict(repo_id="nyanko7/danbooru2023", revision=self.revision)
        records = {p: self.records[p] for p in range(100, 107)}
        with mock.patch("tools.colab.prepare_artist_archive.fetch_missing_posts", return_value=(records, source)):
            result = prepare_archive(self.source, self.output, self.cache)
        self.assertEqual(result["image_count"], 7)

    def test_existing_local_image_hash_rejects_changed_payload(self):
        rows = np.zeros(7, dtype=IMAGE_DTYPE)
        rows["id"] = np.arange(100, 107)
        rows["timestamp"] = [self.records[p][0] for p in range(100, 107)]
        rows["width"], rows["height"], rows["offset"] = 64, 64, 512
        rows["size"] = [len(self.payloads[p]) for p in range(100, 107)]
        index = self.root / "local-index.npz"
        write_index_arrays(index, images=rows, artists=np.asarray(["a"]),
                           sha256=np.asarray([hashlib.sha256(self.payloads[p]).hexdigest().encode()
                                              for p in range(100, 107)], dtype="S64"))
        manifest = dict(version=1, complete=True, storage="local", repo_id="fixture", revision=self.revision,
                        index_file="artist-index.npz", index_sha256=file_sha256(index),
                        archives=[dict(size=10240)], pair_max_days=365, image_count=7, artist_count=1)
        with tarfile.open(self.source, "w") as outer:
            self.add(outer, "folder/manifest.json", json.dumps(manifest).encode())
            self.add(outer, "folder/artist-index.npz", index.read_bytes())
            for p in range(100, 107):
                self.add(outer, f"folder/images/{p}.png", self.payloads[101] if p == 100 else self.payloads[p])
        with self.assertRaisesRegex(ValueError, "checksum mismatch for post 100"):
            prepare_archive(self.source, self.output, self.cache)
        self.assertFalse((self.output / "manifest.json").exists())


class TestArchivePostMetadata(unittest.TestCase):
    def post(self, post_id, **overrides):
        return dict(id=post_id, tag_string_artist="artist_a", created_at="2023-01-01T00:00:00Z", **overrides)

    def test_single_artist_and_timezone_are_required(self):
        self.assertIsNotNone(eligible_post(self.post(1)))
        for field, value in (("tag_string_artist", "a b"), ("tag_string_artist", None),
                             ("created_at", None), ("created_at", "2023-01-01"),
                             ("is_banned", True), ("is_deleted", True)):
            post = self.post(1)
            post[field] = value
            self.assertIsNone(eligible_post(post))

    def test_local_metadata_parsing_resumes_at_checkpoint_and_reuses_pinned_complete_cache(self):
        payload = b"".join(json.dumps(self.post(i)).encode() + b"\n" for i in (1, 2, 3))
        source = dict(repo_id="fixture", revision="b" * 40, size=len(payload), url="no-network")
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "posts.json"
            raw.write_bytes(payload)
            with mock.patch("tools.colab.prepare_artist_archive.resolve_metadata_source", return_value=source), \
                    mock.patch("tools.colab.prepare_artist_archive.download_metadata_file", return_value=raw), \
                    mock.patch("tools.colab.prepare_artist_archive.eligible_post", side_effect=[eligible_post(self.post(1)), RuntimeError("interrupt")]):
                with self.assertRaisesRegex(RuntimeError, "interrupt"):
                    fetch_missing_posts({1, 2, 3}, temporary, "fixture", "main", checkpoint_records=1)
            with mock.patch("tools.colab.prepare_artist_archive.resolve_metadata_source", side_effect=AssertionError("Repinned main")), \
                    mock.patch("tools.colab.prepare_artist_archive.download_metadata_file", return_value=raw):
                records, pinned = fetch_missing_posts({1, 2, 3}, temporary, "fixture", "main", checkpoint_records=1)
            self.assertEqual(set(records), {1, 2, 3})
            self.assertEqual(pinned, source)
            with mock.patch("tools.colab.prepare_artist_archive.download_metadata_file", return_value=raw), \
                    mock.patch("tools.colab.prepare_artist_archive.eligible_post", side_effect=AssertionError("Reparsed completed metadata")):
                self.assertEqual(fetch_missing_posts({1, 2, 3}, temporary, "fixture", "main"), (records, source))

    def test_full_raw_download_is_retained_and_shared_across_selections(self):
        payload = json.dumps(self.post(1)).encode() + b"\n"
        source = dict(repo_id="fixture", revision="b" * 40, size=len(payload))

        def downloaded(**kwargs):
            target = Path(kwargs["local_dir"]) / kwargs["filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            return str(target)

        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch("huggingface_hub.hf_hub_download", side_effect=downloaded) as download:
                path = download_metadata_file(source, temporary)
                self.assertEqual(path.read_bytes(), payload)
                self.assertEqual(download_metadata_file(source, temporary), path)
                self.assertEqual(download.call_count, 1)
                self.assertEqual(download.call_args.kwargs["filename"], "metadata/posts.json")
                self.assertEqual(download.call_args.kwargs["revision"], source["revision"])
                self.assertFalse(download.call_args.kwargs["force_download"])
                path.write_bytes(b"bad")
                self.assertEqual(download_metadata_file(source, temporary).read_bytes(), payload)
                self.assertTrue(download.call_args.kwargs["force_download"])

    def test_replacing_bad_raw_file_invalidates_old_parse_results(self):
        payload = json.dumps(self.post(1)).encode() + b"\n"
        source = dict(repo_id="fixture", revision="b" * 40, size=len(payload))
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "posts.json"
            raw.write_bytes(payload)
            with mock.patch("tools.colab.prepare_artist_archive.resolve_metadata_source", return_value=source), \
                    mock.patch("tools.colab.prepare_artist_archive.download_metadata_file", return_value=raw):
                first, _ = fetch_missing_posts({1}, temporary, "fixture", "main")
                changed = self.post(1)
                changed["tag_string_artist"] = "artist_b"
                raw.write_bytes(json.dumps(changed).encode() + b"\n")
                # Force a distinct identity even on filesystems with coarse clocks.
                os.utime(raw, ns=(raw.stat().st_atime_ns, raw.stat().st_mtime_ns + 1000000000))
                second, _ = fetch_missing_posts({1}, temporary, "fixture", "main")
            self.assertEqual(first[1][1], "artist_a")
            self.assertEqual(second[1][1], "artist_b")

    def test_failed_download_preserves_sdk_partial_state_for_retry(self):
        payload = b"retained metadata fixture"
        source = dict(repo_id="fixture", revision="b" * 40, size=len(payload))
        partials = []

        def download(**kwargs):
            folder = Path(kwargs["local_dir"])
            partial = folder / ".cache" / "huggingface" / "posts.incomplete"
            partial.parent.mkdir(parents=True, exist_ok=True)
            if not partials:
                partial.write_bytes(payload[:5])
                partials.append(partial)
                raise OSError("interrupted download")
            self.assertEqual(partial.read_bytes(), payload[:5])
            target = folder / kwargs["filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            return str(target)

        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch("huggingface_hub.hf_hub_download", side_effect=download):
            with self.assertRaisesRegex(OSError, "interrupted download"):
                download_metadata_file(source, temporary)
            self.assertTrue(partials[0].is_file())
            self.assertEqual(download_metadata_file(source, temporary).read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
