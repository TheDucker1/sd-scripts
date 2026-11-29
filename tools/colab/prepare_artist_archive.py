"""Prepare artist/date pairs from a manually packed resized-image folder.

Copy the outer uncompressed tar once. Read flat images or nested shard tars by
absolute byte offset, reusing embedded metadata before downloading and retaining
Hugging Face post metadata. Images are never extracted, resized or re-encoded.
"""

import argparse
from datetime import datetime
import hashlib
import io
import json
import logging
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import time

import numpy as np
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from library.danbooru_index import (
    IMAGE_DTYPE, POST_DTYPE, file_sha256, index_path,
    load_artist_index, write_index_arrays, write_index_json,
)
from tools.colab.stage_artist_dataset import copy_archive, safe_name
from tools.select_artist_dataset import select_rows


logger = logging.getLogger(__name__)
FORMAT = "artist-folder-tar/2"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_JSON = 16 * 1024**2
MAX_IMAGE = 128 * 1024**2


def shard_number(name):
    path = PurePosixPath(name)
    if path.stem.isdecimal():
        return int(path.stem)
    match = re.fullmatch(r"(?:data|shard)[-_](\d+)", path.stem)
    if match:
        return int(match[1])
    for part in reversed(path.parts[:-1]):
        if part.isdecimal():
            return int(part)
    return None


def image_member(member):
    path = PurePosixPath(safe_name(member.name))
    return (member.isfile() and not member.issparse() and path.stem.isdecimal()
            and path.suffix.lower() in EXTENSIONS and 0 < member.size <= MAX_IMAGE)


def inspect_folder_tar(path):
    """Inventory only headers; nested offsets refer to the single outer tar."""
    images, metadata, manifests, plans = [], {}, [], []
    names, ids = set(), set()
    outer_size = Path(path).stat().st_size

    def add_image(member, base, archive_id, name):
        post_id = int(PurePosixPath(member.name).stem)
        if post_id in ids:
            raise ValueError(f"Duplicate image post ID {post_id}; archive contains competing copies")
        ids.add(post_id)
        images.append((post_id, archive_id, base + member.offset_data, member.size, name))

    with tarfile.open(path, "r:") as outer:
        for member in tqdm(outer, desc="Detect folder/shard layout", unit="member"):
            name = safe_name(member.name)
            parts = PurePosixPath(name).parts
            # A manual folder tar can include unfinished originals and Hub scratch.
            if any(p in {".download", ".cache", ".hf-xet"}
                   or p.endswith((".part", ".partial", ".incomplete", ".tmp")) for p in parts):
                outer.members.clear()
                continue
            if member.isfile():
                if not 0 <= member.offset_data <= outer_size or not 0 <= member.size <= outer_size - member.offset_data:
                    raise ValueError(f"Tar member exceeds the outer archive: {name}")
                if name in names:
                    raise ValueError(f"Duplicate regular tar member: {name}")
                names.add(name)
            suffix = PurePosixPath(name).suffix.lower()
            if member.isfile() and not member.issparse() and suffix == ".tar":
                number = shard_number(name)
                with outer.extractfile(member) as stream, tarfile.open(fileobj=stream, mode="r:") as inner:
                    for item in inner:
                        safe_name(item.name)
                        if not 0 <= item.offset_data <= member.size or not 0 <= item.size <= member.size - item.offset_data:
                            raise ValueError(f"Nested tar member exceeds its shard: {name}!/{item.name}")
                        if image_member(item):
                            add_image(item, member.offset_data, number, name + "!/" + item.name)
                        inner.members.clear()
            elif image_member(member):
                # Flat portable packs have no shard directory; use their actual inventory.
                number = shard_number(str(PurePosixPath(name).parent / "images.tar"))
                add_image(member, 0, number, name)
            elif member.isfile() and not member.issparse() and suffix in {".json", ".npz"}:
                metadata[name] = (member.offset_data, member.size)
                if PurePosixPath(name).name in {"manifest.json", "resize-plan.json"}:
                    if member.size > MAX_JSON:
                        raise ValueError(f"Oversized dataset metadata: {name}")
                    value = json.loads(outer.extractfile(member).read())
                    if PurePosixPath(name).name == "resize-plan.json":
                        plans.append(value)
                    elif value.get("version") == 1 and value.get("complete") and value.get("index_file"):
                        manifests.append((name, value))
            outer.members.clear()
    if not images:
        raise ValueError("No numeric-post-ID images found in the complete local shards/folders")
    logger.info("Detected %d available images; %d completed embedded indexes", len(images), len(manifests))
    return images, metadata, manifests, plans


def embedded_posts(path, output, ids, metadata, manifests, plans):
    """Reuse checksum-verified index records, including hidden download indexes."""
    plan = next((p for p in plans if p.get("format") == "artist-resized-shards/1"), {})
    source_hash = plan.get("source_index_sha256")
    manifests = sorted(manifests, key=lambda item: (
        item[1].get("index_sha256") != source_hash,
        item[1].get("storage") in {"local", "local_tar", "local_shards"}, item[0]))
    records, checksums, source = {}, {}, dict(repo_id=plan.get("repo_id"), revision=plan.get("revision"))
    authoritative = False
    with Path(path).open("rb") as incoming:
        for name, manifest in manifests:
            if source.get("revision") and manifest.get("revision") != source["revision"]:
                continue
            relative = safe_name(manifest["index_file"])
            index_name = safe_name(str(PurePosixPath(name).parent / relative))
            if index_name not in metadata:
                continue
            digest = manifest.get("index_sha256", "")
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Invalid embedded index checksum: {name}")
            offset, size = metadata[index_name]
            if not 0 < size <= 1024**3:
                raise ValueError("Embedded final index exceeds the 1 GiB metadata limit")
            folder = Path(output) / ".metadata" / digest
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / "artist-index.npz"
            if not target.is_file() or file_sha256(target) != digest:
                temporary = target.with_suffix(".npz.part")
                incoming.seek(offset)
                remaining = size
                with temporary.open("wb") as outgoing:
                    while remaining:
                        chunk = incoming.read(min(1024**2, remaining))
                        if not chunk:
                            raise OSError("Truncated embedded metadata index")
                        outgoing.write(chunk)
                        remaining -= len(chunk)
                if file_sha256(temporary) != digest:
                    raise ValueError(f"Embedded artist index checksum mismatch: {name}")
                temporary.replace(target)
            write_index_json(folder / "manifest.json", dict(manifest, index_file=target.name))
            _, rows, artists = load_artist_index(folder)
            with np.load(target, allow_pickle=False) as arrays:
                hashes = arrays["sha256"] if "sha256" in arrays else None
            if hashes is not None and (hashes.shape != (len(rows),) or hashes.dtype != np.dtype("S64")):
                raise ValueError("Invalid embedded image checksum table")
            for index, row in enumerate(rows):
                post_id = int(row["id"])
                if post_id not in ids:
                    continue
                value = (int(row["timestamp"]), str(artists[int(row["artist"])]))
                if post_id in records and records[post_id] != value:
                    raise ValueError(f"Conflicting embedded artist/date records for post {post_id}")
                if value[1] in {"unknown_artist", "anonymous_artist", "artist_request"}:
                    continue
                records[post_id] = value
                if hashes is not None and manifest.get("storage") in {"local", "local_tar", "local_shards"}:
                    checksums[post_id] = bytes(hashes[index]).decode("ascii")
            source = dict(repo_id=manifest.get("repo_id") or source.get("repo_id"), revision=manifest["revision"])
            logger.info("Reused %s: %d local post records", name, len(records))
            # The original full source index already encodes single-artist eligibility.
            if manifest.get("storage") not in {"local", "local_tar", "local_shards"}:
                authoritative = True
                break
    return records, checksums, source, authoritative


def eligible_post(post):
    artist_text, created_at = post.get("tag_string_artist"), post.get("created_at")
    if not isinstance(artist_text, str) or not isinstance(created_at, str):
        return None
    artists = artist_text.split()
    if (len(artists) != 1 or artists[0] in {"unknown_artist", "anonymous_artist", "artist_request"}
            or post.get("is_banned", False) or post.get("is_deleted", False)):
        return None
    try:
        date = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if date.tzinfo is not None:
            return int(date.timestamp()), artists[0]
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


def resolve_metadata_source(repo_id, revision):
    from huggingface_hub import HfApi, hf_hub_url

    api = HfApi()
    info = api.dataset_info(repo_id, revision=revision)
    files = api.list_repo_tree(repo_id, repo_type="dataset", revision=info.sha, path_in_repo="metadata")
    item = next(file for file in files if file.path == "metadata/posts.json")
    if not getattr(item, "size", None):
        raise ValueError("Hugging Face post metadata size is unavailable")
    return dict(repo_id=repo_id, revision=info.sha, size=item.size,
                url=hf_hub_url(repo_id, item.path, repo_type="dataset", revision=info.sha))


def download_metadata_file(source, cache):
    """Keep one full posts.json per pinned revision, shared by all selections.

    The Hub SDK retains its partial-download state in local_dir. A completed
    file remains available for inspection and reparsing after an interruption.
    """
    from huggingface_hub import hf_hub_download

    if not re.fullmatch(r"[0-9a-f]{40}", source["revision"]):
        raise ValueError("Metadata download must pin an immutable HF revision")
    repo_key = hashlib.sha256(source["repo_id"].encode()).hexdigest()[:16]
    folder = Path(cache).resolve() / "raw" / repo_key / source["revision"]
    target = folder / "metadata" / "posts.json"
    if target.is_symlink():
        raise ValueError("Retained post metadata must be an owned regular file")
    if target.is_file() and target.stat().st_size == source["size"]:
        logger.info("Reusing retained post metadata: %s", target)
        return target
    folder.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading/resuming %.2f GB of post metadata to %s; keeping the full file for retries.",
                source["size"] / 1e9, target)
    path = Path(hf_hub_download(repo_id=source["repo_id"], filename="metadata/posts.json",
        repo_type="dataset", revision=source["revision"], local_dir=folder,
        force_download=target.exists()))
    if path.is_symlink() or path.resolve() != target.resolve() or not path.is_file():
        raise ValueError("Metadata SDK download did not produce the owned local posts.json")
    if path.stat().st_size != source["size"]:
        raise ValueError("Downloaded post metadata has the wrong size; file retained for inspection/retry")
    return path


def fetch_missing_posts(ids, cache, repo_id, revision, checkpoint_records=50000):
    """Download metadata once, then parse local records with resumable checkpoints."""
    fingerprint = hashlib.sha256(np.asarray(sorted(ids), dtype="<i8").tobytes()).hexdigest()
    identity = dict(repo_id=repo_id, requested_revision=revision, ids_sha256=fingerprint, format=FORMAT)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    folder = Path(cache) / key
    folder.mkdir(parents=True, exist_ok=True)
    source_path = folder / "source.json"
    if source_path.is_file():
        saved = json.loads(source_path.read_text())
        if saved["identity"] != identity:
            raise ValueError("Metadata cache belongs to different local post IDs/settings")
        source = saved["source"]
    else:
        source = resolve_metadata_source(repo_id, revision)
        write_index_json(source_path, dict(identity=identity, source=source))
    raw = download_metadata_file(source, cache)
    stat = raw.stat()
    raw_identity = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    state_path = folder / "state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    if state.get("raw_identity") != raw_identity:
        # Replacing/repairing a raw file invalidates its old parser offsets/results.
        state = dict(offset=0, lines=0, segments=[], complete=False, raw_identity=raw_identity)
        write_index_json(state_path, state)
    records, seen = {}, set()
    for segment in state["segments"]:
        path = index_path(folder, segment["file"])
        if file_sha256(path) != segment["sha256"]:
            raise ValueError("Corrupt cached post metadata segment")
        with np.load(path, allow_pickle=False) as data:
            rows, artists, observed = data["posts"], data["artists"], data["seen"]
        if rows.dtype != POST_DTYPE or artists.dtype.kind != "U" or any(int(i) not in ids for i in observed):
            raise ValueError("Invalid cached post metadata records")
        if seen.intersection(map(int, observed)):
            raise ValueError("Duplicate post IDs in cached metadata")
        seen.update(map(int, observed))
        records.update((int(row["id"]), (int(row["timestamp"]), str(artists[int(row["artist"])]))) for row in rows)
    if state["complete"]:
        logger.info("Reusing completed HF metadata cache: %d eligible local IDs", len(records))
        return records, source
    logger.info("Parsing retained metadata %s for %d missing local IDs. No image downloads.", raw, len(ids))
    rows, names, artist_ids, observed = [], [], {}, []
    lines, last_save = 0, time.monotonic()

    def checkpoint(offset, complete=False):
        nonlocal rows, names, artist_ids, observed, lines, last_save
        current = raw.stat()
        if dict(size=current.st_size, mtime_ns=current.st_mtime_ns) != raw_identity:
            raise ValueError("Retained post metadata changed during parsing; rerun to rebuild its parse checkpoints")
        filename = f"part-{len(state['segments']):06d}.npz"
        path = folder / filename
        write_index_arrays(path, posts=np.asarray(rows, dtype=POST_DTYPE), artists=np.asarray(names, dtype=str),
                           seen=np.asarray(observed, dtype="<i8"))
        state["segments"].append(dict(file=filename, sha256=file_sha256(path)))
        state.update(offset=offset, lines=state["lines"] + lines, complete=complete)
        write_index_json(state_path, state)
        logger.info("Post metadata %.2f/%.2f GB; scanned=%d local IDs=%d eligible=%d%s", offset / 1e9,
                    source["size"] / 1e9, state["lines"], len(seen), len(records), " complete" if complete else "")
        rows, names, artist_ids, observed, lines = [], [], {}, [], 0
        last_save = time.monotonic()

    with raw.open("rb", buffering=1024**2) as stream:
        stream.seek(state["offset"])
        while line := stream.readline(8 * 1024**2):
            if len(line) == 8 * 1024**2 and not line.endswith(b"\n"):
                raise ValueError("Post metadata line exceeds 8 MiB")
            post = json.loads(line)
            lines += 1
            post_id = int(post["id"])
            if post_id in ids:
                if post_id in seen:
                    raise ValueError(f"Duplicate HF metadata post ID: {post_id}")
                seen.add(post_id)
                observed.append(post_id)
                value = eligible_post(post)
                if value is not None:
                    timestamp, artist = value
                    if artist not in artist_ids:
                        artist_ids[artist] = len(names)
                        names.append(artist)
                    rows.append((post_id, timestamp, artist_ids[artist], 0, 0, b""))
                    records[post_id] = value
            if len(seen) == len(ids):
                checkpoint(stream.tell(), complete=True)
                return records, source
            if lines >= checkpoint_records or time.monotonic() - last_save >= 60:
                checkpoint(stream.tell())
        checkpoint(stream.tell(), complete=True)
    return records, source


def prepare_archive(source, output, metadata_cache, storage="local", reserve_ram_bytes=12 * 1024**3,
                    min_pairs=20, pair_max_days=365,
                    metadata_repo="nyanko7/danbooru2023", metadata_revision="main"):
    if min_pairs < 1 or pair_max_days < 1:
        raise ValueError("Invalid minimum pair count or date window")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive, identity = copy_archive(source, output, storage, reserve_ram_bytes)
    settings = dict(format=FORMAT, min_pairs=min_pairs, pair_max_days=pair_max_days,
                    metadata_repo=metadata_repo, metadata_revision=metadata_revision)
    ready = output / "manifest.json"
    if ready.is_file():
        existing = json.loads(ready.read_text())
        if existing.get("staged_source") != identity or existing.get("preparation") != settings:
            raise ValueError("Prepared dataset belongs to different archive/settings; choose a new output directory")
        load_artist_index(output)
        logger.info("Reusing completed artist/date selection")
        return existing
    images, metadata, manifests, plans = inspect_folder_tar(archive)
    ids = {image[0] for image in images}
    records, expected_hashes, provenance, authoritative = embedded_posts(
        archive, output, ids, metadata, manifests, plans)
    missing = ids - records.keys()
    if missing and not authoritative:
        remote, resolved = fetch_missing_posts(missing, metadata_cache,
            provenance.get("repo_id") or metadata_repo, provenance.get("revision") or metadata_revision)
        records.update(remote)
        provenance = dict(repo_id=resolved["repo_id"], revision=resolved["revision"])
    if not records or not re.fullmatch(r"[0-9a-f]{40}", provenance.get("revision") or ""):
        raise ValueError("No usable artist/date metadata with a pinned HF revision")
    names = sorted({artist for _, artist in records.values()})
    artist_ids = {name: i for i, name in enumerate(names)}
    rows, hashes, files, offsets, digests = [], [], [], [], set()
    rejected, duplicates = 0, 0
    with archive.open("rb") as incoming:
        for post_id, number, offset, size, name in tqdm(sorted(images, key=lambda item: item[2]),
                                                      desc="Verify stored images", unit="image"):
            if post_id not in records:
                continue
            incoming.seek(offset)
            payload = incoming.read(size)
            if len(payload) != size:
                raise OSError(f"Truncated stored image: {name}")
            digest = hashlib.sha256(payload).hexdigest()
            if post_id in expected_hashes and digest != expected_hashes[post_id]:
                raise ValueError(f"Stored image checksum mismatch for post {post_id}")
            if digest in digests:
                duplicates += 1
                continue
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    width, height = image.size
                    if image.format not in {"JPEG", "PNG", "WEBP", "BMP"} or getattr(image, "is_animated", False):
                        rejected += 1
                        continue
                    image.verify()
            except (OSError, ValueError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError):
                rejected += 1
                continue
            digests.add(digest)
            timestamp, artist = records[post_id]
            rows.append((post_id, timestamp, artist_ids[artist], width, height,
                         hashlib.md5(payload, usedforsecurity=False).hexdigest().encode(),
                         number if number is not None else 0, offset, size))
            hashes.append(digest.encode())
            files.append(f"images/{post_id}{PurePosixPath(name).suffix.lower()}")
            offsets.append(offset)
    rows = np.asarray(rows, dtype=IMAGE_DTYPE)
    if len(rows) < 2:
        raise ValueError("Fewer than two available images have valid artist/date metadata")
    order = np.lexsort((rows["id"], rows["timestamp"], rows["artist"]))
    rows = rows[order]
    selected, report = select_rows(rows, np.asarray(names), pair_max_days, min_pairs, 0, int(rows["archive"].max()))
    positions = order[selected]
    rows = rows[selected].copy()
    artist_numbers = np.unique(rows["artist"])
    rows["artist"] = np.searchsorted(artist_numbers, rows["artist"])
    rows["archive"] = 0
    write_index_arrays(output / "artist-index.npz", images=rows, artists=np.asarray(names)[artist_numbers],
                       files=np.asarray(files)[positions], sha256=np.asarray(hashes, dtype="S64")[positions],
                       tar_offsets=np.asarray(offsets, dtype="<i8")[positions])
    summary = dict(available_images=len(images), metadata_images=len(records),
                   available_shards=sorted({number for _, number, *_ in images if number is not None}),
                   images_without_shard_label=sum(number is None for _, number, *_ in images),
                   missing_or_ineligible_metadata=len(ids - records.keys()), rejected_images=rejected,
                   exact_duplicates=duplicates, selected_images=len(rows), selected_artists=len(artist_numbers),
                   selected_unordered_pairs=sum(item["pairs"] for item in report if item["selected"]))
    write_index_json(output / "selection-summary.json", dict(settings=settings, summary=summary, artists=report))
    manifest = dict(version=1, complete=True, storage="local_tar", **provenance,
        pair_max_days=pair_max_days, image_count=len(rows), artist_count=len(artist_numbers),
        index_file="artist-index.npz", index_sha256=file_sha256(output / "artist-index.npz"),
        archives=[dict(size=identity["size"], path="dataset.tar", url="")],
        local_tar=dict(file="dataset.tar", size=identity["size"]), staged_source=identity,
        images_verified=True, preparation=settings, selection_summary=summary)
    write_index_json(ready, manifest)
    logger.info("Ready: %s", json.dumps(summary))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-cache", type=Path, required=True, help="Retained full posts.json and parse checkpoints; may be on Drive")
    parser.add_argument("--metadata-repo", default="nyanko7/danbooru2023")
    parser.add_argument("--metadata-revision", default="main")
    parser.add_argument("--storage", choices=("local", "ram"), default="local")
    parser.add_argument("--reserve-ram-gib", type=float, default=12)
    parser.add_argument("--min-pairs", type=int, default=20)
    parser.add_argument("--pair-max-days", type=int, default=365)
    args = parser.parse_args()
    if not np.isfinite(args.reserve_ram_gib) or args.reserve_ram_gib < 0:
        parser.error("reserve-ram-gib must be finite and nonnegative")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare_archive(args.archive, args.output, args.metadata_cache, args.storage,
                    int(args.reserve_ram_gib * 1024**3), args.min_pairs, args.pair_max_days,
                    args.metadata_repo, args.metadata_revision)


if __name__ == "__main__":
    main()
