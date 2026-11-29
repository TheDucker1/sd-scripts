"""Pack only the final offline artist index and its selected images for Colab."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from library.danbooru_index import LocalShardReaders, file_sha256, index_path, load_artist_index
from tools.download_artist_dataset import OutputLock


def pack_dataset(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Archive already exists: {output}; choose a new output filename")
    if output.suffix != ".tar":
        raise ValueError("Use an uncompressed .tar output for RAM staging")
    with OutputLock(source):
        manifest, rows, _ = load_artist_index(source)
        if manifest.get("storage") not in ("local", "local_shards"):
            raise ValueError("Packing requires a completed local or local_shards image dataset")
        index = index_path(source, manifest["index_file"])
        with np.load(index, allow_pickle=False) as data:
            files, hashes = data["files"], data["sha256"]
        if len(files) != len(rows) or len(hashes) != len(rows) or len(set(files)) != len(files):
            raise ValueError("Local index must contain one unique file and hash per image")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tar.part")
        readers = LocalShardReaders(source, manifest["archives"]) if manifest["storage"] == "local_shards" else None
        try:
            with tarfile.open(temporary, "w", dereference=True) as archive:
                # Both sources become ordinary image members in one portable tar.
                # Keep the index bytes, row order, image bytes and hashes unchanged
                # so the completed portable caption cache remains valid.
                payload = json.dumps(dict(manifest, storage="local"), indent=2).encode("utf-8")
                member = tarfile.TarInfo("manifest.json")
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
                archive.add(index, arcname=index.relative_to(source).as_posix(), recursive=False)
                order = np.lexsort((rows["offset"], rows["archive"])) if readers is not None else range(len(rows))
                for position in tqdm(order, total=len(rows), desc="Pack selected images", unit="image"):
                    row, relative, expected = rows[position], files[position], hashes[position]
                    path = index_path(source, str(relative))
                    if readers is not None:
                        payload = readers.fetch(int(row["archive"]), int(row["offset"]), int(row["size"]))
                        if hashlib.sha256(payload).hexdigest().encode("ascii") != expected:
                            raise ValueError(f"Corrupt selected shard image: {relative}; rerun the downloader")
                        member = tarfile.TarInfo(path.relative_to(source).as_posix())
                        member.size = len(payload)
                        archive.addfile(member, io.BytesIO(payload))
                    else:
                        if (not path.is_file() or path.stat().st_size != int(row["size"])
                                or file_sha256(path).encode("ascii") != expected):
                            raise ValueError(f"Missing/corrupt selected image: {relative}; rerun the downloader")
                        archive.add(path, arcname=path.relative_to(source).as_posix(), recursive=False)
        finally:
            if readers is not None:
                readers.close()
        temporary.replace(output)
    print(f"Packed {len(rows):,} selected images: {output} ({output.stat().st_size / 1024**3:.2f} GiB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pack_dataset(args.dataset, args.output)


if __name__ == "__main__":
    main()
