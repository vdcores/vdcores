"""Census exact BF16 repair costs on real 16x16 tiles and their eight-word MMA lanes."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def check_sparse_roundtrip(words, base):
    # Each tile keeps ordinary low bytes, three one-bit planes, a 32-bit
    # pointer, and zero or more 16-bit (scalar position, true high byte) pairs.
    words = words.reshape(-1, 256)
    hi = (words >> 8).astype(np.uint8)
    low = words.astype(np.uint8)
    mag = hi & 127
    code = ((mag - base) & 3) | ((hi >> 7) << 2)
    packed = np.packbits(np.stack([(code >> i) & 1 for i in range(3)], axis=1), axis=-1)
    bad = (mag < base) | (mag > base + 3)
    address = np.flatnonzero(bad.ravel())
    pairs = ((address % 256).astype(np.uint16) << 8) | hi.ravel()[address]
    offsets = np.concatenate(([0], bad.sum(axis=1).cumsum())).astype(np.uint32)
    planes = np.unpackbits(packed, axis=-1)
    codes = planes[:, 0] | (planes[:, 1] << 1) | (planes[:, 2] << 2)
    restored = ((codes & 3) + base) | ((codes & 4) << 5)
    tileids = np.repeat(np.arange(len(words)), np.diff(offsets).astype(np.int64))
    restored[tileids, pairs >> 8] = pairs.astype(np.uint8)
    decoded = (restored.astype(np.uint16) << 8) | low
    if not np.array_equal(decoded, words):
        raise AssertionError("Lossless sparse 11-bit round trip failed")
    return words.size


def inspect(task):
    name, path, offset, shape = task
    words = np.memmap(path, mode="r", offset=offset, dtype="<u2", shape=shape)
    rows, cols = shape
    hist = np.zeros(128, np.int64)
    # Each chunk holds an integer number of 16-row tiles.
    size = 32
    for r in range(0, rows, size):
        mag = (words[r : r + size] >> 8) & 127
        hist += np.bincount(mag.ravel(), minlength=128)
    base = int(np.convolve(hist, np.ones(4, np.int64), "valid").argmax())
    lane_counts = np.zeros(9, np.int64)
    tile_counts = np.zeros(257, np.int64)
    adaptive_exceptions = 0
    old_bad_tiles = old_tag_collisions = 0
    bad_rank = np.zeros(32, np.int64)
    for r in range(0, rows, size):
        chunk = words[r : r + size]
        logical = chunk.reshape(-1, 2, 8, cols // 16, 2, 4, 2)
        lane = logical.transpose(0, 3, 2, 5, 4, 1, 6).reshape(-1, 32, 8)
        hi = lane >> 8
        mag = hi & 127
        outlier = (mag < base) | (mag > base + 3)
        per_lane = outlier.sum(-1, dtype=np.uint8)
        per_tile = per_lane.sum(-1, dtype=np.int32)
        lane_counts += np.bincount(per_lane.ravel(), minlength=9)
        tile_counts += np.bincount(per_tile, minlength=257)
        # Permit three adjacent base choices per tile and retain the fewest
        # repairs before charging for that choice.
        neighboring = []
        for b in (base - 1, base + 1):
            neighboring.append(((mag < b) | (mag > b + 3)).sum((1, 2), dtype=np.int32))
        adaptive_exceptions += int(np.minimum.reduce([per_tile, *neighboring]).sum())
        # The existing 12-bit sentinel collides if all eight codes are 0xF.
        # The combined condition below counts both true outliers and collisions.
        collision = np.all(hi == 0xBD, axis=-1)
        old_bad = ((mag < 54) | (mag > 61)).any(axis=-1) | collision
        bad_rank += old_bad.sum(0, dtype=np.int64)
        old_bad_tiles += int(old_bad.any(-1).sum())
        old_tag_collisions += int(collision.sum())
    unique = sorted(range(128), key=lambda i: int(hist[i]), reverse=True)[:4]
    return {
        "name": name,
        "sparse_roundtrip_words": check_sparse_roundtrip(words[:32], base),
        "shape": list(shape),
        "words": int(words.size),
        "best_base": base,
        "best_four_distinct": unique,
        "distinct_exceptions": int(words.size - hist[unique].sum()),
        "histogram": {str(i): int(c) for i, c in enumerate(hist) if c},
        "eleven": {
            "exceptions_by_lane": lane_counts.tolist(),
            "exceptions_by_tile": {
                str(i): int(c) for i, c in enumerate(tile_counts) if c
            },
            "adaptive_tile_exceptions": adaptive_exceptions,
        },
        "twelve": {
            "bad_lanes": int(bad_rank.sum()),
            "allocated_lane_slots": int(32 * bad_rank.max()),
            "bad_tiles": old_bad_tiles,
            "tag_collisions": old_tag_collisions,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    indexpath = args.checkpoint / "model.safetensors.index.json"
    index = json.loads(indexpath.read_text())["weight_map"]
    tasks = []
    for filename in sorted(set(index.values())):
        path = args.checkpoint / filename
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
        for name, metadata in header.items():
            if (
                name not in index
                or name == "model.embed_tokens.weight"
                or len(metadata["shape"]) != 2
            ):
                continue
            if metadata["dtype"] != "BF16":
                raise ValueError(f"Expected BF16 weight {name}")
            tasks.append(
                (
                    name,
                    path,
                    8 + size + metadata["data_offsets"][0],
                    tuple(metadata["shape"]),
                )
            )
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(inspect, tasks))
    result = {
        "revision": args.checkpoint.name,
        "exhaustive_sparse_roundtrip_words": check_sparse_roundtrip(
            np.arange(65536, dtype=np.uint16), 57
        ),
        "index_sha256": hashlib.sha256(indexpath.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "records": records,
    }
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
