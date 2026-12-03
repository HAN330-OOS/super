"""Attach exact native coordinates to the existing paired archives without network reads."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd

from recover_native_pairs import (COLS, DEFAULT_REPO,
                                  load_helpers, saved_reference)


WORKER = {}


def init_worker(repo, inputs):
    formal, reader, ignore, capture = load_helpers(repo)
    accumulator, file_reader, *arrays = formal.source_arrays(inputs)
    WORKER.update(formal=formal, ignore=ignore, capture=capture,
                  source=(accumulator, reader(file_reader), *arrays))


def unique_subsequence(candidates, selected):
    """Match exact satellite tuples in the original row-major output order."""
    candidates = list(map(tuple, candidates))
    selected = list(map(tuple, selected))

    def leftmost(full, part):
        positions = []
        cursor = 0
        for item in part:
            while cursor < len(full) and full[cursor] != item:
                cursor += 1
            if cursor == len(full):
                raise ValueError("A saved satellite tuple has no exact ordered match")
            positions.append(cursor)
            cursor += 1
        return np.asarray(positions, dtype=np.int64)

    earliest = leftmost(candidates, selected)
    latest = len(candidates) - 1 - leftmost(candidates[::-1], selected[::-1])[::-1]
    if not np.array_equal(earliest, latest):
        raise ValueError(f"{int((earliest != latest).sum())} coordinate matches are ambiguous")
    return earliest


def recover_day(day, records, data_root):
    formal = WORKER["formal"]
    paths = {name: data_root / name / f"{day}.npz"
             for name in ("native_daily_pairs", "cams_native_chunks", "native_daily_geometry")}
    pair_path = paths["native_daily_pairs"]
    with np.load(pair_path, allow_pickle=False) as data:
        if tuple(data["columns"]) != COLS:
            raise ValueError(f"Unexpected columns for {day}")
        paired, times = data["values"], data["window_end_unix_s"]
    cached = (saved_reference(formal, paths["cams_native_chunks"])
              if paths["cams_native_chunks"].is_file() else None)

    def encoded_cell_id(tile, rows, cols):
        # This field only transports integer grid addresses through the original
        # complete-cell mask. CAMS irradiance is read solely from the saved pairs.
        ids = rows[:, None] * 3600 + cols[None, :]
        return ids if cached is None else np.where(np.isfinite(cached(tile, rows, cols)), ids, np.nan)

    output = []
    observed_times = []
    ignored = dict.fromkeys(formal.METHODS, WORKER["ignore"]())
    for _, window in records.groupby(formal.START, sort=True):
        end = int(pd.Timestamp(window[formal.END].iloc[0]).timestamp())
        old = paired[times == end, 1:]
        if not len(old):
            continue
        native = {method: WORKER["capture"]() for method in formal.METHODS}
        formal.evaluate_window(window, encoded_cell_id, WORKER["source"], (ignored, native),
                               np.empty(0, dtype=np.int64), [], [])
        ids = native["DRCT"].observation
        if not np.array_equal(ids, ids.astype(np.int64)):
            raise ValueError(f"Fractional native grid ID on {day}")
        current = np.column_stack([native[method].prediction for method in formal.METHODS])
        if cached is not None:
            if not np.array_equal(old, current):
                raise ValueError(f"Raw CAMS mask and saved native pairs disagree on {day}")
        else:
            ids = ids[unique_subsequence(current, old)]
        if (not np.all(np.diff(ids) > 0)) or len(ids) != len(old):
            raise ValueError(f"Duplicate or unordered CAMS cells on {day}")
        observed_times.append(np.full(len(ids), end, dtype=np.int64))
        output.append(ids.astype(np.int64))
    keys = np.concatenate(output) if output else np.empty(0, dtype=np.int64)
    aligned = np.concatenate(observed_times) if observed_times else np.empty(0, dtype=np.int64)
    if len(keys) != len(paired) or not np.array_equal(aligned, times):
        raise ValueError(f"Coordinates do not align with the paired UTC indices on {day}")
    row, col = np.divmod(keys, 3600)
    if ((row < 0) | (row >= 1800) | (col < 0) | (col >= 3600)).any():
        raise ValueError(f"Coordinates outside the CAMS domain on {day}")
    digest = hashlib.sha256(pair_path.read_bytes()).hexdigest()
    formal.save_npz(paths["native_daily_geometry"],
                    latitude_cdeg=(8995 - 10 * row).astype(np.int16),
                    longitude_cdeg=(-17995 + 10 * col).astype(np.int16),
                    pairs_sha256=digest,
                    method="CAMS raw support" if cached is not None else "unique exact satellite tuples")
    return day, len(keys)


def read_pairs(data_root, day):
    """A simple Python loader. Pass a YYYY-MM-DD date and the E-drive cache directory."""
    data_root = Path(data_root)
    pair_path = data_root / "native_daily_pairs" / f"{day}.npz"
    geometry = data_root / "native_daily_geometry" / f"{day}.npz"
    with np.load(pair_path, allow_pickle=False) as pair, np.load(geometry, allow_pickle=False) as geo:
        if hashlib.sha256(pair_path.read_bytes()).hexdigest() != geo["pairs_sha256"].item():
            raise ValueError(f"Coordinate linkage checksum mismatch on {day}")
        frame = pd.DataFrame(pair["values"], columns=pair["columns"])
        frame["latitude"] = geo["latitude_cdeg"] / 100.0
        frame["longitude"] = geo["longitude_cdeg"] / 100.0
        frame["window_end_utc"] = pd.to_datetime(pair["window_end_unix_s"], unit="s", utc=True)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    root = args.data_root.resolve()
    (root / "native_daily_geometry").mkdir(parents=True, exist_ok=True)
    formal, *_ = load_helpers(args.repo)
    index = pd.read_csv(args.index, usecols=formal.INDEX_COLUMNS)
    parts = dict(tuple(index.groupby(index[formal.START].str[:10], sort=True)))
    drct = Path(index.prediction_file.iloc[0])
    inputs = (drct, drct.parent / "bicubic_prediction_csi.npy", Path(index.clear_ghi_file.iloc[0]))
    failed = {}
    finished = {p.stem for p in (root / "native_daily_geometry").glob("*.npz")}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.repo, inputs)) as pool:
        while True:
            available = {p.stem for p in (root / "native_daily_pairs").glob("*.npz")}
            pending = sorted((available & parts.keys()) - finished - failed.keys())
            futures = {pool.submit(recover_day, day, parts[day], root): day for day in pending}
            for future in as_completed(futures):
                day = futures[future]
                try:
                    _, n = future.result()
                    finished.add(day)
                    if len(finished) % 20 == 0:
                        print(f"Geometry {len(finished)}/{len(parts)} days, latest {day} ({n:,} cells)",
                              flush=True)
                except ValueError as error:
                    failed[day] = str(error)
                    print(f"Geometry audit {day}: {error}", flush=True)
            if not args.follow or parts.keys() <= finished | failed.keys():
                break
            time.sleep(20)
    if failed:
        raise ValueError(f"Could not verify exact coordinates for {failed}")
    print(f"Geometry complete for {len(finished)}/{len(parts)} days", flush=True)


if __name__ == "__main__":
    main()
