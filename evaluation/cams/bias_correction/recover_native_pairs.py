"""Recover exact CAMS native-grid pairs and verify against the original run.

Use the original test index and existing predictions. Only needed ranges of
the public CAMS monthly files are read unless --cams-dir is supplied.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from threading import local
import time
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
import requests
from aiohttp import ClientError


HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parents[2]
COLS = ("CAMS", "FY-4A", "FY-3C", "Bicubic", "DRCT")


class IgnoreFineScores:
    def update(self, observation, prediction):
        pass


class KeepNativePairs:
    def update(self, observation, prediction):
        self.observation = observation
        self.prediction = prediction


class GhiPatchReader:
    """Use the original memory-map method for just the two GHI arrays."""

    def __init__(self, original):
        self.original = original
        self.arrays = lru_cache(maxsize=24)(self._arrays)

    def _arrays(self, path):
        arrays = {}
        with ZipFile(path) as archive:
            for name in ("fy3", "fy4"):
                member = archive.getinfo(f"{name}.npy")
                if member.compress_type == ZIP_STORED:
                    arrays[name] = self.original.stored_array(path, member)
                else:
                    with archive.open(member) as stream:
                        arrays[name] = np.load(stream, allow_pickle=False)
        return arrays

    def close(self):
        self.arrays.cache_clear()

def load_helpers(repo):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo.resolve() / "evaluation/cams"))
    import evaluate as formal
    return formal, GhiPatchReader, IgnoreFineScores, KeepNativePairs


def collect_day(formal, capture, ignore, source, lookup, records, prior):
    rows = []
    times = []
    fine_counts = []
    accumulators = {method: source[0]() for method in formal.METHODS}
    ignored = dict.fromkeys(formal.METHODS, ignore())
    for _, window in records.groupby(formal.START, sort=True):
        native = {method: capture() for method in formal.METHODS}
        formal.evaluate_window(window, lookup, source, (ignored, native),
                               np.empty(0, dtype=np.int64), fine_counts, [])
        cam = native["DRCT"].observation
        if any(not np.array_equal(part.observation, cam) for part in native.values()):
            raise ValueError("The native methods do not share reference values")
        rows.append(np.column_stack([cam, *(native[m].prediction for m in formal.METHODS)]))
        times.append(np.full(len(cam), pd.Timestamp(window[formal.END].iloc[0]).value // 10**9))
        for method, accumulator in accumulators.items():
            accumulator.update(cam, native[method].prediction)
    observed = np.array([[getattr(accumulators[method], field) for field in formal.FIELDS]
                         for method in formal.METHODS])
    with np.load(prior, allow_pickle=False) as previous:
        if not np.array_equal(np.asarray(fine_counts), previous["counts"]):
            raise ValueError(f"Fine-mask coverage disagrees with the original run for {prior.stem}")
        expected = previous["sums"][1]
        if (not np.array_equal(observed[:, 0], expected[:, 0])
                or not np.allclose(observed, expected, rtol=1e-11, atol=1e-7)):
            raise ValueError(f"Native statistics disagree with the original run for {prior.stem}")
    return np.concatenate(rows), np.concatenate(times)


def cache_reference(formal, destination, lookup, records):
    ends = np.unique([int(pd.Timestamp(value).timestamp()) for value in records[formal.END]])
    indices = np.array([lookup.times[int(end)] for end in ends])
    day_indices = set(indices // 96 * 96)
    keys = sorted(key for key in lookup.chunks if key[0] in day_indices)
    chunks = (np.stack([lookup.chunks[key] for key in keys]) if keys
              else np.empty((0, 96, 4, 4), dtype=np.uint8))
    formal.save_npz(destination, times_unix_s=ends, time_indices=indices,
                    keys=np.asarray(keys, dtype=np.int64).reshape(-1, 4), chunks=chunks,
                    fill=lookup.remote.fill, valid_range=(lookup.low, lookup.high),
                    scale=lookup.scale, offset=lookup.offset, source=lookup.remote.reader.url)


def saved_reference(formal, path):
    with np.load(path, allow_pickle=False) as file:
        times = dict(zip(file["times_unix_s"], file["time_indices"], strict=True))
        chunks = dict(zip(map(tuple, file["keys"]), file["chunks"], strict=True))
        fill = file["fill"].item()
        low, high = file["valid_range"]
        scale, offset = file["scale"].item(), file["offset"].item()

    def load(tile, rows, cols):
        y, x = np.unique(rows), np.unique(cols)
        raw = formal.read_box(chunks, times[int(pd.Timestamp(tile.fy4_window_end_utc).timestamp())],
                              y, x, fill)
        raw = raw[np.ix_(rows - y.min(), cols - x.min())]
        return np.where((raw >= low) & (raw <= high),
                        (raw.astype(float) * scale + offset) * 4, np.nan)

    return load


@contextmanager
def open_public_month(formal, month):
    """Reuse the formal HDF5 reader with fewer, larger range requests."""
    class CoalescedReader(formal.RangeReader):
        def __init__(self, url):
            super().__init__(url)
            self.prefix = super().get_batch([(0, 131072)])[0, 131072]
            self.workers = ThreadPoolExecutor(max_workers=2)
            self.thread_state = local()
            self.connections = []

        def cached_spans(self, spans, reader):
            cached = {(a, b): self.prefix[a:b] for a, b in spans if b <= len(self.prefix)}
            missing = [span for span in spans if span not in cached]
            if missing:
                cached.update(reader(missing))
            return cached

        def get_batch(self, spans):
            return self.cached_spans(spans, super().get_batch)

        def fetch_group(self, group):
            if not hasattr(self.thread_state, "reader"):
                reader = formal.RangeReader(self.url)
                reader.file_size, reader.etag = self.file_size, self.etag
                self.thread_state.reader = reader
                self.connections.append(reader)
            return self.cached_spans([(a, b) for a, b, _ in group],
                                     self.thread_state.reader.get_batch)

        def close(self):
            self.workers.shutdown()
            for reader in self.connections:
                reader.close()
            super().close()

        def read(self, spans):
            groups = []
            for start, end in sorted(set(spans)):
                if groups and start - groups[-1][1] <= 6144 and end - groups[-1][0] <= 524288:
                    groups[-1][1] = max(groups[-1][1], end)
                    groups[-1][2].append((start, end))
                else:
                    groups.append([start, end, [(start, end)]])
            batches, batch, size = [], [], 0
            for group in groups:
                weight = group[1] - group[0]
                if batch and (len(batch) >= 80 or size + weight > 1_572_864):
                    batches.append(batch)
                    batch, size = [], 0
                batch.append(group)
                size += weight
            if batch:
                batches.append(batch)
            result = {}
            for batch, blocks in zip(batches, self.workers.map(self.fetch_group, batches), strict=True):
                for a, b, originals in batch:
                    for start, end in originals:
                        result[start, end] = blocks[a, b][start - a:end - a]
            return result

    name = f'{formal.MIRROR}/v4.6_ghi_{month.replace("-", "_")}.nc'
    reader = CoalescedReader(name)
    try:
        with formal.MetadataFile(reader) as stream, formal.h5py.File(stream, "r") as nc:
            lookup = formal.BatchedLookup(nc, name, reader)
            # collect_day checks every result against the original mask and statistics.
            lookup.verified = True
            yield lookup
    finally:
        reader.close()


def process_month(task):
    month, tiles, inputs, args, original_daily, pair_dir, cache_dir = task
    formal, reader, ignore, capture = load_helpers(args.repo)
    accumulator, file_reader, *arrays = formal.source_arrays(inputs)
    source = (accumulator, reader(file_reader), *arrays)

    def save_day(day, records, lookup):
        values, times = collect_day(formal, capture, ignore, source, lookup,
                                    records, original_daily / f"{day}.npz")
        formal.save_npz(pair_dir / f"{day}.npz", values=values, window_end_unix_s=times,
                        columns=np.asarray(COLS))
        print(f"{day}: {len(values):,} original native pairs verified", flush=True)

    def recover(lookup=None):
        pending = []
        for day, records in tiles.groupby(tiles[formal.START].str[:10]):
            if (pair_dir / f"{day}.npz").exists():
                continue
            cached = cache_dir / f"{day}.npz"
            if cached.exists():
                save_day(day, records, saved_reference(formal, cached))
            else:
                pending.append((day, records))
        if not pending:
            return
        if lookup is not None:
            for day, records in pending:
                save_day(day, records, lookup)
            return
        with open_public_month(formal, month) as remote:
            fetch_days(remote, pending)

    def fetch_days(lookup, pending):
        for start in range(0, len(pending), 8):
            group = pending[start:start + 8]
            lookup.prefetch(pd.concat([records for _, records in group]))
            for day, records in group:
                cache_reference(formal, cache_dir / f"{day}.npz", lookup, records)
            for day, records in group:
                save_day(day, records, lookup)

    try:
        for attempt in range(5):
            try:
                if args.cams_dir is not None:
                    with formal.month_dataset(month, args.cams_dir) as (nc, name):
                        recover(formal.month_lookup(nc, name))
                else:
                    recover()
                break
            except (ClientError, requests.RequestException, OSError, TimeoutError) as error:
                if attempt == 4 or args.cams_dir is not None:
                    raise
                print(f"{month}: retrying public CAMS read ({attempt + 1}/4): "
                      f"{type(error).__name__}", flush=True)
                time.sleep(3 * (attempt + 1))
    finally:
        source[1].close()
    return month


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path,
                        help="Directory for persistent CAMS chunks and verified native pairs")
    parser.add_argument("--cams-dir", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    formal, *_ = load_helpers(args.repo)
    index = pd.read_csv(args.index, usecols=formal.INDEX_COLUMNS)
    positions = np.arange(formal.TEST_SAMPLES)
    if not all(np.array_equal(index[k], positions)
               for k in ("test_index", "prediction_index", "clear_ghi_index")):
        raise ValueError("The test index is misaligned")
    keys = ["sample_id", formal.START, formal.END, "global_row0", "global_col0",
            "npz_path", "array_index"]
    run_id = hashlib.sha256(index[keys].to_csv(index=False).encode()).hexdigest()
    summary = json.loads((args.archive / "summary.json").read_text(encoding="utf-8"))
    if run_id != summary["run_id"]:
        raise ValueError("The source test index differs from the formal CAMS run")
    drct = Path(index.prediction_file.iloc[0])
    clear = Path(index.clear_ghi_file.iloc[0])
    if index.prediction_file.nunique() != 1 or index.clear_ghi_file.nunique() != 1:
        raise ValueError("Expected the original aligned formal arrays")
    inputs = (drct, drct.parent / "bicubic_prediction_csi.npy", clear)
    original_daily = args.archive / "checkpoints" / run_id[:16]
    args.out.mkdir(parents=True, exist_ok=True)
    data_root = (args.data_root or args.out).resolve()
    pair_dir = data_root / "native_daily_pairs"
    cache_dir = data_root / "cams_native_chunks"
    pair_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    months = [(month, tiles) for month, tiles in index.groupby(index[formal.START].str[:7])
              if any(not (pair_dir / f"{day}.npz").is_file()
                     for day in tiles[formal.START].str[:10].unique())]
    print(f"{len(months)} pending months, {len(index):,} archived test tiles", flush=True)
    if months:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(months))) as pool:
            futures = [pool.submit(process_month, (m, frame, inputs, args, original_daily,
                                                   pair_dir, cache_dir))
                       for m, frame in months]
            for future in as_completed(futures):
                print(f"{future.result()} complete", flush=True)
    days = sorted(index[formal.START].str[:10].unique())
    counts = {}
    for day in days:
        with np.load(pair_dir / f"{day}.npz", allow_pickle=False) as data:
            counts[day] = len(data["values"])
    if sum(counts.values()) != summary["full_native_cells"]:
        raise ValueError("The recovered total differs from the published original count")
    metadata = {"original_run_id": run_id, "paired_days": counts,
                "native_pairs": sum(counts.values()),
                "test_index": str(args.index.resolve()), "original_archive": str(args.archive.resolve()),
                "source": str(args.cams_dir.resolve()) if args.cams_dir else formal.MIRROR,
                "paired_data_dir": str(pair_dir), "native_cams_chunks_dir": str(cache_dir),
                "original_arrays": [str(path) for path in inputs]}
    (args.out / "recovery_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                    encoding="utf-8")


if __name__ == "__main__":
    main()
