"""Archive missing raw CAMS blocks for days whose verified pairs already exist."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import pandas as pd
import requests
from aiohttp import ClientError

from recover_native_pairs import (DEFAULT_REPO, load_helpers, open_public_month,
                                  cache_reference)


def month_blocks(task):
    month, days, repo, out = task
    formal, *_ = load_helpers(repo)
    for attempt in range(5):
        try:
            missing = [(day, frame) for day, frame in days if not (out / f"{day}.npz").exists()]
            if not missing:
                return
            with open_public_month(formal, month) as lookup:
                for start in range(0, len(missing), 8):
                    group = missing[start:start + 8]
                    lookup.prefetch(pd.concat([frame for _, frame in group]))
                    for day, frame in group:
                        cache_reference(formal, out / f"{day}.npz", lookup, frame)
                    print(f"Archived raw {month}: {group[0][0]} to {group[-1][0]}", flush=True)
            return
        except (ClientError, requests.RequestException, OSError, TimeoutError) as error:
            if attempt == 4:
                raise
            print(f"{month}: retrying raw CAMS archive ({attempt + 1}/4): "
                  f"{type(error).__name__}", flush=True)
            time.sleep(3 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--repo", default=DEFAULT_REPO, type=Path)
    parser.add_argument("--workers", default=6, type=int)
    args = parser.parse_args()
    formal, *_ = load_helpers(args.repo)
    root = args.data_root.resolve()
    chunk = root / "cams_native_chunks"
    chunk.mkdir(parents=True, exist_ok=True)
    pending = {p.stem for p in (root / "native_daily_pairs").glob("*.npz")
               if not (chunk / p.name).is_file()}
    if not pending:
        print("Already archived raw blocks for all available daily pairs")
        return
    print(f"{len(pending)} verified dates still need raw CAMS archives", flush=True)
    idx = pd.read_csv(args.index, usecols=formal.INDEX_COLUMNS)
    selected = idx[idx[formal.START].str[:10].isin(pending)]
    jobs = [(month, list(days.groupby(days[formal.START].str[:10])), args.repo, chunk)
            for month, days in selected.groupby(selected[formal.START].str[:7])]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        for future in as_completed([pool.submit(month_blocks, task) for task in jobs]):
            future.result()
    if any(not (chunk / f"{day}.npz").is_file() for day in pending):
        raise ValueError("A requested raw CAMS archive is missing")
    print(f"All {len(pending)} missing raw CAMS archives saved", flush=True)


if __name__ == "__main__":
    main()
