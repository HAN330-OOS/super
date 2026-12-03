"""Check the E-drive CAMS archive, its coordinates, raw blocks and annual split."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_cached_ghi(path, times, rows, cols, ghi):
    with np.load(path, allow_pickle=False) as chunk:
        index = dict(zip(chunk["times_unix_s"], chunk["time_indices"], strict=True))
        blocks = dict(zip(map(tuple, chunk["keys"]), chunk["chunks"], strict=True))
        low, high = chunk["valid_range"]
        scale, offset = chunk["scale"].item(), chunk["offset"].item()
        for end in np.unique(times):
            chosen = times == end
            t = int(index[end])
            r, c = rows[chosen], cols[chosen]
            packed = np.fromiter((blocks[(t // 96 * 96, int(y) // 4 * 4, int(x) // 4 * 4, 0)]
                                  [t % 96, y % 4, x % 4] for y, x in zip(r, c, strict=True)),
                                 dtype=np.uint8, count=len(r))
            recovered = (packed.astype(np.float64) * scale + offset) * 4
            if (not ((packed >= low) & (packed <= high)).all()
                    or not np.allclose(recovered, ghi[chosen], rtol=0, atol=1e-9)):
                raise ValueError(f"{path.name} raw and paired CAMS values disagree at {end}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--experiment", type=Path)
    args = parser.parse_args()
    root = args.data_root
    summary = json.loads((args.manifest or root / "recovery_manifest.json").read_text(encoding="utf-8"))
    results = json.loads((args.experiment or root / "experiment/bias_experiment.json").read_text(
        encoding="utf-8"))
    paired_dir = root / "native_daily_pairs"
    geometry_dir = root / "native_daily_geometry"
    chunk_dir = root / "cams_native_chunks"
    days = summary["paired_days"]
    assert set(days) == {path.stem for path in paired_dir.glob("*.npz")}
    assert set(days) == {path.stem for path in geometry_dir.glob("*.npz")}
    assert {path.stem for path in chunk_dir.glob("*.npz")} <= set(days)
    splits = {"2018": "calibration", "2019": "evaluation"}
    csv_rows, files = [], {}
    raw_days = 0
    raw_pairs = 0
    total = dict.fromkeys(splits, 0)
    for day, n in sorted(days.items()):
        pair = paired_dir / f"{day}.npz"
        coords = geometry_dir / f"{day}.npz"
        chunks = chunk_dir / f"{day}.npz"
        pair_digest = sha256(pair)
        with np.load(pair, allow_pickle=False) as vals, np.load(coords, allow_pickle=False) as geo:
            if geo["pairs_sha256"].item() != pair_digest:
                raise ValueError(f"{day}: coordinates belong to another copy of the pairs")
            y, x, times = geo["latitude_cdeg"], geo["longitude_cdeg"], vals["window_end_unix_s"]
            assert vals["values"].shape == (n, 5) and np.isfinite(vals["values"]).all()
            assert tuple(vals["columns"]) == ("CAMS", "FY-4A", "FY-3C", "Bicubic", "DRCT")
            assert len(y) == len(x) == len(times) == n
            assert ((8995-y) % 10 == 0).all() and ((17995+x) % 10 == 0).all()
            rows = (8995-y.astype(np.int64)) // 10
            cols = (17995+x.astype(np.int64)) // 10
            assert ((rows >= 0) & (rows < 1800) & (cols >= 0) & (cols < 3600)).all()
            assert (times.astype("datetime64[s]").astype("datetime64[D]") == np.datetime64(day)).all()
            assert (times % 900 == 0).all()
            ids = (times//900 * 1800 + rows) * 3600 + cols
            if not (np.diff(ids) > 0).all():
                raise ValueError(f"{day}: repeated or unordered native grid and UTC key")
            raw_exists = chunks.is_file()
            if raw_exists:
                verify_cached_ghi(chunks, times, rows, cols, vals["values"][:, 0])
                raw_days += 1
                raw_pairs += n
            files[str(pair.relative_to(root))] = pair_digest
            files[str(coords.relative_to(root))] = sha256(coords)
            if raw_exists:
                files[str(chunks.relative_to(root))] = sha256(chunks)
        year = day[:4]
        total[year] += n
        csv_rows.append((day, splits[year], n, raw_exists))
    assert total == {"2018": results["calibration"]["n"], "2019": results["evaluation"]["n"]}
    assert sum(total.values()) == summary["native_pairs"]
    with (root / "annual_split.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date_utc", "role", "common_native_pairs", "original_cams_chunks_cached"])
        writer.writerows(csv_rows)
    for path in sorted(root.glob("*.json")) + sorted(root.glob("*.csv")):
        if path.name != "archive_integrity.json":
            files[str(path.relative_to(root))] = sha256(path)
    for folder in ("code", "provenance", "experiment"):
        for path in (root / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files[str(path.relative_to(root))] = sha256(path)
    sizes = {}
    for name in files:
        category = Path(name).parts[0]
        sizes[category] = sizes.get(category, 0) + (root / name).stat().st_size
    integrity = {"checked_date_count": len(days), "verified_common_pairs": total,
                 "verified_coordinate_rows": sum(total.values()),
                 "raw_cams_days": raw_days, "pairs_verified_against_raw_chunks": raw_pairs,
                 "paired_days_with_decoded_cams_only": len(days) - raw_days,
                 "sha256_files": len(files), "bytes_by_category": sizes,
                 "total_bytes_excluding_check_manifests": sum(sizes.values())}
    (root / "archive_integrity.json").write_text(json.dumps(integrity, indent=2) + "\n",
                                                 encoding="utf-8")
    (root / "SHA256SUMS.txt").write_text("".join(f"{digest}  {name}\n"
                                                  for name, digest in sorted(files.items())),
                                         encoding="utf-8")
    print(json.dumps(integrity, indent=2), flush=True)


if __name__ == "__main__":
    main()
