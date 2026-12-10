"""Calibrate DRCT against CAMS in 2018 and evaluate the fixed correction in 2019."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
INPUT_COLUMNS = ("CAMS", "FY-4A", "FY-3C", "Bicubic", "DRCT")
METHODS = ("FY-4A", "Bicubic", "DRCT", "Bias-corrected DRCT")
TITLES = ("FY-4A: 4 km", "Bicubic: 4 km to 1 km", "DRCT: 4 km to 1 km",
          "Bias-corrected DRCT: 4 km to 1 km")
PAGE_WIDTH = 125 / 25.4 * 72
PANEL_SIDE = 136.0
TITLE_HEIGHT = 9.0
ROW_BOTTOMS = (186.0, 21.0)
PAGE_HEIGHT = 334.0
LEFTS = (32.4, 32.4 + PAGE_WIDTH / 2)
SIZE, SCRIPT_SIZE = 6, 4
DPI = 600
LIMITS, TICKS = (0, 1200), (0, 400, 800, 1200)
SEED, DRAW_N = 60, 120_000


def load_year(root, manifest, year):
    days_dir = root / "native_daily_pairs"
    if not days_dir.is_dir():
        days_dir = Path(manifest["paired_data_dir"])
    blocks = []
    starts, ends = [], []
    expected_total = 0
    for day, expected in sorted(manifest["paired_days"].items()):
        if not day.startswith(f"{year}-"):
            continue
        expected_total += expected
        with np.load(days_dir / f"{day}.npz", allow_pickle=False) as block:
            rows = block["values"]
            times = block["window_end_unix_s"].astype("datetime64[s]")
            if (tuple(block["columns"]) != INPUT_COLUMNS or rows.shape != (expected, 5)
                    or len(times) != expected or not np.isfinite(rows).all()
                    or not np.all(times.astype("datetime64[Y]") == np.datetime64(str(year), "Y"))):
                raise ValueError(f"Invalid date, count, or data in {day}")
            if expected:
                blocks.append(rows)
                starts.append(times.min())
                ends.append(times.max())
    data = np.concatenate(blocks)
    if len(data) != expected_total:
        raise ValueError(f"Incorrect recovered count for {year}")
    return data, {"n": len(data), "first_cam_end_utc": str(min(starts)) + "Z",
                  "last_cam_end_utc": str(max(ends)) + "Z"}


def fit_affine(drct, cams):
    """The centered least-squares slope and intercept, in float64."""
    x = drct - drct.mean()
    y = cams - cams.mean()
    denominator = np.dot(x, x)
    if denominator <= 0:
        raise ValueError("The calibration DRCT data have zero variance")
    a = float(np.dot(x, y) / denominator)
    b = float(cams.mean() - a * drct.mean())
    return a, b


def score(reference, estimate):
    residual = estimate - reference
    sst = np.sum((reference - reference.mean()) ** 2, dtype=np.float64)
    mse = np.mean(residual ** 2, dtype=np.float64)
    return {"n": len(reference), "r2": 1.0 - mse * len(reference) / max(sst, 1e-12),
            "rmse": float(np.sqrt(mse)), "mae": float(np.abs(residual).mean()),
            "mbe": float(residual.mean())}


def verify_original_2019(results, manifest, input_directory, archive):
    stored_archive = input_directory / "provenance" / "formal_cams_checks"
    archive = archive or (stored_archive if stored_archive.is_dir() else Path(manifest["original_archive"]))
    root = archive / "checkpoints" / manifest["original_run_id"][:16]
    total = np.zeros((4, 6), dtype=np.float64)
    for day in manifest["paired_days"]:
        if day.startswith("2019-"):
            with np.load(root / f"{day}.npz", allow_pickle=False) as old:
                total += old["sums"][1]
    for name, index in (("FY-4A", 0), ("Bicubic", 2), ("DRCT", 3)):
        n, sum_ref, sum_ref_sq, sse, abs_err, err = total[index]
        expected = [n, 1 - sse / (sum_ref_sq - sum_ref**2 / n), np.sqrt(sse / n),
                    abs_err / n, err / n]
        actual = [results[name][field] for field in ("n", "r2", "rmse", "mae", "mbe")]
        if actual[0] != n or not np.allclose(actual[1:], expected[1:], rtol=0, atol=1e-8):
            raise ValueError(f"Uncorrected 2019 statistics disagree for {name}")


def bandwidth(values, n):
    q1, q3 = np.quantile(values, [0.25, 0.75])
    result = 1.06 * min(values.std(ddof=1), (q3 - q1) / 1.34) * n ** (-0.2)
    if not np.isfinite(result) or result <= 0:
        raise ValueError("Invalid KDE bandwidth")
    return result


def gaussian_grid(x, y, gx, gy, hx, hy):
    """Original Figure 3 product-normal KDE, evaluated on a fixed shared grid."""
    grid = np.zeros((len(gx), len(gy)), dtype=np.float64)
    normalizer = np.sqrt(2 * np.pi)
    for start in range(0, len(x), 4096):
        sl = slice(start, start + 4096)
        dx = (gx[:, None] - x[None, sl]) / hx
        dy = (gy[:, None] - y[None, sl]) / hy
        kx = np.exp(-0.5 * dx * dx) / normalizer
        ky = np.exp(-0.5 * dy * dy) / normalizer
        grid += kx @ ky.T
    grid /= len(x) * hx * hy
    ix = np.searchsorted(gx, x, side="right") - 1
    iy = np.searchsorted(gy, y, side="right") - 1
    return grid[ix, iy]


def common_density(x, ys):
    pool = ys.ravel()
    gx = np.linspace(x.min(), x.max(), 200)
    gy = np.linspace(pool.min(), pool.max(), 200)
    hx, hy = bandwidth(x, len(x)), bandwidth(pool, len(x))
    density = np.concatenate([gaussian_grid(x, y, gx, gy, hx, hy) for y in ys.T])
    if not (np.isfinite(density) & (density > 0)).all():
        raise ValueError("Nonpositive or nonfinite point density")
    _, inverse, counts = np.unique(density, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - counts)[inverse] / (len(density) - 1)
    return np.split(ranks, ys.shape[1]), [float(hx), float(hy)]


def unit_label(fig, renderer, prefix, center, base, font, vertical=False):
    parts = [(prefix + " [W/m", SIZE, 0), ("2", SCRIPT_SIZE, 2.15), ("]", SIZE, 0)]
    widths = []
    props = font.copy()
    for text, size, _ in parts:
        props.set_size(size)
        width, _, _ = renderer.get_text_width_height_descent(text, props, False)
        widths.append(width * 72 / fig.dpi)
    start = center - sum(widths) / 2
    drawn = []
    for (text, size, rise), extent in zip(parts, widths, strict=True):
        x, y = (base - rise, start) if vertical else (start, base + rise)
        drawn.append(fig.text(x / PAGE_WIDTH, y / PAGE_HEIGHT, text, fontproperties=font,
                               fontsize=size, rotation=90 if vertical else 0,
                               rotation_mode="anchor", va="baseline", ha="left"))
        start += extent
    return drawn


def draw(x, ys, ranks, font_path, out):
    font_manager.fontManager.addfont(str(font_path))
    fp = font_manager.FontProperties(fname=font_path)
    if fp.get_name() != "Times New Roman":
        raise ValueError(f"Expected Times New Roman, using {fp.get_name()}")
    plt.rcParams.update({"font.family": fp.get_name(), "font.size": SIZE,
                         "pdf.fonttype": 42, "pdf.compression": 9,
                         "axes.unicode_minus": False, "savefig.bbox": None})
    fig = plt.figure(figsize=(PAGE_WIDTH / 72, PAGE_HEIGHT / 72), dpi=144, facecolor="white")
    renderer = fig.canvas.get_renderer()
    norm = Normalize(0, 1)
    texts, axes = [], []
    for i, (method, title, y, rank) in enumerate(zip(METHODS, TITLES, ys.T, ranks, strict=True)):
        left, bottom = LEFTS[i % 2], ROW_BOTTOMS[i // 2]
        ax = fig.add_axes([left / PAGE_WIDTH, bottom / PAGE_HEIGHT,
                           PANEL_SIDE / PAGE_WIDTH, PANEL_SIDE / PAGE_HEIGHT])
        axes.append(ax)
        ax.set(xlim=LIMITS, ylim=LIMITS, xticks=TICKS, yticks=TICKS, aspect="equal")
        ax.set_axisbelow(True)
        ax.grid(True, color="#9E9E9E", alpha=0.75, linewidth=0.45)
        ax.scatter(x, y, c=rank, norm=norm, cmap="viridis", edgecolors="none",
                   s=0.22, alpha=0.075, rasterized=True, zorder=2.5)
        ax.plot(LIMITS, LIMITS, color="black", linestyle=(0, (6, 5)), linewidth=0.8, zorder=3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
        ax.tick_params(labelsize=SIZE, width=0.6, length=2.0, pad=1.75)
        ax.get_xticklabels()[-1].set_horizontalalignment("right")
        for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
            label.set_fontproperties(fp)
            label.set_fontsize(SIZE)
            texts.append(label)
        ax.add_patch(Rectangle((0, 1), 1, TITLE_HEIGHT / PANEL_SIDE, transform=ax.transAxes,
                               clip_on=False, facecolor="black", edgecolor="none", zorder=4))
        center_x = left + PANEL_SIDE / 2
        bar_y = bottom + PANEL_SIDE + TITLE_HEIGHT / 2
        texts.extend([
            fig.text(center_x / PAGE_WIDTH, bar_y / PAGE_HEIGHT, title, color="white",
                     fontsize=SIZE, fontproperties=fp, ha="center", va="center"),
            fig.text((left - 8) / PAGE_WIDTH, (bar_y + 0.8) / PAGE_HEIGHT, f"({chr(97+i)})",
                     fontsize=SIZE, fontproperties=fp, ha="center", va="center"),
        ])
        texts.extend(unit_label(fig, renderer, "CAMS GHI", center_x, bottom - 16, fp))
        texts.extend(unit_label(fig, renderer, f"{method} Result", bottom + PANEL_SIDE / 2,
                               left - 20, fp, vertical=True))
    fig.canvas.draw()
    for text in texts:
        box = text.get_window_extent(renderer)
        if not (0 <= box.x0 < box.x1 <= fig.bbox.width
                and 0 <= box.y0 < box.y1 <= fig.bbox.height):
            raise ValueError(f"Text outside page: {text.get_text()}")
    if any(not np.allclose([ax.bbox.width, ax.bbox.height], PANEL_SIDE * fig.dpi / 72)
           for ax in axes):
        raise ValueError("The four axes are not equal squares")
    fig.savefig(out / "figure3.pdf", dpi=DPI, facecolor="white",
                metadata={"Title": "2019 GHI against CAMS with a 2018 DRCT calibration"})
    fig.savefig(out / "figure3_preview.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def outside(reference, estimates):
    bad_ref = (reference < LIMITS[0]) | (reference > LIMITS[1])
    return {name: int((bad_ref | (y < LIMITS[0]) | (y > LIMITS[1])).sum())
            for name, y in zip(METHODS, estimates.T, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--correction", choices=("affine", "additive"), default="affine",
        help="Use additive to reproduce the manuscript's correction and metrics (default: affine).",
    )
    parser.add_argument("--font", type=Path)
    parser.add_argument("--original-archive", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output_names = ("figure3.pdf", "figure3_preview.png", "metrics_2019.csv",
                    "bias_experiment.json", "figure3_2019_pairs.npz")
    if any((args.out / name).exists() for name in output_names):
        raise FileExistsError("Select a new --out directory to reproduce the outputs")
    manifest = json.loads((args.input / "recovery_manifest.json").read_text(encoding="utf-8"))
    if sum(manifest["paired_days"].values()) != manifest["native_pairs"]:
        raise ValueError("Recovery manifest counts are inconsistent")

    # Freeze the calibration using only the 2018 pairs.
    cal, cal_info = load_year(args.input, manifest, 2018)
    if args.correction == "additive":
        a, b = 1.0, float(np.mean(cal[:, 0] - cal[:, 4], dtype=np.float64))
    else:
        a, b = fit_affine(cal[:, 4], cal[:, 0])
    del cal
    ev, ev_info = load_year(args.input, manifest, 2019)
    ref, drct = ev[:, 0], ev[:, 4]
    estimates = np.column_stack((ev[:, 1], ev[:, 3], drct, a * drct + b))
    results = {method: score(ref, values)
               for method, values in zip(METHODS, estimates.T, strict=True)}
    verify_original_2019(results, manifest, args.input, args.original_archive)
    before, after = (results[name] for name in METHODS[2:])
    improvement = {"r2_delta": after["r2"] - before["r2"],
                   "rmse_reduction": before["rmse"] - after["rmse"],
                   "mae_reduction": before["mae"] - after["mae"],
                   "mbe_change": after["mbe"] - before["mbe"],
                   "absolute_mbe_reduction": abs(before["mbe"]) - abs(after["mbe"])}
    for field in ("rmse", "mae"):
        improvement[field + "_reduction_pct"] = 100 * improvement[field + "_reduction"] / before[field]
    improvement["absolute_mbe_reduction_pct"] = (
        100 * improvement["absolute_mbe_reduction"] / abs(before["mbe"]) if before["mbe"] else None)
    selection = np.sort(np.random.default_rng(SEED).choice(
        len(ref), min(DRAW_N, len(ref)), replace=False))
    x, ys = ref[selection], estimates[selection]
    ranks, bandwidths = common_density(x, ys)
    font_path = args.font or Path(font_manager.findfont("Times New Roman", fallback_to_default=False))
    draw(x, ys, ranks, font_path, args.out)
    sample_path = args.out / "figure3_2019_pairs.npz"
    np.savez_compressed(sample_path, indices=selection, cams=x, predictions=ys,
                        columns=np.asarray(METHODS), seed=SEED)
    with (args.out / "metrics_2019.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "n", "r2", "rmse", "mae", "mbe"])
        writer.writeheader()
        writer.writerows({"method": method, **scores} for method, scores in results.items())
    report = {"original_run_id": manifest["original_run_id"],
              "calibration": {**cal_info, "year": 2018, "correction": args.correction,
                              "slope": a, "intercept_w_m2": b},
              "evaluation": {**ev_info, "year": 2019, "units": "W m^-2",
                             "results": results, "drct_improvement": improvement,
                             "out_of_axis_range": outside(ref, estimates)},
              "figure": {"plot_sample_n": len(selection), "seed": SEED,
                         "kde_shared_bandwidths": bandwidths, "density_grid": [200, 200],
                         "density_normalization": "pooled rank with minimum ties on [0,1]",
                         "out_of_axis_range": outside(x, ys),
                         "page_mm": [125, PAGE_HEIGHT / 72 * 25.4],
                         "sample_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
                         "preview_dpi": DPI, "font": "Times New Roman",
                         "normal_pt": SIZE, "superscript_pt": SCRIPT_SIZE}}
    (args.out / "bias_experiment.json").write_text(json.dumps(report, indent=2) + "\n",
                                                   encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
