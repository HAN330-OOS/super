"""Evaluate CAMS on all formal FY-3C pixels and on complete native CAMS cells."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import date
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from aiohttp import ClientError
import h5py
import numpy as np
import pandas as pd
import requests

from cams_io import END, MIRROR, START, open_cams_month, read_cams_grid
from cams_multirange import MetadataFile, RangeReader, RemoteChunks, UnsupportedLayout, chunk_keys, read_box
from satellite_inputs import PatchReader, load_config, signature


REPO = Path(__file__).resolve().parents[2]
OUTPUT = REPO / 'outputs' / 'cams'
METHODS = ('FY-4A', 'FY-3C', 'Bicubic', 'DRCT')
FIELDS = ('n', 'sum_observation', 'sum_observation_sq', 'sum_error_sq', 'sum_abs_error', 'sum_error')
PROTOCOLS = ('fy3_grid_all_valid', 'cams_grid_full_cells')
TEST_SAMPLES = 35476
PIXELS = 128 * 128
AREA = [54.1, 74.2, 18.0, 134.6]
INDEX_COLUMNS = ('sample_id', 'test_index', 'prediction_index', 'clear_ghi_index',
                 'global_row0', 'global_col0', 'grid_step_degrees', 'hr_rows', 'hr_cols',
                 'lr_anchor_hr_offset', 'lr_stride', 'npz_path', 'array_index',
                 'prediction_file', 'clear_ghi_file', START, END)


def save_npz(path, **values):
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem + '-', suffix='.tmp', delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.savez_compressed(stream, **values)
            stream.close()
            pending.replace(path)
        finally:
            stream.close()
            pending.unlink(missing_ok=True)


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_arrays(inputs):
    run = inputs[0].parent
    contract = json.loads((run / 'run_config.json').read_text(encoding='utf-8-sig'))
    helper = load_module('formal_accumulator', REPO / 'evaluation/compute_swinir_ghi.py')
    acc = helper.load_original_accumulator(REPO / 'DRCT/utils/training.py',
                                           contract['code_sha256']['utils/training.py'])
    drct, bicubic, clear = (np.load(path, mmap_mode='r', allow_pickle=False) for path in inputs)
    if any(array.shape != (TEST_SAMPLES, 128, 128) or array.dtype != np.float32
           for array in (drct, bicubic, clear)):
        raise ValueError('Formal alignment changed')
    return acc, PatchReader(capacity=6), drct, bicubic, clear


def cams_indices(tile):
    # Integer hundredths of a degree identify the cell containing each FY-3C pixel centre.
    lat = 5400 - (tile.global_row0 + np.arange(tile.hr_rows))
    lon = 7300 + tile.global_col0 + np.arange(tile.hr_cols)
    return 1799 - (lat + 9000) // 10, (lon + 18000) // 10


def local_month_path(month, directory):
    candidates = [directory / f'{month}.nc', directory / f'v4.6_ghi_{month.replace("-", "_")}.nc']
    files = [path for path in candidates if path.is_file()]
    if len(files) != 1:
        raise FileNotFoundError(f'Provide exactly one CAMS NetCDF for {month} under {directory}')
    return files[0]


@contextmanager
def month_dataset(month, directory):
    if directory is None:
        with open_cams_month(month) as (nc, url):
            yield nc, url
    else:
        path = local_month_path(month, directory)
        with h5py.File(path, 'r') as nc:
            yield nc, str(path)


@contextmanager
def batched_month_dataset(month):
    url = f'{MIRROR}/v4.6_ghi_{month.replace("-", "_")}.nc'
    reader = RangeReader(url)
    try:
        with MetadataFile(reader) as stream, h5py.File(stream, 'r') as nc:
            yield nc, url, reader
    finally:
        reader.close()


def month_lookup(nc, name):
    lat, lon, time, source, low, high, scale, offset = read_cams_grid(nc, name)
    rows = np.rint((89.95 - lat) * 10).astype(int)
    cols = np.rint((lon + 179.95) * 10).astype(int)
    if (not np.allclose(lat, 89.95 - rows / 10, atol=1e-5, rtol=0)
            or not np.allclose(lon, -179.95 + cols / 10, atol=1e-5, rtol=0)
            or len(np.unique(rows)) != len(rows) or len(np.unique(cols)) != len(cols)
            or np.min(rows) < 0 or np.max(rows) >= 1800 or np.min(cols) < 0 or np.max(cols) >= 3600):
        raise ValueError(f'Inconsistent CAMS coordinates in {name}')
    ri, ci = np.full(1800, -1), np.full(3600, -1)
    ri[rows], ci[cols] = np.arange(rows.size), np.arange(cols.size)
    times = {int(stamp): i for i, stamp in enumerate(time)}

    def load(tile, rows, cols):
        y, x = ri[rows], ci[cols]
        if (y < 0).any() or (x < 0).any():
            raise ValueError(f'CAMS crop does not include the whole tile {tile.sample_id}')
        t = times[int(pd.Timestamp(tile.fy4_window_end_utc).timestamp())]
        raw = source[t, y.min():y.max() + 1, x.min():x.max() + 1]
        mapped = raw[np.ix_(y - y.min(), x - x.min())]
        return np.where((mapped >= low) & (mapped <= high), (mapped.astype(float) * scale + offset) * 4, np.nan)

    return load


class BatchedLookup:
    def __init__(self, nc, url, reader):
        lat, lon, time, source, self.low, self.high, self.scale, self.offset = read_cams_grid(nc, url)
        if (source.shape[1:] != (1800, 3600)
                or not np.allclose(lat, 89.95 - np.arange(1800) / 10, atol=1e-5, rtol=0)
                or not np.allclose(lon, -179.95 + np.arange(3600) / 10, atol=1e-5, rtol=0)):
            raise UnsupportedLayout('CAMS file does not use the full native grid')
        self.times = {int(stamp): i for i, stamp in enumerate(time)}
        self.remote = RemoteChunks(reader, source)
        self.source = source
        self.verified = False

    def time_index(self, tile):
        return self.times[int(pd.Timestamp(tile.fy4_window_end_utc).timestamp())]

    def prefetch(self, records):
        tiles = list(records.itertuples(index=False))
        targets = set()
        for tile in tiles:
            y, x = cams_indices(tile)
            targets.update(chunk_keys(self.time_index(tile), y, x))
        self.chunks = self.remote.read(targets)
        if not self.verified:
            tile = tiles[len(tiles) // 2]
            y, x = map(np.unique, cams_indices(tile))
            t = self.time_index(tile)
            accelerated = read_box(self.chunks, t, y, x, self.remote.fill)
            standard = self.source[t, y.min():y.max() + 1, x.min():x.max() + 1]
            if not np.array_equal(accelerated, standard):
                raise ValueError('Batched retrieval disagrees with the regular HDF5 reader')
            self.verified = True

    def __call__(self, tile, rows, cols):
        y, x = np.unique(rows), np.unique(cols)
        raw = read_box(self.chunks, self.time_index(tile), y, x, self.remote.fill)
        raw = raw[np.ix_(rows - y.min(), cols - x.min())]
        return np.where((raw >= self.low) & (raw <= self.high),
                        (raw.astype(float) * self.scale + self.offset) * 4, np.nan)

def evaluate_window(window, load_cams, source, accumulators, candidates, counts, plotted):
    _, reader, drct, bicubic, clear = source
    anchors = ((np.arange(128) + 2) // 4).clip(0, 31)
    tiles = list(window.itertuples(index=False))
    geometry = [cams_indices(tile) for tile in tiles]
    row0 = min(rows.min() for rows, _ in geometry)
    col0 = min(cols.min() for _, cols in geometry)
    width = max(cols.max() for _, cols in geometry) - col0 + 1
    height = max(rows.max() for rows, _ in geometry) - row0 + 1
    ncell = np.zeros(width * height, dtype=np.int16)
    totals = np.zeros((5, ncell.size), dtype=np.float64)
    for tile, (rows, cols) in zip(tiles, geometry):
        cams = load_cams(tile, rows, cols)
        raw = reader.arrays(tile.npz_path)
        fy4 = raw['fy4'][tile.array_index][np.ix_(anchors, anchors)]
        fy3 = raw['fy3'][tile.array_index]
        c = clear[tile.clear_ghi_index]
        pos = tile.prediction_index
        values = (fy4, fy3, bicubic[pos] * c, drct[pos] * c)
        reference_valid = np.isfinite(cams)
        mask = reference_valid & np.isfinite(c) & (c > 0)
        for irradiance in values[:2]:
            mask &= np.isfinite(irradiance) & (irradiance >= 0) & ~np.isin(irradiance, (-999, 65532, 65535))
        for irradiance in values[2:]:
            mask &= np.isfinite(irradiance)
        count = int(mask.sum())
        counts.append((tile.test_index, tile.sample_id, int(reference_valid.sum()), count))
        if not count:
            continue
        x = cams[mask]
        for method, value in zip(METHODS, values):
            accumulators[0][method].update(x, value[mask])
        # Collect exactly the original fixed-seed global test-pixel locations for plotting.
        offset = tile.test_index * PIXELS
        begin, end = np.searchsorted(candidates, [offset, offset + PIXELS])
        local = candidates[begin:end] - offset
        local = local[mask.ravel()[local]]
        if local.size:
            plotted.append(np.column_stack((local + offset, cams.ravel()[local],
                                            values[2].ravel()[local], values[3].ravel()[local])))
        cell_ids = ((rows[:, None] - row0) * width + cols[None, :] - col0)[mask]
        used, local_id = np.unique(cell_ids, return_inverse=True)
        ncell[used] += np.bincount(local_id)
        for i, field in enumerate((cams, *values)):
            totals[i, used] += np.bincount(local_id, weights=field[mask])
    if (ncell > 100).any():
        raise ValueError('More than 100 fine pixel centres in a CAMS cell-window')
    full = ncell == 100
    reference = totals[0, full] / 100
    for i, method in enumerate(METHODS, start=1):
        accumulators[1][method].update(reference, totals[i, full] / 100)


def day_job(index, source, lookup, candidates):
    accumulators = [{method: source[0]() for method in METHODS} for _ in PROTOCOLS]
    counts, plotted = [], []
    for _, window in index.groupby(START, sort=True):
        evaluate_window(window, lookup, source, accumulators, candidates, counts, plotted)
    return {'counts': np.asarray(counts, dtype=np.int64),
            'sums': np.asarray([[[getattr(acc[method], field) for field in FIELDS] for method in METHODS]
                                for acc in accumulators]),
            'scatter': np.concatenate(plotted) if plotted else np.empty((0, 4))}


def process_month(task):
    month, index, directory, output, seed_indices, inputs, batched = task
    source = source_arrays(inputs)
    paths = {day: output / f'{day}.npz' for day in index[START].str[:10].unique()}
    def compute_days(lookup, prefetch=None):
        pending = index.loc[~index[START].str[:10].map(lambda day: paths[day].is_file())]
        for day, records in pending.groupby(pending[START].str[:10], sort=True):
            if prefetch:
                prefetch(records)
            result = day_job(records, source, lookup, seed_indices)
            save_npz(paths[day], **result)
            print(f'{day}  {len(records)} tiles  {result["counts"][:, 3].sum():,} pixels', flush=True)

    try:
        if any(not path.is_file() for path in paths.values()):
            print(f'{month}  matching {sum(not path.is_file() for path in paths.values())} days', flush=True)
            for attempt in range(4):
                try:
                    if batched:
                        with batched_month_dataset(month) as (nc, name, reader):
                            try:
                                lookup = BatchedLookup(nc, name, reader)
                                compute_days(lookup, lookup.prefetch)
                            except UnsupportedLayout as error:
                                print(f'{month}  using standard NetCDF reader: {error}', flush=True)
                                compute_days(month_lookup(nc, name))
                    else:
                        with month_dataset(month, directory) as (nc, name):
                            compute_days(month_lookup(nc, name))
                    break
                except (ClientError, OSError, TimeoutError, requests.RequestException) as error:
                    if directory is not None or attempt == 3:
                        raise
                    print(f'{month}  network retry {attempt + 1}/3: {error}', flush=True)
                    time.sleep(3 * (attempt + 1))
    finally:
        source[1].close()


def draw_pixel_scatter(pairs, output):
    methods = ('Bicubic', 'DRCT')
    style = load_module('formal_figure2', REPO / 'figures/draw_figure2_viridis.py')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8, 'pdf.fonttype': 42})
    x = pairs['CAMS'].to_numpy()
    fig = plt.figure(figsize=(style.PAGE_W / 72, style.PAGE_H / 72))
    outside = {}
    for i, (method, left, top) in enumerate(zip(methods, style.PLOT_LEFTS, style.PLOT_TOPS, strict=True)):
        y = pairs[method].to_numpy()
        _, ranks, _ = style.mass_kde2d_point_density(x, y)
        bottom = style.PAGE_H - top - style.PLOT_SIDE
        ax = fig.add_axes([left / style.PAGE_W, bottom / style.PAGE_H,
                           style.PLOT_SIDE / style.PAGE_W, style.PLOT_SIDE / style.PAGE_H])
        ax.scatter(x, y, s=.22, alpha=.075, c=ranks, cmap='viridis', edgecolors='none', rasterized=True)
        ax.plot(style.AXIS_LIMITS, style.AXIS_LIMITS, color='black', ls=(0, (6, 5)), lw=.8)
        ax.set(xlim=style.AXIS_LIMITS, ylim=style.AXIS_LIMITS, aspect='equal', xticks=style.TICKS,
               yticks=style.TICKS, xlabel='CAMS GHI [W/m²]')
        ax.grid(color='#9E9E9E', lw=.45, alpha=.75)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, width=.6, pad=1)
        ax.get_xticklabels()[-1].set_horizontalalignment('right')
        ax.add_patch(Rectangle((0, 1), 1, style.BAR_HEIGHT / style.PLOT_SIDE, transform=ax.transAxes,
                               facecolor='black', edgecolor='none', clip_on=False))
        ax.text(.5, 1.032, method, transform=ax.transAxes, color='white', ha='center', va='center')
        fig.text((left - 30) / style.PAGE_W, (bottom + style.PLOT_SIDE / 2) / style.PAGE_H,
                 f'{method} Result [W/m²]', rotation=90, ha='center', va='center')
        fig.text((left - 31) / style.PAGE_W, (style.PAGE_H - top + 4) / style.PAGE_H,
                 f'({chr(97+i)})', ha='left', va='center')
        outside[method] = int(((x < 0) | (x > 1200) | (y < 0) | (y > 1200)).sum())
    fig.savefig(output / 'figure2_cams.pdf', dpi=600)
    fig.savefig(output / 'figure2_cams.png', dpi=300)
    plt.close(fig)
    return outside


def finish(index, directory, output, comparison_id, inputs):
    totals = np.zeros((len(PROTOCOLS), len(METHODS), len(FIELDS)))
    coverage, plots = [], []
    for day in sorted(index[START].str[:10].unique()):
        with np.load(directory / f'{day}.npz', allow_pickle=False) as data:
            totals += data['sums']
            coverage.append(data['counts'])
            plots.append(data['scatter'])
    covered = pd.DataFrame(np.concatenate(coverage), columns=['test_index', 'sample_id', 'cams_valid_pixels',
                           'shared_valid_pixels']).sort_values('test_index')
    if (not np.array_equal(covered.test_index.to_numpy(), np.sort(index.test_index))
            or not (totals[0, :, 0] == covered.shared_valid_pixels.sum()).all()
            or not (totals[1, :, 0] == totals[1, 0, 0]).all()):
        raise ValueError('Checkpoint totals do not agree with the input samples')
    acc, reader, *_ = source_arrays(inputs)
    reader.close()
    records = []
    for protocol, methods in zip(PROTOCOLS, totals):
        for name, values in zip(METHODS, methods):
            running = acc()
            for field, value in zip(FIELDS, values):
                setattr(running, field, int(value) if field == 'n' else float(value))
            result = running.metrics()
            records.append(dict(protocol=protocol, method=name, n=running.n, r2=result['r2'],
                                rmse_w_m2=result['rmse'], mae_w_m2=result['mae'], mbe_w_m2=result['bias']))
    table = pd.DataFrame(records)
    if table.n.eq(0).any() or not np.isfinite(table.select_dtypes('number')).all().all():
        raise ValueError('One of the protocols has no usable metrics')
    draw = pd.DataFrame(np.concatenate(plots), columns=['global_pixel_index', 'CAMS', 'Bicubic', 'DRCT'])
    if not draw.global_pixel_index.is_unique:
        raise ValueError('Repeated scatter pixel')
    draw = draw.sort_values('global_pixel_index')
    outside = draw_pixel_scatter(draw, output)
    table.to_csv(output / 'metrics.csv', index=False)
    covered.to_csv(output / 'coverage.csv', index=False)
    save_npz(output / 'figure2_cams_pairs.npz', values=draw.to_numpy())
    (output / 'summary.json').write_text(json.dumps({'run_id': comparison_id, 'test_tiles': len(index),
        'tiles_with_matched_pixels': int(covered.shared_valid_pixels.gt(0).sum()),
        'matched_pixels': int(covered.shared_valid_pixels.sum()), 'full_native_cells': int(totals[1, 0, 0]),
        'scatter_plotted_pairs': len(draw), 'figure_outside_axes_0_to_1200': outside}, indent=2) + '\n',
        encoding='utf-8')
    print(table.round(6).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Configuration used to prepare the formal test index')
    parser.add_argument('--index', type=Path, help='Existing validated test_patch_index.csv')
    parser.add_argument('--bicubic-csi', type=Path, help='Override the archived Bicubic prediction path')
    parser.add_argument('--cams-dir', type=Path, help='Local CAMS NetCDF files with mirror-compatible metadata')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--batched-mirror', action='store_true', help='Combine HTTP range reads at the public mirror')
    parser.add_argument('--day', type=date.fromisoformat, help='Evaluate a single UTC test-set day (YYYY-MM-DD)')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.batched_mirror and args.cams_dir:
        parser.error('--batched-mirror applies to public remote data')
    config = load_config(args.config) if args.config or args.index is None else {}
    index_path = args.index or (Path(config['_output']) / 'test_patch_index.csv')
    index = read_test_index(index_path)
    prediction = Path(index.prediction_file.iloc[0]).resolve()
    bicubic = args.bicubic_csi or config.get('bicubic_prediction') or prediction.with_name('bicubic_prediction_csi.npy')
    inputs = (prediction, Path(bicubic).resolve(), Path(index.clear_ghi_file.iloc[0]).resolve())
    if args.day:
        index = index.loc[index[START].str.startswith(args.day.isoformat())]
    if index.empty:
        raise ValueError('There are no test-set tiles for the requested dates')
    out = args.out.resolve()
    if args.day and out == OUTPUT:
        out = out / args.day.isoformat()
    months = list(index.groupby(index[START].str[:7]))
    directory = args.cams_dir.resolve() if args.cams_dir else None
    provenance = {str(path): signature(path) for path in inputs + (prediction.parent / 'run_config.json',)}
    if directory:
        for month, _ in months:
            path = local_month_path(month, directory)
            provenance[str(path)] = signature(path)
    identity = hashlib.sha256(index[list(INDEX_COLUMNS)].to_csv(index=False).encode()
                              + json.dumps({'protocol': 1, 'source': MIRROR, 'inputs': provenance},
                                           sort_keys=True).encode()).hexdigest()
    checkpoint = out / 'checkpoints' / identity[:16]
    checkpoint.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(60)
    pixels = np.sort(random.choice(TEST_SAMPLES * PIXELS, 150000, replace=False))
    request = {'variable': ['global_horizontal_irradiation'], 'sky_type': ['observed_cloud'],
               'version': ['4.6_rev2'], 'area': AREA}
    (out / 'ads_requests.json').write_text(json.dumps({month: {**request, 'year': [month[:4]],
        'month': [month[5:]]} for month, _ in months}, indent=2) + '\n', encoding='utf-8')
    print(f'{len(index):,} tiles, {index[START].nunique():,} windows, {len(months)} months', flush=True)
    jobs = [(month, frame, directory, checkpoint, pixels, inputs, args.batched_mirror)
            for month, frame in months]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        for future in as_completed([pool.submit(process_month, job) for job in jobs]):
            future.result()
    finish(index, checkpoint, out, identity, inputs)


def read_test_index(path):
    index = pd.read_csv(path, usecols=INDEX_COLUMNS)
    rows, cols = index.global_row0, index.global_col0
    if (len(index) != TEST_SAMPLES or not np.array_equal(index.test_index, np.arange(TEST_SAMPLES))
            or not index.sample_id.is_unique or not index.test_index.eq(index.prediction_index).all()
            or not index.test_index.eq(index.clear_ghi_index).all()
            or index.duplicated([START, 'global_row0', 'global_col0']).any()
            or not (rows.between(0, 3600 - 128) & cols.between(0, 6200 - 128)).all()
            or index[['global_row0', 'global_col0']].mod(128).ne(0).any().any()
            or not index.hr_rows.eq(128).all() or not index.hr_cols.eq(128).all()
            or not index.grid_step_degrees.eq(.01).all() or not index.lr_stride.eq(4).all()
            or not index.lr_anchor_hr_offset.eq(0).all()
            or index.prediction_file.nunique(dropna=False) != 1 or index.clear_ghi_file.nunique(dropna=False) != 1):
        raise ValueError('Expected the complete aligned test index')
    start, end = (pd.to_datetime(index[key], format='%Y-%m-%dT%H:%M:%SZ', utc=True) for key in (START, END))
    if not (end - start).eq(pd.Timedelta(minutes=15)).all():
        raise ValueError('The formal FY-4A windows must span 15 minutes')
    return index


if __name__ == '__main__':
    main()
