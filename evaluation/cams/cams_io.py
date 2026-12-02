"""Read and validate CAMS v4.6 rev2 all-sky GHI NetCDF data."""

from contextlib import contextmanager
import time

from aiohttp import ClientError, ClientTimeout
import fsspec
import h5py
import numpy as np


MIRROR = 'https://www.soda-is.com/pub/files/cams/CAMS-MSG-HIMAWARI-v4.6rev2'
START = 'fy4_window_start_utc'
END = 'fy4_window_end_utc'
GHI = 'global_horizontal_irradiation'


@contextmanager
def open_cams_month(month):
    url = f'{MIRROR}/v4.6_ghi_{month.replace("-", "_")}.nc'
    client = {'trust_env': True, 'timeout': ClientTimeout(total=30, sock_read=15)}
    with fsspec.open(url, 'rb', block_size=64 * 1024, cache_type='blockcache',
                     client_kwargs=client) as remote:
        fetch = remote.cache.fetcher

        def retry_range(start, end):
            for attempt in range(5):
                try:
                    block = fetch(start, end)
                    if len(block) != end - start:
                        raise OSError(f'Incomplete CAMS range {start}–{end}')
                    return block
                except (ClientError, OSError, TimeoutError):
                    if attempt == 4:
                        raise
                    time.sleep(attempt + 1)

        remote.cache.fetcher = retry_range
        with h5py.File(remote) as nc:
            yield nc, url


def read_cams_grid(nc, url):
    lat, lon = (nc[name][:].astype(np.float64) for name in ('latitude', 'longitude'))
    time = nc['time']
    source = nc[GHI]
    if (nc.attrs['source'] != b'CAMS Radiation Service 4.6'
            or time.attrs['timezone'] != b'UTC' or b'end of the 15 min interval' not in time.attrs['info']
            or not time.attrs['units'].startswith(b'seconds since 1970-01-01 00:00:0')
            or source.attrs['units'] != b'W h m-2'
            or source.shape != (len(time), len(lat), len(lon))):
        raise ValueError(f'Unexpected CAMS file or metadata: {url}')
    time_values = time[:]
    timestamps = time_values.astype(np.int64)
    if not np.array_equal(timestamps, time_values) or np.any(np.diff(timestamps) != 900):
        raise ValueError(f'Unexpected CAMS time coordinates: {url}')
    low, high = source.attrs['valid_range']
    scale = float(source.attrs['scale_factor'][0])
    offset = float(np.asarray(source.attrs.get('add_offset', 0)).item())
    if scale <= 0 or low > high:
        raise ValueError(f'Invalid CAMS packing attributes: {url}')
    return lat, lon, timestamps, source, low, high, scale, offset
