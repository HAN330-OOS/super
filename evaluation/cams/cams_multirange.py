"""Batch HTTP range reads for the published CAMS HDF5 chunk layout."""

from bisect import bisect_right
from collections import defaultdict
from email.parser import BytesParser
from email.policy import default
from functools import lru_cache
import io
import re
import struct
import time
import zlib

import h5py
import numpy as np
import requests


CONTENT_RANGE = re.compile(r'bytes (\d+)-(\d+)/(\d+)\Z')
LAYOUT = struct.Struct('<BB B Q 4I')
NODE = struct.Struct('<4sBBHQQ')
KEY = struct.Struct('<II4Q')
ENTRY = struct.Struct('<II5Q')
CHUNKS = (96, 4, 4)


class UnsupportedLayout(ValueError):
    pass


class RangeReader:
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        self.file_size = None
        self.etag = None

    def close(self):
        self.session.close()

    def get_batch(self, spans):
        headers = {'Range': 'bytes=' + ','.join(f'{a}-{b - 1}' for a, b in spans),
                   'Accept-Encoding': 'identity'}
        if self.etag:
            headers['If-Match'] = self.etag
        for attempt in range(4):
            try:
                with self.session.get(self.url, headers=headers, timeout=(12, 35), stream=True) as r:
                    if r.status_code != 206:
                        raise OSError(f'CAMS range request returned HTTP {r.status_code}')
                    tag = r.headers.get('ETag')
                    if self.etag is not None and tag != self.etag:
                        raise ValueError('CAMS remote file changed during this extraction')
                    self.etag = tag
                    ctype = r.headers['Content-Type']
                    raw = r.content
                    if ctype.startswith('multipart/byteranges'):
                        message = BytesParser(policy=default).parsebytes(
                            f'Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n'.encode('ascii') + raw)
                        parts = [(part['Content-Range'], part.get_payload(decode=True))
                                 for part in message.iter_parts()]
                    else:
                        parts = [(r.headers.get('Content-Range'), raw)]
                    blocks = {}
                    for extent, payload in parts:
                        match = CONTENT_RANGE.fullmatch(extent or '')
                        if not match:
                            raise OSError('CAMS server returned an invalid range header')
                        start, last, total = map(int, match.groups())
                        if len(payload) != last + 1 - start or total != (self.file_size or total):
                            raise OSError('CAMS range returned an inconsistent number of bytes')
                        self.file_size = total
                        blocks[start, last + 1] = payload
                    if set(blocks) != set(spans):
                        raise OSError('CAMS server returned different byte ranges than requested')
                    return blocks
            except (requests.RequestException, OSError):
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

    def read(self, spans):
        # Coalesce nearby intervals, maintaining a budget for slow mirror responses.
        merged = []
        for start, end in sorted(set(spans)):
            if merged and start <= merged[-1][1] + 256 and end - merged[-1][0] <= 131072:
                merged[-1][1] = max(merged[-1][1], end)
                merged[-1][2].append((start, end))
            else:
                merged.append([start, end, [(start, end)]])
        batches, current, size = [], [], 0
        for span in merged:
            weight = span[1] - span[0]
            if current and (len(current) >= 80 or size + weight > 131072):
                batches.append(current)
                current, size = [], 0
            current.append(span)
            size += weight
        if current:
            batches.append(current)
        result = {}
        for batch in batches:
            blocks = self.get_batch([(a, b) for a, b, _ in batch])
            for a, b, originals in batch:
                for start, end in originals:
                    result[start, end] = blocks[a, b][start - a:end - a]
        return result


class MetadataFile(io.RawIOBase):
    """Read HDF5 metadata without fetching large blocks around small reads."""

    def __init__(self, reader):
        self.reader = reader
        self.position = 0
        self.block = lru_cache(maxsize=128)(self._block)
        self.first = reader.get_batch([(0, 1024)])[0, 1024]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.reader.file_size}
        position = base[whence] + offset
        if position < 0:
            raise ValueError('Cannot seek before the start of the CAMS file')
        self.position = position
        return position

    def _block(self, start, end):
        if end <= len(self.first):
            return self.first[start:end]
        return self.reader.get_batch([(start, end)])[start, end]

    def readinto(self, buffer):
        buffer = memoryview(buffer).cast('B')
        start = self.position
        end = min(start + len(buffer), self.reader.file_size)
        if end <= start:
            return 0
        block_start = start // 1024 * 1024
        block_end = min(block_start + 1024, self.reader.file_size)
        if end <= block_end:
            data = self.block(block_start, block_end)[start - block_start:end - block_start]
        else:
            data = self.reader.get_batch([(start, end)])[start, end]
        buffer[:len(data)] = data
        self.position = end
        return len(data)

    def close(self):
        self.block.cache_clear()
        super().close()


def root_address(reader, dataset):
    # H5Oget_info also computes chunk-index metadata sizes in this HDF5 version.
    low, high = h5py.h5g.get_objinfo(dataset.file.id, dataset.name.encode()).objno
    address = low + (high << 32)
    spans = [(0, 96), (address, address + 2048)]
    data = reader.read(spans)
    superblock, header = (data[span] for span in spans)
    if (superblock[:8] != b'\x89HDF\r\n\x1a\n' or superblock[8] != 0
            or superblock[13:15] != b'\x08\x08'):
        raise UnsupportedLayout('Unexpected CAMS HDF5 superblock')
    if header[0] == 1:
        offset = 16
        length = struct.unpack_from('<I', header, 8)[0]
        message_header = 8
        unpack_type_size = '<HH'
    elif header[:5] == b'OHDR\x02':
        flags = header[5]
        offset = 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
        width = 1 << (flags & 3)
        length = int.from_bytes(header[offset:offset + width], 'little')
        offset += width
        message_header = 6 if flags & 4 else 4
        unpack_type_size = '<BH'
    else:
        raise UnsupportedLayout('Unexpected CAMS dataset object header')
    end = offset + length
    if end > len(header):
        raise UnsupportedLayout('CAMS dataset layout message exceeds the initial header')
    while offset + message_header <= end:
        kind, size = struct.unpack_from(unpack_type_size, header, offset)
        offset += message_header
        if kind == 8:
            if size < LAYOUT.size:
                raise UnsupportedLayout('Unexpected CAMS layout message size')
            version, mode, ndim, root, *dimensions = LAYOUT.unpack_from(header, offset)
            if (version, mode, ndim, tuple(dimensions)) != (3, 2, 4, (*CHUNKS, 1)):
                raise UnsupportedLayout('CAMS uses a different chunk index layout')
            return root
        offset += size
    raise UnsupportedLayout('CAMS data-layout message not found in the first header')


def parse_node(payload):
    sig, kind, level, count, _, _ = NODE.unpack_from(payload)
    if sig != b'TREE' or kind != 1 or NODE.size + count * ENTRY.size + KEY.size > len(payload):
        raise UnsupportedLayout('Unexpected CAMS B-tree node')
    entries = [ENTRY.unpack_from(payload, NODE.size + i * ENTRY.size) for i in range(count)]
    last = KEY.unpack_from(payload, NODE.size + count * ENTRY.size)[2:]
    offsets = [tuple(value[2:6]) for value in entries] + [tuple(last)]
    if offsets != sorted(offsets):
        raise UnsupportedLayout('Unsorted CAMS chunk-index records')
    return level, entries, offsets


class RemoteChunks:
    def __init__(self, reader, source):
        if source.chunks != CHUNKS or source.dtype != np.dtype('uint8'):
            raise UnsupportedLayout('Unexpected CAMS chunk shape or dtype')
        p = source.id.get_create_plist()
        self.filters = tuple(p.get_filter(i)[0] for i in range(p.get_nfilters()))
        if any(f not in (1, 2) for f in self.filters):
            raise UnsupportedLayout('Unexpected CAMS compression filter')
        self.reader = reader
        self.root = root_address(reader, source)
        self.nodes = {}
        self.fill = int(source.fillvalue)

    def locate(self, targets):
        frontier = {self.root: targets}
        chunks = {}
        while frontier:
            spans = {a: (a, min(a + 4096, self.reader.file_size)) for a in frontier if a not in self.nodes}
            if spans:
                pages = self.reader.read(spans.values())
                self.nodes.update({a: parse_node(pages[span]) for a, span in spans.items()})
            next_level = defaultdict(list)
            for address, keys in frontier.items():
                level, entries, offsets = self.nodes[address]
                if level:
                    for key in keys:
                        pos = bisect_right(offsets, key) - 1
                        if 0 <= pos < len(entries):
                            next_level[entries[pos][-1]].append(key)
                else:
                    found = {tuple(entry[2:6]): (entry[-1], entry[0], entry[1]) for entry in entries}
                    chunks.update((key, found[key]) for key in keys if key in found)
            frontier = next_level
        return chunks

    def read(self, keys):
        locations = self.locate(keys)
        spans = [(address, address + size) for address, size, _ in locations.values()]
        payloads = self.reader.read(spans)
        chunks = {}
        for key, (address, size, mask) in locations.items():
            if not 0 < size <= np.prod(CHUNKS) + 64 or mask >= 1 << len(self.filters):
                raise ValueError('CAMS compressed payload size or filter mask is invalid')
            raw = payloads[address, address + size]
            for i, code in reversed(tuple(enumerate(self.filters))):
                # Shuffle on a one-byte unsigned value is an identity operation.
                if not (mask & (1 << i)) and code == 1:
                    raw = zlib.decompress(raw)
            if len(raw) != np.prod(CHUNKS):
                raise ValueError('CAMS decoded chunk does not have the expected size')
            chunks[key] = np.frombuffer(raw, dtype=np.uint8).reshape(CHUNKS)
        return chunks


def chunk_keys(t, rows, cols):
    return {(t // 96 * 96, int(r) * 4, int(c) * 4, 0) for r in np.unique(rows // 4)
            for c in np.unique(cols // 4)}


def read_box(chunks, t, rows, cols, fill):
    result = np.full((len(rows), len(cols)), fill, dtype=np.uint8)
    for _, r, c, _ in chunk_keys(t, rows, cols):
        key = (t // 96 * 96, r, c, 0)
        if key in chunks:
            ri = np.flatnonzero((rows >= r) & (rows < r + 4))
            ci = np.flatnonzero((cols >= c) & (cols < c + 4))
            result[np.ix_(ri, ci)] = chunks[key][t % 96][np.ix_(rows[ri] - r, cols[ci] - c)]
    return result
