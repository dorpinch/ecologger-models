"""
Builds the offline species map for EcoLogger from the GBIF SQL download (species per quarter-degree square).

File layout (little endian):
  magic  b"ECOSPM01"
  u32    version (1)
  u32    cells per degree (4)
  u32    number of species (S)
  u32    number of squares (Q)
  u64    offset of the names section
  u64    offset of the squares section
  u16 + utf8  source (DOI)
  names:   u32[S+1] byte offsets into the text that follows, then the names (utf8, no separators)
  squares: u32[Q] square keys (row * 1440 + col; row 0 = 90 S, col 0 = 180 W), sorted
           u32[Q+1] byte offsets into the data that follows
           data: per square, its species ids ascending, as varints of the gaps (the first as is)
Species ids are ordered by where the species live, so the ids in a square are close and the gaps small.
"""
import sys, zipfile, struct, time
import numpy as np
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[3])
from eqdg import rowcol

src, out = sys.argv[1], sys.argv[2]
DOI = "10.15468/dl.c4a5h8"
t0 = time.time()
names, cells = {}, {}
sp_parts, cell_parts = [], []
z = zipfile.ZipFile(src)
with z.open(z.infolist()[0].filename) as f:
    for k, ch in enumerate(pd.read_csv(f, sep="\t", usecols=["species", "cell"], dtype=str,
                                        chunksize=5_000_000, quoting=3, na_filter=False)):
        ch = ch[ch["species"].str.len() > 0]
        sp_parts.append(ch["species"].map(lambda v: names.setdefault(v, len(names))).to_numpy(np.int32))
        cell_parts.append(ch["cell"].map(lambda v: cells.setdefault(v, len(cells))).to_numpy(np.int32))
        print(f"read {(k + 1) * 5} M rows, {time.time() - t0:.0f} s", flush=True)
sp = np.concatenate(sp_parts); del sp_parts
ci = np.concatenate(cell_parts); del cell_parts
cell_key = np.zeros(len(cells), np.int64)
bad = 0
for code, i in cells.items():
    try:
        r, c = rowcol(code)
        cell_key[i] = r * 1440 + c if 0 <= r < 720 and 0 <= c < 1440 else -1
    except Exception:
        cell_key[i] = -1
        bad += 1
key = cell_key[ci]; del ci
ok = key >= 0
sp, key = sp[ok], key[ok].astype(np.int64)
print(f"{len(names)} species, {len(cells)} squares ({bad} unreadable codes), {len(sp)} pairs", flush=True)

# species ordered by where they live: Hilbert curve of their mean square (at 1 degree)
S = len(names)
cnt = np.bincount(sp, minlength=S).astype(np.float64)
mrow = np.bincount(sp, weights=(key // 1440).astype(np.float64), minlength=S) / np.maximum(cnt, 1)
mcol = np.bincount(sp, weights=(key % 1440).astype(np.float64), minlength=S) / np.maximum(cnt, 1)


def hilbert(x, y, order=9):
    d = np.zeros_like(x)
    s = 1 << (order - 1)
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64)
        ry = ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        # rotate
        flip = ry == 0
        swap_x = np.where(flip & (rx == 1), s - 1 - x, x)
        swap_y = np.where(flip & (rx == 1), s - 1 - y, y)
        x, y = np.where(flip, swap_y, swap_x), np.where(flip, swap_x, swap_y)
        s >>= 1
    return d


h = hilbert((mcol / 4).astype(np.int64), (mrow / 4).astype(np.int64))
order = np.argsort(h, kind="stable")           # new id -> old id
new_of_old = np.empty(S, np.int64); new_of_old[order] = np.arange(S)
name_list = list(names.keys())
sp = new_of_old[sp]

# unique pairs, sorted by square then species
pair = np.unique(key * (1 << 22) + sp)
key = pair >> 22
sid = (pair & ((1 << 22) - 1)).astype(np.int64)
del pair
sq_keys, first = np.unique(key, return_index=True)
Q = len(sq_keys)
gap = sid.copy()
gap[1:] -= sid[:-1]
gap[first] = sid[first]
v = gap.astype(np.uint64)
nb = 1 + (v >= 128) + (v >= 16384) + (v >= 2097152)
nb = nb.astype(np.int64)
pos = np.zeros(len(v), np.int64); pos[1:] = np.cumsum(nb)[:-1]
data = np.zeros(int(nb.sum()), np.uint8)
for k in range(4):
    m = nb > k
    byte = ((v[m] >> np.uint64(7 * k)) & np.uint64(0x7F)).astype(np.uint8)
    byte |= np.where(nb[m] > k + 1, 0x80, 0).astype(np.uint8)
    data[pos[m] + k] = byte
sq_bytes = np.add.reduceat(nb, first)
sq_off = np.zeros(Q + 1, np.int64); sq_off[1:] = np.cumsum(sq_bytes)
print(f"{Q} squares, {len(sid)} pairs, data {len(data) / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)

# names
enc = [name_list[o].encode("utf-8") for o in order]
noff = np.zeros(S + 1, np.int64); noff[1:] = np.cumsum([len(e) for e in enc])
text = b"".join(enc)

with open(out, "wb") as f:
    src_b = DOI.encode("utf-8")
    head = b"ECOSPM01" + struct.pack("<IIII", 1, 4, S, Q)
    head_len = len(head) + 16 + 2 + len(src_b)
    names_at = head_len
    squares_at = names_at + 4 * (S + 1) + len(text)
    f.write(head + struct.pack("<QQ", names_at, squares_at) + struct.pack("<H", len(src_b)) + src_b)
    f.write(noff.astype("<u4").tobytes()); f.write(text)
    f.write(sq_keys.astype("<u4").tobytes()); f.write(sq_off.astype("<u4").tobytes()); f.write(data.tobytes())
import os
print(f"written {out}: {os.path.getsize(out) / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
