"""Counts species-square pairs in the GBIF download at 25, 50 and 100 km (EQDG levels 2, 1, 0)."""
import sys, zipfile, time
import numpy as np
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")

z = zipfile.ZipFile(sys.argv[1])
name = z.infolist()[0].filename
sp_ids, cells = {}, {}
keys2 = []
t0 = time.time()
with z.open(name) as f:
    for k, ch in enumerate(pd.read_csv(f, sep="\t", usecols=["specieskey", "cell"], dtype=str,
                                        chunksize=5_000_000, quoting=3, na_filter=False)):
        s = ch["specieskey"].map(lambda v: sp_ids.setdefault(v, len(sp_ids))).to_numpy(np.int64)
        c = ch["cell"].map(lambda v: cells.setdefault(v, len(cells))).to_numpy(np.int64)
        keys2.append(s * 10_000_000 + c)
        print(f"{(k + 1) * 5} M rows, {time.time() - t0:.0f} s", flush=True)
keys2 = np.concatenate(keys2)
cell_names = np.array(list(cells.keys()))
# coarser cell ids: drop 1 or 2 trailing letters of the code
def coarse(drop):
    m, ids = {}, []
    for cn in cell_names:
        ids.append(m.setdefault(cn[:len(cn) - drop], len(m)))
    return np.array(ids, np.int64), len(m)
print("species:", len(sp_ids))
for label, drop in (("25 km (1/4 deg)", 0), ("50 km (1/2 deg)", 1), ("100 km (1 deg)", 2)):
    cid, ncell = coarse(drop)
    k = (keys2 // 10_000_000) * 10_000_000 + cid[keys2 % 10_000_000]
    n = len(np.unique(k))
    print(f"{label}: {ncell} squares, {n:,} species-square pairs", flush=True)
