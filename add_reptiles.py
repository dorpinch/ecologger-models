"""
Adds the reptile name codes (reptiles\codes.npy, reptiles\names.json) to phone\BioClip\bioclip-2.5:
appends rows to emb.f16 and names.tsv and raises the count in info.json. Runs once (stops if already added).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "phone", "BioClip", "bioclip-2.5")
codes = np.load(os.path.join(HERE, "reptiles", "codes.npy")).astype(np.float32)
names = json.load(open(os.path.join(HERE, "reptiles", "names.json"), encoding="utf-8"))
assert len(codes) == len(names), (len(codes), len(names))

info_path = os.path.join(FOLDER, "info.json")
info = json.load(open(info_path, encoding="utf-8"))
dim, count = info["dim"], info["count"]
emb_path = os.path.join(FOLDER, "emb.f16")
size = os.path.getsize(emb_path)
if size != count * dim * 2:
    raise SystemExit(f"emb.f16 is {size} bytes, not {count} x {dim} x 2: already added?")
with open(os.path.join(FOLDER, "names.tsv"), encoding="utf-8") as f:
    lines = sum(1 for _ in f)
if lines != count:
    raise SystemExit(f"names.tsv has {lines} lines, not {count}")
assert codes.shape[1] == dim

with open(emb_path, "ab") as f:
    f.write(np.ascontiguousarray(codes).astype("<f2").tobytes())
with open(os.path.join(FOLDER, "names.tsv"), "a", encoding="utf-8", newline="\n") as f:
    for ranks, common in names:
        sci = (list(ranks) + [""] * 7)[:7]
        f.write("\t".join(s.replace("\t", " ").replace("\n", " ") for s in sci + [common or ""]) + "\n")
info["count"] = count + len(names)
with open(info_path, "w", encoding="utf-8") as f:
    json.dump(info, f, indent=1)
print(f"added {len(names)} reptiles: {count} -> {info['count']} names")
