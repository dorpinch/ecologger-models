"""
Builds phone\BioClip\names\<language code>.tsv: the common names of the species the models know, one file per
language, from iNaturalist's taxonomy archive (inat\inaturalist-taxonomy.dwca.zip).

Each line: "Genus species<TAB>common name". Keys are the models' own names (an iNaturalist name the model writes
differently is matched through the models' aliases.tsv, GBIF synonyms). One name per species: a name for the whole
world is preferred over a local one, then the first given.
"""
import csv
import io
import os
import re
import sys
import zipfile
from collections import defaultdict

csv.field_size_limit(10_000_000)
HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, "inat", "inaturalist-taxonomy.dwca.zip")
PHONE = os.path.join(HERE, "phone", "BioClip")
OUT = os.path.join(PHONE, "names")
CODE = re.compile(r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")

# the models' species, and their other names -> model names
known = set()
aliases = defaultdict(set)
for m in sorted(os.listdir(PHONE)):
    nt = os.path.join(PHONE, m, "names.tsv")
    if not os.path.isfile(nt):
        continue
    with open(nt, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) > 6 and p[5] and p[6]:
                known.add((p[5] + " " + p[6]).lower())
    at = os.path.join(PHONE, m, "aliases.tsv")
    if os.path.isfile(at):
        with open(at, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                for o in p[1:]:
                    aliases[p[0].lower()].add(o.lower())
print(f"models know {len(known):,} species; {len(aliases):,} other names", flush=True)

z = zipfile.ZipFile(ZIP)
# iNaturalist taxon id -> model names it stands for
ids = {}
with io.TextIOWrapper(z.open("taxa.csv"), encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        if r["taxonRank"] != "species":
            continue
        name = " ".join(r["scientificName"].split()[:2])
        lc = name.lower()
        keys = ({lc} if lc in known else set()) | aliases.get(lc, set())
        if keys:
            ids[r["id"]] = keys
print(f"{len(ids):,} iNaturalist species match the models", flush=True)

# language -> model name -> (rank, common name); rank 0 = for the whole world, 1 = local
names = defaultdict(dict)
for n in z.namelist():
    if not n.startswith("VernacularNames-"):
        continue
    with io.TextIOWrapper(z.open(n), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            keys = ids.get(r["id"])
            code = (r.get("language") or "").strip()
            common = " ".join((r.get("vernacularName") or "").split())
            if not keys or not common or not CODE.match(code):
                continue
            rank = 0 if not (r.get("locality") or r.get("countryCode")) else 1
            d = names[code]
            for k in keys:
                old = d.get(k)
                if old is None or rank < old[0]:
                    d[k] = (rank, common)

os.makedirs(OUT, exist_ok=True)
for old in os.listdir(OUT):
    if old.endswith(".tsv"):
        os.remove(os.path.join(OUT, old))
total = 0
for code, d in sorted(names.items()):
    path = os.path.join(OUT, code + ".tsv")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for k in sorted(d):
            f.write(k[:1].upper() + k[1:] + "\t" + d[k][1].replace("\t", " ") + "\n")
    total += os.path.getsize(path)
big = sorted(names.items(), key=lambda kv: -len(kv[1]))
print(f"{len(names)} languages, {total / 1e6:.1f} MB", flush=True)
print("largest:", ", ".join(f"{c} {len(d):,}" for c, d in big[:12]))
print("hebrew:", len(names.get("he", {})))
