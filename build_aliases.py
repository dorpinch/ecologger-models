"""
Builds aliases.tsv for each converted model in phone\<id>\: other Latin names of the model's species, from GBIF's
name list (gbif\simple.txt.gz), so the app can match area lists offline.

Each line: "other name<TAB>model name[<TAB>model name]", sorted, lowercase key. Same rule as the app's online GBIF step:
  - the other name's accepted species, if the model knows it;
  - otherwise the accepted species' plain synonyms (SYNONYM, HOMOTYPIC_SYNONYM) that the model knows, at most 2;
  - species rank only (no subspecies), two-word names only; names with two different accepted species are skipped.

Usage: python build_aliases.py [model ids...]   (default: every folder in phone\)
"""
import gzip
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
GBIF = os.path.join(HERE, "gbif", "simple.txt.gz")
PHONE = os.path.join(HERE, "phone", "BioClip")

ACCEPTED = {"ACCEPTED", "DOUBTFUL"}
PLAIN = {"SYNONYM", "HOMOTYPIC_SYNONYM"}
ANY_SYN = PLAIN | {"HETEROTYPIC_SYNONYM"}  # usages a name may be matched to (not misapplied, not pro parte)


def rows():
    """(key, accepted key, status, canonical) of species-rank, two-word GBIF names."""
    with gzip.open(GBIF, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split("\t", 21)
            if p[5] != "SPECIES":
                continue
            cn = p[19]
            if cn == "\\N" or cn.count(" ") != 1:
                continue
            st = p[4]
            # the accepted species (GBIF's speciesKey), also when a synonym points to a subspecies or variety
            sp = p[16] if p[16] != "\\N" else None
            if st in ACCEPTED:
                yield p[0], sp or p[0], st, cn, p[1]
            elif st in ANY_SYN and (sp or p[1] != "\\N"):
                yield p[0], sp or p[1], st, cn, p[1]


def main():
    models = sys.argv[1:] or sorted(d for d in os.listdir(PHONE) if os.path.isfile(os.path.join(PHONE, d, "names.tsv")))
    names = {}  # model -> {lowercase: as the model writes it}
    for m in models:
        d = {}
        with open(os.path.join(PHONE, m, "names.tsv"), encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) > 6 and p[5] and p[6]:
                    s = p[5] + " " + p[6]
                    d.setdefault(s.lower(), s)
        names[m] = d
        print(f"{m}: {len(d):,} species")
    anymodel = set().union(*names.values())

    t = time.time()
    # pass 1: accepted species that are, or have a plain synonym, in a model
    relevant = set()
    for key, acc, st, cn, parent in rows():
        if cn.lower() in anymodel and (st in ACCEPTED or st in PLAIN):
            relevant.add(acc)
    print(f"pass 1: {len(relevant):,} accepted species concern the models ({time.time() - t:.0f} s)")

    # pass 2: their names and plain synonyms, and every name that points to them
    acc_name = {}
    plain_syn = defaultdict(list)
    wanted = set()
    for key, acc, st, cn, parent in rows():
        if acc in relevant:
            if st in ACCEPTED and key == acc:
                acc_name[acc] = cn
            elif st in PLAIN and parent == acc:  # synonyms of the species itself, not of its subspecies
                plain_syn[acc].append(cn)
            wanted.add(cn.lower())
    print(f"pass 2: {len(wanted):,} names to resolve ({time.time() - t:.0f} s)")

    # pass 3: every usage of those names (to resolve a name to one accepted species, as GBIF's match does)
    usages = defaultdict(lambda: [set(), set()])  # name -> [accepted keys where it is accepted, accepted keys of its synonym usages]
    for key, acc, st, cn, parent in rows():
        lc = cn.lower()
        if lc in wanted:
            usages[lc][0 if st in ACCEPTED else 1].add(acc)
    print(f"pass 3 done ({time.time() - t:.0f} s)")

    out = {m: [] for m in models}
    for lc, (as_acc, as_syn) in usages.items():
        # GBIF's match prefers the accepted usage of a name; otherwise it must point to one species
        accs = as_acc if as_acc else as_syn
        if len(accs) != 1:
            continue
        acc = next(iter(accs))
        acn = acc_name.get(acc)
        if not acn:
            continue
        for m in models:
            d = names[m]
            if lc in d:
                continue  # the model knows it already
            if acn.lower() != lc and acn.lower() in d:
                cands = [d[acn.lower()]]
            else:
                cands = []
                for s in plain_syn.get(acc, []):
                    sl = s.lower()
                    if sl != lc and sl in d and d[sl] not in cands:
                        cands.append(d[sl])
                if len(cands) > 2:
                    cands = []
            if cands:
                out[m].append(lc + "\t" + "\t".join(cands))
    for m in models:
        lines = sorted(out[m])
        path = os.path.join(PHONE, m, "aliases.tsv")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(f"{m}: {len(lines):,} other names, {os.path.getsize(path) / 1e6:.1f} MB")


main()
