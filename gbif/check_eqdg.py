"""Checks the code decoder: real records of a few species (GBIF API) must fall in squares the download lists for them."""
import sys, json, urllib.request, urllib.parse, zipfile, io
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[2])
from eqdg import code_of, rowcol

want = {"Lindmania subsimplex", "Condalia ericoides", "Parmotrema perforatum", "Axonopus fissifolius"}
cells = {w: set() for w in want}
z = zipfile.ZipFile(sys.argv[1])
with z.open(z.infolist()[0].filename) as f:
    t = io.TextIOWrapper(f, encoding="utf-8")
    next(t)
    for k, line in enumerate(t):
        p = line.rstrip("\n").split("\t")
        if p[1] in want:
            cells[p[1]].add(p[2])
        if k > 15_000_000:
            break
for sp in want:
    q = urllib.parse.urlencode({"scientificName": sp, "hasCoordinate": "true", "limit": 100})
    req = urllib.request.Request("https://api.gbif.org/v1/occurrence/search?" + q, headers={"User-Agent": "EcoLogger"})
    res = json.load(urllib.request.urlopen(req, timeout=60))["results"]
    pts = [(r["decimalLatitude"], r["decimalLongitude"]) for r in res if "decimalLatitude" in r]
    hit = sum(code_of(a, b) in cells[sp] for a, b in pts)
    # the decoder must give back the square of each point
    back = all(rowcol(code_of(a, b)) == (int((a + 90) * 4), int((b + 180) * 4)) for a, b in pts)
    print(f"{sp}: {len(cells[sp])} squares in the download, {hit}/{len(pts)} API points fall in them, decoder round trip {back}")
