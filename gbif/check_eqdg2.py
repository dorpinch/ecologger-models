"""Which quadrant convention GBIF uses: for a few species, the share of API points whose square is in the download, per convention."""
import sys, json, math, urllib.request, urllib.parse, zipfile, io, itertools
sys.stdout.reconfigure(encoding="utf-8")

want = ["Lindmania subsimplex", "Condalia ericoides", "Nitella tenuissima", "Hirtella racemosa", "Solanum riparium"]
cells = {w: set() for w in want}
z = zipfile.ZipFile(sys.argv[1])
with z.open(z.infolist()[0].filename) as f:
    t = io.TextIOWrapper(f, encoding="utf-8")
    next(t)
    ws = set(want)
    for line in t:
        p = line.split("\t", 3)
        if p[1] in ws:
            cells[p[1]].add(p[2])


def code(lat, lon, letters, deg_mode):
    ew = "E" if lon >= 0 else "W"
    ns = "N" if lat >= 0 else "S"
    out = f"{ew}{int(math.floor(abs(lon))):03d}{ns}{int(math.floor(abs(lat))):02d}"
    if deg_mode == "abs":  # quadrants measured away from 0,0
        fx, fy = abs(lon) % 1, abs(lat) % 1
        flip_x, flip_y = lon < 0, lat < 0
    else:  # quadrants in true geographic directions
        fx, fy = lon - math.floor(lon), lat - math.floor(lat)
        flip_x = flip_y = False
        # western/southern degrees named by their abs floor: true position inside uses the real floor
        if lon < 0:
            out = out[:1] + f"{int(math.floor(abs(lon))):03d}" + out[4:]
    for _ in range(2):
        east = fx >= 0.5
        north = fy >= 0.5
        e2 = (not east) if flip_x else east
        n2 = (not north) if flip_y else north
        out += letters[(n2, e2)]
        fx = fx * 2 - (1 if east else 0)
        fy = fy * 2 - (1 if north else 0)
    return out


conventions = {}
for perm in itertools.permutations("ABCD"):
    keys = [(True, False), (True, True), (False, False), (False, True)]
    conventions["".join(perm)] = dict(zip(keys, perm))
pts = {}
for sp in want:
    q = urllib.parse.urlencode({"scientificName": sp, "hasCoordinate": "true", "limit": 300})
    req = urllib.request.Request("https://api.gbif.org/v1/occurrence/search?" + q, headers={"User-Agent": "EcoLogger"})
    res = json.load(urllib.request.urlopen(req, timeout=60))["results"]
    pts[sp] = [(r["decimalLatitude"], r["decimalLongitude"]) for r in res if "decimalLatitude" in r]
scores = []
for name, letters in conventions.items():
    for mode in ("abs", "true"):
        hit = tot = 0
        for sp in want:
            for a, b in pts[sp]:
                tot += 1
                hit += code(a, b, letters, mode) in cells[sp]
        scores.append((hit / max(tot, 1), name, mode))
scores.sort(reverse=True)
for s in scores[:6]:
    print(f"{s[0]:.3f}  letters NW,NE,SW,SE = {s[1]}  quadrants {s[2]}")
print({sp: (len(cells[sp]), len(pts[sp])) for sp in want})
