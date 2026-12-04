"""
Adds the outlines of countries and provinces (Natural Earth 1:10m, public domain) to the species map file,
so the app can pick a country or province and list its species without a connection.

Appended to the end of species-map-gbif.bin (an earlier places section is replaced):
  places: u32 N, u32[N+1] byte offsets into the blob that follows
          per place: u8 kind (0 country, 1 province), u16 + utf8 name shown, u16 + utf8 other names ("|" between),
                     f32 south, north, west, east, u32 rings, per ring: u32 points, then the points as
                     varints of zigzag differences (lon, lat in 1/100000 degree; the first from 0)
  trailer: u64 offset of the places section, b"ECOPLC01"
A point is inside a place when it is inside an odd number of its rings.
Run: python add_places.py <species-map-gbif.bin> <folder with the two Natural Earth zips>
"""
import sys, os, io, struct, zipfile
sys.stdout.reconfigure(encoding="utf-8")


def read_layer(zpath):
    z = zipfile.ZipFile(zpath)
    nm = {os.path.splitext(n)[1].lower(): n for n in z.namelist()}
    shp, dbf = z.read(nm[".shp"]), z.read(nm[".dbf"])
    # dbf
    nrec, hlen, rlen = struct.unpack_from("<IHH", dbf, 4)
    fields, p = [], 32
    while dbf[p] != 0x0D:
        name = dbf[p:p + 11].split(b"\0")[0].decode()
        fields.append((name, dbf[p + 16]))
        p += 32
    rows = []
    for i in range(nrec):
        r, q, d = hlen + i * rlen, 1, {}
        for name, ln in fields:
            d[name] = dbf[r + q:r + q + ln].decode("utf-8", "replace").replace("\0", "").strip()
            q += ln
        rows.append(d)
    # shp (polygons)
    shapes, p = [], 100
    while p < len(shp):
        _, clen = struct.unpack_from(">ii", shp, p)
        c = p + 8
        st, = struct.unpack_from("<i", shp, c)
        rings = []
        if st == 5:
            nparts, npts = struct.unpack_from("<ii", shp, c + 36)
            parts = list(struct.unpack_from(f"<{nparts}i", shp, c + 44)) + [npts]
            pts = struct.unpack_from(f"<{2 * npts}d", shp, c + 44 + 4 * nparts)
            for a, b in zip(parts, parts[1:]):
                rings.append([(pts[2 * k], pts[2 * k + 1]) for k in range(a, b)])
        shapes.append(rings)
        p = c + 2 * clen
    return rows, shapes


def varint(v, out):
    v = (v << 1) ^ (v >> 63)  # zigzag
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)


def place_bytes(kind, name, other, rings):
    out = bytearray()
    out += struct.pack("<B", kind)
    for s in (name, other):
        b = s.encode("utf-8")[:65535]
        out += struct.pack("<H", len(b)) + b
    xs = [x for r in rings for x, _ in r]; ys = [y for r in rings for _, y in r]
    out += struct.pack("<ffff", min(ys), max(ys), min(xs), max(xs))
    out += struct.pack("<I", len(rings))
    for r in rings:
        out += struct.pack("<I", len(r))
        px = py = 0
        for x, y in r:
            ix, iy = round(x * 1e5), round(y * 1e5)
            varint(ix - px, out); varint(iy - py, out)
            px, py = ix, iy
    return bytes(out)


def alt(d, keys, shown):
    seen, res = {shown.lower()}, []
    for k in keys:
        v = d.get(k, "")
        if v and v.lower() not in seen:
            seen.add(v.lower()); res.append(v)
    return "|".join(res)


bin_path, ne = sys.argv[1], sys.argv[2]
places = []
rows, shapes = read_layer(os.path.join(ne, "ne_10m_admin_0_countries.zip"))
names0 = ["NAME_LONG", "FORMAL_EN", "NAME_HE", "NAME_AR", "NAME_DE", "NAME_ES", "NAME_FR", "NAME_RU", "ADMIN"]
for d, rings in zip(rows, shapes):
    if rings:
        places.append((0, d["NAME"], alt(d, names0, d["NAME"]), rings))
n0 = len(places)
rows, shapes = read_layer(os.path.join(ne, "ne_10m_admin_1_states_provinces.zip"))
names1 = ["name_en", "name_local", "name_alt", "woe_name", "gn_name", "name_he", "name_ar", "name_de", "name_es", "name_fr", "name_ru"]
for d, rings in zip(rows, shapes):
    if rings and d.get("name"):
        shown = d["name"] + (", " + d["admin"] if d.get("admin") else "")
        places.append((1, shown, alt(d, names1, d["name"]), rings))
blobs = [place_bytes(*p) for p in places]
verts = sum(len(r) for p in places for r in p[3])
print(f"{n0} countries, {len(places) - n0} provinces, {verts:,} points")

data = open(bin_path, "rb").read()
if data[-8:] == b"ECOPLC01":
    data = data[:struct.unpack_from("<Q", data, len(data) - 16)[0]]
offs = [0]
for b in blobs:
    offs.append(offs[-1] + len(b))
sec = struct.pack("<I", len(blobs)) + struct.pack(f"<{len(offs)}I", *offs) + b"".join(blobs)
tmp = bin_path + ".tmp"
with open(tmp, "wb") as f:
    f.write(data); f.write(sec); f.write(struct.pack("<Q", len(data)) + b"ECOPLC01")
os.replace(tmp, bin_path)
print(f"places section {len(sec) / 1e6:.1f} MB, file now {os.path.getsize(bin_path) / 1e6:.0f} MB")
isr = [p for p in places if p[0] == 0 and p[1] == "Israel"]
print("Israel:", isr[0][2] if isr else "missing", sum(len(r) for r in isr[0][3]) if isr else 0, "points")
