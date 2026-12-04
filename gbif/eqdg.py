"""Extended quarter-degree grid codes (GBIF_EQDGCode level 2) <-> quarter-degree row/column."""
import math

# quadrant letters: A north-west, B north-east, C south-west, D south-east
_Q = {"A": (1, 0), "B": (1, 1), "C": (0, 0), "D": (0, 1)}  # (north half?, east half?)


def code_of(lat, lon):
    """The level-2 code of a point, the way GBIF writes it (for checking the decoder)."""
    ew = "E" if lon >= 0 else "W"
    ns = "N" if lat >= 0 else "S"
    alon, alat = abs(lon), abs(lat)
    dlon, dlat = int(math.floor(alon)), int(math.floor(alat))
    out = f"{ew}{dlon:03d}{ns}{dlat:02d}"
    # position inside the degree, west->east and south->north
    fx = (lon - math.floor(lon))
    fy = (lat - math.floor(lat))
    for _ in range(2):
        east = fx >= 0.5
        north = fy >= 0.5
        out += {(True, False): "A", (True, True): "B", (False, False): "C", (False, True): "D"}[(north, east)]
        fx = fx * 2 - (1 if east else 0)
        fy = fy * 2 - (1 if north else 0)
    return out


def rowcol(code):
    """Quarter-degree row (0 = 90 S) and column (0 = 180 W) of a level-2 code."""
    ew, ns = code[0], code[4]
    dlon, dlat = int(code[1:4]), int(code[5:7])
    lon0 = dlon if ew == "E" else -dlon - 1  # western edge of the degree
    lat0 = dlat if ns == "N" else -dlat - 1  # southern edge
    x, y = 0, 0
    for ch in code[7:9]:
        n, e = _Q[ch]
        x = x * 2 + e
        y = y * 2 + n
    row = (lat0 + 90) * 4 + y
    col = (lon0 + 180) * 4 + x
    return row, col
