"""Rename real cross streets by the house numbers around them -> docs/roads.js

A road gets "Nth St" where it runs along the contour of north-south house numbers ~N00, and
"N00 E/W block" where it runs along the contour of east-west house numbers.
Road shapes: OpenStreetMap via Overpass (cached in data/raw/roads.json).
"""
import json, runpy, urllib.parse, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
g = runpy.run_path(str(ROOT / "scripts" / "04_build_address_grid.py"))
surface, places, ordinal, block, divide = (g[k] for k in ("surface", "places", "ordinal", "block", "divide"))
KX, KY, LON0, LAT0, STEP, XL, YL = (g[k] for k in ("KX", "KY", "LON0", "LAT0", "STEP", "XL", "YL"))

CACHE = ROOT / "data" / "raw" / "roads.json"
if not CACHE.exists():
    box = f"{LAT0 + YL[0] / KY},{LON0 + XL[0] / KX},{LAT0 + YL[1] / KY},{LON0 + XL[1] / KX}"
    q = f'[out:json][timeout:180];way[highway~"^(primary|secondary|tertiary|unclassified|residential|living_street)$"]({box});out tags geom;'
    req = urllib.request.Request("https://overpass-api.de/api/interpreter", urllib.parse.urlencode({"data": q}).encode(),
                                 {"User-Agent": "address-gradient-map/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        CACHE.write_bytes(r.read())
ways = json.loads(CACHE.read_text(encoding="utf-8"))["elements"]

# per town: one surface of north-south house numbers, one of east-west
surfaces = [[(v, name in divide) for name, p in places.items() if p[o] for v in [surface(np.vstack(p[o]))] if v]
            for o in (0, 1)]


def sample(path, step=0.04):
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.hypot(*(b - a)) / step))
        out.extend(a + (b - a) * t for t in np.arange(1, n + 1) / n)
    return np.array(out)


def along_contour(v, p, t):
    """Street number at p if the road there runs within 30 degrees of the contour, else None."""
    i, j = int(round(p[0] / STEP)), int(round(p[1] / STEP))
    if (i, j) not in v:
        return None
    grad = []
    for di, dj in ((2, 0), (0, 2)):
        hi, lo = v.get((i + di, j + dj)), v.get((i - di, j - dj))
        here = v[(i, j)]
        if hi is None and lo is None:
            return None
        grad.append(((hi if hi is not None else here) - (lo if lo is not None else here))
                    / (STEP * 2 * ((hi is not None) + (lo is not None))))
    size = np.hypot(*grad)
    if not 150 < size < 2500 or abs(np.dot(t, grad)) / size > 0.5:
        return None
    return v[(i, j)] / 100


def rename(s, tan, old, o):
    """Append the runs of this road that follow the o-contour (0: numbered street, 1: block)."""
    # use the town whose addresses cover most of this road
    best, signed = max(surfaces[o], key=lambda v: sum((int(round(p[0] / STEP)), int(round(p[1] / STEP))) in v[0] for p in s[::3]))
    vals = [along_contour(best, p, t) for p, t in zip(s, tan)]
    run = []
    for p, val in list(zip(s, vals)) + [(None, None)]:
        if val is not None and (not run or abs(val - np.median([r[1] for r in run])) < 1):
            run.append((p, val))
            continue
        if len(run) >= 3:  # at least ~80 m
            k = int(round(float(np.median([r[1] for r in run]))))
            if k >= 1 or o == 1:
                roads.append({"k": k, "a": o, "name": block(k, signed) if o else f"{ordinal(k)} St", "old": old,
                              "path": [[round(float(LON0 + q[0] / KX), 5), round(float(LAT0 + q[1] / KY), 5)] for q, _ in run]})
                head = old.split()
                digits = "".join(c for c in old if c.isdigit())
                if not o and digits and head[-1] == "Street" and np.hypot(*run[0][0]) < 5:
                    check.append(k - int(digits))
        run = [(p, val)] if val is not None else []


roads, check = [], []
for w in ways:
    pts = np.array([((n["lon"] - LON0) * KX, (n["lat"] - LAT0) * KY) for n in w.get("geometry", [])])
    if len(pts) < 2:
        continue
    s = sample(pts)
    if len(s) < 3:
        continue
    tan = np.gradient(s, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-9)[:, None]
    old = w.get("tags", {}).get("name", "unnamed road")
    for o in (0, 1):
        rename(s, tan, old, o)
d = np.array(check)
print(f"{len(ways)} ways -> {len(roads)} renamed pieces")
if len(d):
    print(f"existing numbered streets within 5 km: exact {np.mean(d == 0):.0%}, within 1 {np.mean(abs(d) <= 1):.0%}, n={len(d)}")
(ROOT / "docs" / "roads.js").write_text("window.ROADS=" + json.dumps(roads, separators=(",", ":")), encoding="utf-8")
