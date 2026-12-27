"""Carry north-south grid lines across the Ohio River -> docs/bridges.js

Pairs the river-side ends of "block" roads on the two banks and joins them with a smooth curve.
River centreline: OpenStreetMap via Overpass (cached in data/raw/river.json).
"""
import json, urllib.parse, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAT0, LON0 = 39.1018, -84.5125
K = np.array([111.32 * np.cos(np.radians(LAT0)), 110.95])
ORIGIN = np.array([LON0, LAT0])

CACHE = ROOT / "data" / "raw" / "river.json"
if not CACHE.exists():
    q = '[out:json][timeout:120];way[waterway=river][name="Ohio River"](38.95,-84.75,39.20,-84.25);out geom;'
    req = urllib.request.Request("https://overpass-api.de/api/interpreter", urllib.parse.urlencode({"data": q}).encode(),
                                 {"User-Agent": "address-gradient-map/1.0"})
    with urllib.request.urlopen(req, timeout=200) as r:
        CACHE.write_bytes(r.read())

# chain the ways end to end, then resample every 50 m
parts = [[(n["lon"], n["lat"]) for n in w["geometry"]] for w in json.loads(CACHE.read_text(encoding="utf-8"))["elements"]]
chain = parts.pop()
while parts:
    for i, p in enumerate(parts):
        if p[0] == chain[-1]:
            chain += parts.pop(i)[1:]
            break
        if p[-1] == chain[0]:
            chain = parts.pop(i)[:-1] + chain
            break
    else:
        break
chain = (np.array(chain) - ORIGIN) * K
if chain[0, 0] > chain[-1, 0]:
    chain = chain[::-1]  # west to east, so "left of travel" is the Ohio bank
dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))]
s = np.arange(0, dist[-1], 0.05)
river = np.c_[np.interp(s, dist, chain[:, 0]), np.interp(s, dist, chain[:, 1])]
tan = np.gradient(river, axis=0)
tan = np.array([tan[max(0, i - 8):i + 9].mean(0) for i in range(len(tan))])
tan /= np.linalg.norm(tan, axis=1)[:, None]
normal = np.c_[-tan[:, 1], tan[:, 0]]  # points to Ohio

roads = json.loads((ROOT / "docs" / "roads.js").read_text(encoding="utf-8").removeprefix("window.ROADS="))
banks = ([], [])  # (along-river km, distance, point, normal, name) for Kentucky, Ohio
for r in roads:
    if r["a"] != 1:
        continue
    path = (np.array(r["path"]) - ORIGIN) * K
    for p, q in ((path[0], path[-1]), (path[-1], path[0])):
        i = int(np.argmin(((river - p) ** 2).sum(1)))
        d = float(np.dot(p - river[i], normal[i]))
        heading = (p - q) / max(np.linalg.norm(p - q), 1e-9)
        # near the water, and the road points toward it
        if 0.1 < abs(d) < 0.8 and np.dot(heading, -np.sign(d) * normal[i]) > 0.7:
            banks[d > 0].append((s[i], abs(d), p, normal[i], r["name"]))

# one end per 150 m of bank (closest to the water), then nearest pairs first
ends = []
for bank in banks:
    best = {}
    for e in sorted(bank, key=lambda e: e[1]):
        if all(abs(e[0] - k) > 0.15 for k in best):
            best[e[0]] = e
    ends.append(list(best.values()))
pairs = sorted((abs(a[0] - b[0]), i, j) for i, a in enumerate(ends[0]) for j, b in enumerate(ends[1]) if abs(a[0] - b[0]) < 0.3)
used, out = (set(), set()), []
for _, i, j in pairs:
    if i in used[0] or j in used[1]:
        continue
    a, b = ends[0][i], ends[1][j]
    span = b[2] - a[2]
    length = np.linalg.norm(span)
    # short, and roughly straight across the water at both ends
    if length > 1.1 or min(np.dot(span, a[3]), np.dot(span, b[3])) < 0.85 * length:
        continue
    used[0].add(i), used[1].add(j)
    reach = np.linalg.norm(b[2] - a[2]) / 3
    c1, c2 = a[2] + a[3] * reach, b[2] - b[3] * reach
    t = np.linspace(0, 1, 24)[:, None]
    curve = (1 - t) ** 3 * a[2] + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * b[2]
    out.append({"name": f"{a[4]} (Ky.) to {b[4]} (Ohio)", "path": np.round(curve / K + ORIGIN, 5).tolist()})
print(f"{len(ends[0])} Kentucky ends, {len(ends[1])} Ohio ends, {len(out)} bridges")
(ROOT / "docs" / "bridges.js").write_text("window.BRIDGES=" + json.dumps(out, separators=(",", ":")), encoding="utf-8")
