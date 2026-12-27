"""Rename real cross streets by the house numbers around them -> docs/roads.js

A road gets "Nth St" where it runs along the contour of north-south house numbers ~N00, and
"N00 E/W block" where it runs along the contour of east-west house numbers.
Road shapes: OpenStreetMap via Overpass (cached in data/raw/roads.json).
"""
import json, re, runpy, urllib.parse, urllib.request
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


def chains(ways):
    """Join OSM ways of one street end to end (straightest continuation), so names don't restart per block."""
    by = {}
    for n, w in enumerate(ways):
        pts = [(q["lon"], q["lat"]) for q in w.get("geometry", [])]
        if len(pts) > 1:
            by.setdefault(w.get("tags", {}).get("name") or f"unnamed road #{n}", []).append(pts)
    heading = lambda a, b: np.subtract(b, a) / max(np.linalg.norm(np.subtract(b, a)), 1e-12)
    for name, parts in by.items():
        ends = {}
        for i, part in enumerate(parts):
            for q in (part[0], part[-1]):
                ends.setdefault(q, []).append(i)
        used = set()
        for i in sorted(range(len(parts)), key=lambda i: -len(parts[i])):
            if i in used:
                continue
            used.add(i)
            path = list(parts[i])
            for _ in range(2):
                while True:
                    options = [(np.dot(heading(path[-2], path[-1]), heading(c[0], c[1])), j, c)
                               for j in ends.get(path[-1], []) if j not in used
                               for c in [parts[j] if parts[j][0] == path[-1] else parts[j][::-1]]]
                    if not options:
                        break
                    turn, j, c = max(options)
                    if turn < 0:
                        break
                    used.add(j)
                    path += c[1:]
                path.reverse()
            yield name.split(" #")[0], np.array([((x - LON0) * KX, (y - LAT0) * KY) for x, y in path])


def runs(vals, gap=10):
    """Index ranges with one street number. Gaps up to ~400 m (curves, jogs) are bridged."""
    out = []
    for i, v in enumerate(vals):
        if v is None:
            continue
        last = out[-1] if out else None
        if last and i - last[1] <= gap and abs(v - np.median(last[2])) < 1.5:
            last[1] = i
            last[2].append(v)
        else:
            out.append([i, i, [v]])
    return [(i, j, float(np.median(v))) for i, j, v in out if len(v) >= 3]


lonlat = lambda pts: [[round(float(LON0 + q[0] / KX), 5), round(float(LAT0 + q[1] / KY), 5)] for q in pts]
MAJOR = ["Erie Avenue", "Observatory Avenue", "Wasson Road", "Dana Avenue", "William Howard Taft Road", "McMillan Street",
         "Martin Luther King Drive", "Ludlow Avenue", "Hopple Street", "Linwood Avenue", "Montgomery Road", "Smith Road",
         "Glenway Avenue", "Warsaw Avenue"]
SKIP = {("Observatory Avenue", 14)}  # an East Hyde Park pocket that counts on its own


def bare(name):
    return re.sub(r"^(East|West|North|South) | (East|West)$", "", name).replace(" Jr ", " ").replace(" Junior ", " ")


def callout(name, s, found):
    """One continuous highlight per stretch of a major street, from its first to last numbered part."""
    found = [(i, j, int(round(k))) for i, j, k in found if int(round(k)) >= 1 and (name, int(round(k))) not in SKIP]
    groups = []
    for r in found:
        if groups and r[0] - groups[-1][-1][1] <= 30:  # 1.2 km
            groups[-1].append(r)
        else:
            groups.append([r])
    for g in groups:
        length = {}
        for i, j, k in g:
            length[k] = length.get(k, 0) + j - i
        total = sum(length.values())
        pts = s[g[0][0]:g[-1][1] + 1]
        if total < 7 or pts[0][1] < -0.4:  # under ~280 m, or across the river
            continue
        ks = sorted(k for k, n in length.items() if n >= 0.2 * total)
        majors.append({"name": name, "ks": ks, "n": total, "path": lonlat(pts)})


roads, check, majors = [], [], []
for old, pts in chains(ways):
    s = sample(pts)
    if len(s) < 3:
        continue
    tan = np.gradient(s, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-9)[:, None]
    for o in (0, 1):
        # use the town whose addresses cover most of this road
        best, signed = max(surfaces[o], key=lambda v: sum((int(round(p[0] / STEP)), int(round(p[1] / STEP))) in v[0] for p in s[::3]))
        found = runs([along_contour(best, p, t) for p, t in zip(s, tan)])
        for i, j, val in found:
            k = int(round(val))
            if (k >= 1 or o == 1) and not (o == 0 and (bare(old), k) in SKIP):
                roads.append({"k": k, "a": o, "name": block(k, signed) if o else f"{ordinal(k)} St", "old": old, "path": lonlat(s[i:j + 1])})
                digits = "".join(c for c in old if c.isdigit())
                if not o and digits and old.endswith("Street") and np.hypot(*s[i]) < 5:
                    check.append(k - int(digits))
        if o == 0 and bare(old) in MAJOR:
            callout(bare(old), s, found)
(ROOT / "docs" / "major.js").write_text("window.MAJORS=" + json.dumps(majors, separators=(",", ":")), encoding="utf-8")
d = np.array(check)
print(f"{len(ways)} ways -> {len(roads)} renamed pieces")
if len(d):
    print(f"existing numbered streets within 5 km: exact {np.mean(d == 0):.0%}, within 1 {np.mean(abs(d) <= 1):.0%}, n={len(d)}")
(ROOT / "docs" / "roads.js").write_text("window.ROADS=" + json.dumps(roads, separators=(",", ":")), encoding="utf-8")
