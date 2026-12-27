"""One NYC-style system on real roads -> docs/nyc.js

Streets (east-west roads) count away from the river; avenues (north-south) count westward from the east edge.
The two number fields come from Cincinnati house numbers (Covington + Newport for Kentucky streets),
forced to increase steadily so there are no restarts. Needs data/raw/roads.json from 05.
"""
import csv, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAT0, LON0 = 39.1018, -84.5125
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.95
TILT = np.radians(11)  # downtown grid, from 03
XG, YG = np.arange(-12, 18.01, .25), np.arange(-12, 17.01, .25)

pts = defaultdict(list)  # place -> (street, number, x, y)
state = {}  # 250 m cell -> [ohio count, kentucky count]
for src in ("hamilton", "nky"):
    with open(ROOT / "data" / "raw" / f"{src}.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if src == "hamilton":
                num, street, place = r["Address"], r["StreetName"], r["CityCode"]
            else:
                num, place = r["Add_Number"], r["Post_Comm"].removesuffix(" KY")
                street = f'{r["St_PreDir"]} {r["St_Name"]} {r["St_PosTyp"]}'
            x, y = (float(r["lon"]) - LON0) * KX, (float(r["lat"]) - LAT0) * KY
            state.setdefault((int(x // .25), int(y // .25)), [0, 0])[src == "nky"] += 1
            if num.isdigit() and 0 < int(num) < 100000:
                pts[place].append((street, int(num), x, y))


def split_by_axis(rows):
    """(north-south street points, east-west street points) as x, y, number arrays."""
    by = defaultdict(list)
    for s, n, x, y in rows:
        by[s].append((x, y, n))
    out = [[], []]
    for g in by.values():
        a = np.array(g)
        if len(a) >= 5:
            w, v = np.linalg.eigh(np.cov(a[:, :2].T))
            if w[1] > 6 * max(w[0], 1e-9):
                out[0 if abs(v[1, 1]) > abs(v[0, 1]) else 1].append(a)
    return [np.vstack(o) for o in out]


def pav(v, w):
    """Weighted isotonic (non-decreasing) regression."""
    st = []
    for a, b in zip(v, w):
        st.append([a, b, 1])
        while len(st) > 1 and st[-2][0] > st[-1][0]:
            a2, b2, n2 = st.pop()
            a1, b1, n1 = st.pop()
            st.append([(a1 * b1 + a2 * b2) / (b1 + b2), b1 + b2, n1 + n2])
    return np.concatenate([[a] * n for a, _, n in st])


def field(along, across, val, grid_along, grid_across):
    """One monotone profile per strip, then smoothed between strips. Rows: across, cols: along."""
    F = np.full((len(grid_across), len(grid_along)), np.nan)
    weight = np.zeros(len(grid_across))
    edges = np.r_[grid_along - .125, grid_along[-1] + .125]
    for i, c in enumerate(grid_across):
        m = np.abs(across - c) < .75
        b = np.digitize(along[m], edges) - 1
        have = [j for j in range(len(grid_along)) if (b == j).sum() >= 4]
        if len(have) < 6:
            continue
        med = np.array([np.median(val[m][b == j]) for j in have])
        n = np.array([(b == j).sum() for j in have], float)
        fit = pav(med, np.sqrt(n))
        a = grid_along[have]
        slope = max(np.polyfit(a, fit, 1, w=np.sqrt(n))[0], 1)
        F[i] = np.interp(grid_along, a, fit)
        F[i] += slope * (np.minimum(grid_along - a[0], 0) + np.maximum(grid_along - a[-1], 0))
        weight[i] = n.sum()
    k = np.exp(-.5 * ((grid_across[:, None] - grid_across[None]) / .4) ** 2) * weight[None]
    # strips without data borrow from the nearest ones
    k += np.exp(-np.abs(grid_across[:, None] - grid_across[None]) / .8) * (weight[None] > 0) * 1e-3
    return (k @ np.nan_to_num(F)) / k.sum(1)[:, None]


cinc_ns, cinc_ew = split_by_axis(pts["CINC"])
ky_ns, _ = split_by_axis(pts["COVINGTON"] + pts["NEWPORT"])
# hundreds of house number
north = field(cinc_ns[:, 1], cinc_ns[:, 0], cinc_ns[:, 2] / 100, YG, XG)          # [x][y]
south = field(-ky_ns[:, 1], ky_ns[:, 0], ky_ns[:, 2] / 100, -YG[::-1], XG)        # [x][-y]
east = field(cinc_ew[:, 0], cinc_ew[:, 1], cinc_ew[:, 2] / 100 * np.sign(cinc_ew[:, 0]), XG, YG)  # [y][x]


def at(F, along_grid, across_grid, along, across):
    cols = np.array([np.interp(along, along_grid, row) for row in F])
    return float(np.interp(across, across_grid, cols))


ways = json.loads((ROOT / "data" / "raw" / "roads.json").read_text(encoding="utf-8"))["elements"]
runs = []  # (old name, is_avenue, is_kentucky, path)
for w in ways:
    p = np.array([((n["lon"] - LON0) * KX, (n["lat"] - LAT0) * KY) for n in w.get("geometry", [])])
    if len(p) < 2:
        continue
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(np.hypot(*(b - a)) / .05))
        out.extend(a + (b - a) * t for t in np.arange(1, n + 1) / n)
    s = np.array(out)
    if len(s) < 3:
        continue
    t = np.gradient(s, axis=0)
    ang = np.arctan2(t[:, 1], t[:, 0]) - TILT
    ave = np.abs(np.sin(ang)) > np.abs(np.cos(ang))
    ave = np.array([ave[max(0, i - 2):i + 3].mean() > .5 for i in range(len(ave))])
    ky = sum(np.subtract(*state.get((int(x // .25), int(y // .25)), [0, 0])[::-1]) for x, y in s) > 0
    old = w.get("tags", {}).get("name", "unnamed road")
    cut = [0, *(np.flatnonzero(np.diff(ave)) + 1), len(s)]
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a >= 3:
            runs.append((old, bool(ave[a]), bool(ky), s[a:b + 1]))


def value(avenue, ky, q):
    x, y = q
    if avenue:
        return at(east, XG, YG, x, y) / 2  # one avenue per 200 house numbers (~300 m)
    if ky:
        return at(south, -YG[::-1], XG, -y, x)
    return at(north, YG, XG, y, x)


vals = np.array([value(a, k, p[len(p) // 2]) for _, a, k, p in runs])
east_edge = int(np.ceil(max(v for v, r in zip(vals, runs) if r[1]))) + 1
num = np.array([east_edge - v if r[1] else max(v, 1) for v, r in zip(vals, runs)])

# A named road keeps one number as long as its pieces roughly agree
groups = defaultdict(list)
for i, (old, a, k, p) in enumerate(runs):
    if old != "unnamed road":
        groups[(old, a, k, tuple((p[0] // 3).astype(int)))].append(i)
for g in groups.values():
    if np.ptp(num[g]) <= 3:
        num[g] = np.median(num[g])


def ordinal(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


roads, check = [], []
for (old, a, ky, p), v in zip(runs, num):
    k = max(1, int(round(v if a else v + .3)))  # 4th St sits where numbers read ~370
    name = f"{ordinal(k)} Ave" if a else f"{'S ' if ky else ''}{ordinal(k)} St"
    roads.append({"k": k, "a": int(a), "name": name, "old": old,
                  "path": [[round(float(LON0 + x / KX), 5), round(float(LAT0 + y / KY), 5)] for x, y in p]})
    m = re.match(r"(?:East |West )?(\d+)(?:st|nd|rd|th) Street$", old)
    if m and not a and np.hypot(*p[0]) < 5:
        check.append(k - int(m[1]))
d = np.array(check)
print(f"{len(roads)} pieces; avenues 1..{max(r['k'] for r in roads if r['a'])}, streets ..{max(r['k'] for r in roads if not r['a'])}")
print(f"real numbered streets within 5 km: exact {np.mean(d == 0):.0%}, within 1 {np.mean(abs(d) <= 1):.0%}, n={len(d)}")
(ROOT / "docs" / "nyc.js").write_text("window.NYC=" + json.dumps(roads, separators=(",", ":")), encoding="utf-8")
