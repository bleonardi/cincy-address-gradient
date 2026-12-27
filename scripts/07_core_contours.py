"""Numbered-street iso-lines for the river-front urban cores -> docs/core.js

Each line is where the house numbers on the cross avenues read N00, i.e. where "Nth St" runs or would run.
Uses only streets that count away from the numbered streets (or, in towns without any, away from the river).
"""
import json, re, runpy
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
g = runpy.run_path(str(ROOT / "scripts" / "04_build_address_grid.py"))
streets, surface, ordinal, KX, KY, LON0, LAT0, STEP = (g[k] for k in
    ("streets", "surface", "ordinal", "KX", "KY", "LON0", "LAT0", "STEP"))
K, ORIGIN = np.array([KX, KY]), np.array([LON0, LAT0])

# town -> (west, south, east, north), highest street drawn
CORES = {"CINC": ((-84.530, 39.096, -84.500, 39.117), 15), "COVINGTON": ((-84.530, 39.064, -84.495, 39.093), 20),
         "NEWPORT": ((-84.505, 39.074, -84.475, 39.099), 15), "DAYTON": ((-84.482, 39.104, -84.452, 39.122), 11),
         "LUDLOW": ((-84.562, 39.084, -84.532, 39.100), 9)}

# river centreline points (cached by 06_bridge_river.py)
river = np.vstack([(np.array([(n["lon"], n["lat"]) for n in w["geometry"]]) - ORIGIN) * K
                   for w in json.loads((ROOT / "data" / "raw" / "river.json").read_text(encoding="utf-8"))["elements"]])

lines, real = [], []
for town, ((w, s, e, n), top) in CORES.items():
    lo, hi = (np.array([w, s]) - ORIGIN) * K, (np.array([e, n]) - ORIGIN) * K
    inside = lambda p: np.all((p >= lo) & (p <= hi), axis=-1)
    rows_by, numbered = [], []
    for (place, name), nums in streets.items():
        if place != town:
            continue
        rows = np.array([[*np.median(p, axis=0), num, len(rows_by)] for num, p in nums.items()])
        rows = rows[inside(rows[:, :2])]
        if len(rows) < 5:
            continue
        m = re.search(r"\b(\d+)(ST|ND|RD|TH) (ST|STREET|AV|AVE|AVENUE)\b", name)
        if m and int(m[1]) <= top:
            numbered.append((int(m[1]), rows[:, :2].mean(0)))
        else:
            rows_by.append(rows)

    # which way is "up"? toward higher numbered streets, else away from the river
    up = None
    if len(numbered) >= 5:
        A = np.array([[1, *c] for _, c in numbered])
        up = np.linalg.lstsq(A, np.array([k for k, _ in numbered]), rcond=None)[0][1:]
        up = up / np.linalg.norm(up)

    use = []
    for rows in rows_by:
        xy = rows[:, :2] - rows[:, :2].mean(0)
        val, vec = np.linalg.eigh(np.cov(xy.T))
        along = xy @ vec[:, 1]
        corr = np.corrcoef(along, rows[:, 2])[0, 1] if along.std() > 0 else 0
        if not (val[1] > 6 * max(val[0], 1e-9) and abs(corr) > 0.8 and np.ptp(rows[:, 2]) >= 60):
            continue
        rising = vec[:, 1] * np.sign(corr)
        ref = up
        if ref is None:
            c = rows[:, :2].mean(0)
            ref = c - river[np.argmin(((river - c) ** 2).sum(1))]
            ref = ref / np.linalg.norm(ref)
        if rising @ ref > 0.8:  # within about 35 degrees
            use.append(rows)
    if len(use) < 3:
        print(f"{town}: only {len(use)} usable streets, skipped")
        continue
    # drop pockets that count on their own: streets far off the town's overall plane (robust fit)
    pts = np.vstack(use)
    A, y = np.c_[np.ones(len(pts)), pts[:, :2]], pts[:, 2]
    weight = np.ones(len(pts))
    for _ in range(12):
        coef = np.linalg.lstsq(A * weight[:, None], y * weight, rcond=None)[0]
        weight = 1 / np.sqrt(np.maximum(np.abs(y - A @ coef), 50))
    use = [r for r in use if np.median(np.abs(np.c_[np.ones(len(r)), r[:, :2]] @ coef - r[:, 2])) < 250]
    pts = np.vstack(use)
    v = surface(pts, radius=0.3)

    # marching squares at every 100, chained into lines
    segs = defaultdict(list)
    for i, j in v:
        corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        if not all(c in v for c in corners):
            continue
        z = [v[c] for c in corners]
        if max(z) - min(z) > 600:
            continue
        for k in range(max(1, int(np.ceil(min(z) / 100))), min(top, int(max(z) // 100)) + 1):
            cut = []
            for edge in range(4):
                a, b, za, zb = corners[edge], corners[(edge + 1) % 4], z[edge], z[(edge + 1) % 4]
                if (za < k * 100) != (zb < k * 100):
                    if a > b:
                        a, b, za, zb = b, a, zb, za
                    t = (k * 100 - za) / (zb - za)
                    cut.append((round((a[0] + t * (b[0] - a[0])) * STEP, 4), round((a[1] + t * (b[1] - a[1])) * STEP, 4)))
            segs[k] += [(cut[m], cut[m + 1]) for m in range(0, len(cut) - 1, 2)]
    count = 0
    for k, ss in segs.items():
        ends = defaultdict(list)
        for m, (a, b) in enumerate(ss):
            ends[a].append(m), ends[b].append(m)
        used = set()
        for m, (a, b) in enumerate(ss):
            if m in used:
                continue
            used.add(m)
            path = [a, b]
            for _ in range(2):
                while (nxt := next((x for x in ends[path[-1]] if x not in used), None)) is not None:
                    used.add(nxt)
                    path.append(ss[nxt][1] if ss[nxt][0] == path[-1] else ss[nxt][0])
                path.reverse()
            path = np.array(path)
            # stay in the core and close to real addresses
            keep = inside(path) & (np.sqrt(((path[:, None, :] - pts[None, :, :2]) ** 2).sum(2)).min(1) < 0.13)
            for run in np.split(np.arange(len(path)), np.flatnonzero(~keep)):
                q = path[run[keep[run]]]
                if len(q) < 2 or np.linalg.norm(np.diff(q, axis=0), axis=1).sum() < 0.25:
                    continue
                for _ in range(3):  # round off the corners
                    q = np.vstack([q[:1], np.ravel(np.column_stack([0.75 * q[:-1] + 0.25 * q[1:], 0.25 * q[:-1] + 0.75 * q[1:]])).reshape(-1, 2), q[-1:]])
                lines.append({"k": k, "town": town, "name": ordinal(k), "path": np.round(q / K + ORIGIN, 5).tolist()})
                count += 1

    real += [(town, k, c) for k, c in numbered]
    # check against the real numbered streets, which were not used in the fit
    err = []
    for k, c in numbered:
        node = tuple(np.round(c / STEP).astype(int))
        if node in v:
            err.append(v[node] / 100 - k)
    note = f"median error {np.median(err):+.1f}, median abs {np.median(np.abs(err)):.1f} streets (n={len(err)})" if err else "no numbered streets to check"
    print(f"{town}: {len(use)} avenues, {count} lines, {note}")
# Loops: rings around a spine down the middle of the river. Each ring is the one inside it plus a positive
# step, so rings cannot cross. Steps come from the town lines above where they exist.
# (river centreline points, heavily smoothed so the rings do not fold)
mid = (np.array([(-84.522, 39.0912), (-84.510, 39.0930), (-84.498, 39.0980), (-84.486, 39.1105), (-84.475, 39.1192),
                 (-84.466, 39.1208)]) - ORIGIN) * K
along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
pad = 40
step = along[-1] / 89
at = np.arange(-pad, 90 + pad) * step
ends = [(mid[1] - mid[0]) / along[1], (mid[-1] - mid[-2]) / (along[-1] - along[-2])]
dense = np.c_[np.interp(at, along, mid[:, 0]), np.interp(at, along, mid[:, 1])]
dense[at < 0] = mid[0] + ends[0] * at[at < 0, None]
dense[at > along[-1]] = mid[-1] + ends[1] * (at[at > along[-1], None] - along[-1])
bell = np.exp(-0.5 * (np.arange(-pad, pad + 1) / 15) ** 2)
spine = np.column_stack([np.convolve(dense[:, i], bell / bell.sum(), mode="valid") for i in (0, 1)])
tan = np.gradient(spine, axis=0)
tan /= np.linalg.norm(tan, axis=1)[:, None]
left = np.c_[-tan[:, 1], tan[:, 0]]
turn = lambda d, t: np.c_[d[0] * np.cos(t) - d[1] * np.sin(t), d[0] * np.sin(t) + d[1] * np.cos(t)]
cap = np.linspace(0, np.pi, 50)[1:-1]
# clockwise: north bank west to east, round the east end, south bank back, round the west end
origin = np.vstack([spine, np.repeat(spine[-1:], len(cap), 0), spine[::-1], np.repeat(spine[:1], len(cap), 0)])
ray = np.vstack([left, turn(left[-1], -cap), -left[::-1], turn(-left[0], -cap)])
J = len(ray)


def hits(path, j):
    """Distances along ray j at which it crosses a path."""
    a, d = path[:-1] - origin[j], np.diff(path, axis=0)
    den = ray[j, 0] * d[:, 1] - ray[j, 1] * d[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]) / den
        w = (a[:, 0] * ray[j, 1] - a[:, 1] * ray[j, 0]) / den
    return r[(den != 0) & (w >= 0) & (w <= 1) & (r > 0.1) & (r < 3.8)]


def around(values, fallback):
    """Fill the gaps in a ring of values by interpolation, then smooth it."""
    ok = np.flatnonzero(~np.isnan(values))
    full = np.interp(np.arange(J), ok, values[ok], period=J) if len(ok) else np.full(J, fallback)
    g = np.exp(-0.5 * (np.arange(-18, 19) / 7) ** 2)
    return np.convolve(np.r_[full[-18:], full, full[:18]], g / g.sum(), mode="valid")


paths = {k: [(np.array(l["path"]) - ORIGIN) * K for l in lines if l["k"] == k] for k in sorted({l["k"] for l in lines})}
rings, radius, fits = [], None, []
for k in [k for k in paths if k >= 2]:
    seen = np.full(J, np.nan)
    for j in range(J):
        h = np.concatenate([hits(q, j) for q in paths[k]])
        if len(h):
            seen[j] = np.median(h)
    if radius is None:
        r = np.maximum(around(seen, 0.5), 0.25)
    else:
        step = np.clip(seen - radius[-1], 0.05, 0.3)
        r = radius[-1] + around(step, 0.14)
    radius = (radius or []) + [r]
    fits += list(np.abs(r - seen)[~np.isnan(seen)])
    loop = origin + ray * r[:, None]
    loop, have = np.vstack([loop, loop[:1]]), np.r_[~np.isnan(seen), ~np.isnan(seen[:1])]
    start = 0
    for i in range(1, len(loop)):
        if i == len(loop) - 1 or have[i + 1] != have[start + 1]:
            rings.append({"k": k, "name": ordinal(k), "link": not bool(have[start + 1]),
                          "path": np.round(loop[start:i + 1] / K + ORIGIN, 5).tolist()})
            start = i


def crossings(p, q):
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    a, b, c, d = p[:-1, None], p[1:, None], q[None, :-1], q[None, 1:]
    return int(((cross(b - a, c - a) * cross(b - a, d - a) < 0) & (cross(d - c, a - c) * cross(d - c, b - c) < 0)).sum())


closed = [np.vstack([origin + ray * r[:, None], origin[:1] + ray[:1] * r[0]]) for r in radius]
print(f"{len(closed)} loops, crossings between loops: {sum(crossings(p, q) for i, p in enumerate(closed) for q in closed[i + 1:])}")
print(f"loop vs town lines: median {np.median(fits) * 1000:.0f} m")
# check the finished loops against the real numbered streets
def away(c, loop):
    a, d = loop[:-1], np.diff(loop, axis=0)
    t = np.clip(((c - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    return np.linalg.norm(a + d * t[:, None] - c, axis=1).min()


numbers = sorted({r["k"] for r in rings})
miss = defaultdict(list)
for town, k, c in real:
    d = np.array([away(c, q) for q in closed])
    (i, j) = np.argsort(d)[:2]
    est = (numbers[i] * d[j] + numbers[j] * d[i]) / (d[i] + d[j])
    miss[town].append(est - k)
for town, e in miss.items():
    print(f"  loops vs real streets, {town}: median {np.median(e):+.1f}, median abs {np.median(np.abs(e)):.1f} (n={len(e)})")
lines = rings
(ROOT / "docs" / "core.js").write_text("window.CORE=" + json.dumps(lines, separators=(",", ":")), encoding="utf-8")
