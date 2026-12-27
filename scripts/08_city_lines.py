"""City-wide numbered-street iso-lines, outside the river loops -> docs/city.js (run after 07_core_contours.py)."""
import json, runpy
from collections import defaultdict
from pathlib import Path
import numpy as np

g = runpy.run_path("scripts/04_build_address_grid.py")
places, surface, ordinal, KX, KY, LON0, LAT0, STEP = (g[k] for k in "places surface ordinal KX KY LON0 LAT0 STEP".split())
K, O = np.array([KX, KY]), np.array([LON0, LAT0])
river = np.vstack([np.array([(n["lon"], n["lat"]) for n in w["geometry"]]) for w in json.load(open("data/raw/river.json", encoding="utf-8"))["elements"]])
lines = []
for place, (ns, _) in places.items():
    use = []
    for rows in ns:
        for sid in np.unique(rows[:, 3]):
            r = rows[rows[:, 3] == sid]
            if len(r) < 5 or np.ptp(r[:, 2]) < 60:
                continue
            xy = r[:, :2] - r[:, :2].mean(0)
            vec = np.linalg.eigh(np.cov(xy.T))[1][:, 1]
            corr = np.corrcoef(xy @ vec, r[:, 2])[0, 1]
            rising = vec * np.sign(corr)
            ll = r[:, :2].mean(0) / K + O
            near = river[np.abs(river[:, 0] - ll[0]) < 0.01]
            bank = np.median(near[:, 1]) if len(near) else 39.09
            up = 1 if ll[1] > bank else -1   # numbers climb away from the river
            if abs(corr) > 0.8 and rising[1] * up > 0.7:
                use.append(r)
    if len(use) < 3:
        continue
    v = surface(np.vstack(use), radius=0.4)
    pts = np.vstack(use)[:, :2]
    segs = defaultdict(list)
    for i, j in v:
        c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        if not all(n in v for n in c):
            continue
        z = [v[n] for n in c]
        if max(z) - min(z) > 500:
            continue
        for k in range(max(2, int(np.ceil(min(z) / 100))), int(max(z) // 100) + 1):
            cut = []
            for e in range(4):
                a, b, za, zb = c[e], c[(e + 1) % 4], z[e], z[(e + 1) % 4]
                if (za < k * 100) != (zb < k * 100):
                    if a > b:
                        a, b, za, zb = b, a, zb, za
                    t = (k * 100 - za) / (zb - za)
                    cut.append((round((a[0] + t * (b[0] - a[0])) * STEP, 4), round((a[1] + t * (b[1] - a[1])) * STEP, 4)))
            segs[k] += [(cut[m], cut[m + 1]) for m in range(0, len(cut) - 1, 2)]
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
                while (n := next((x for x in ends[path[-1]] if x not in used), None)) is not None:
                    used.add(n)
                    path.append(ss[n][1] if ss[n][0] == path[-1] else ss[n][0])
                path.reverse()
            q = np.array(path)
            if np.linalg.norm(np.diff(q, axis=0), axis=1).sum() < 0.4:
                continue
            for _ in range(2):
                q = np.vstack([q[:1], np.ravel(np.column_stack([.75 * q[:-1] + .25 * q[1:], .25 * q[:-1] + .75 * q[1:]])).reshape(-1, 2), q[-1:]])
            lines.append({"k": k, "name": ordinal(k), "link": False, "path": np.round(q / K + O, 5).tolist()})

core = json.loads((Path("docs") / "core.js").read_text(encoding="utf-8").split("=", 1)[1])
env = np.vstack([l["path"] for l in core if l["k"] == 15])  # the 15th loop, its pieces in order
solid = np.vstack([l["path"] for l in core if not l["link"]]) * K


def inside(p):
    a, b = env, np.roll(env, -1, axis=0)
    cross = (a[None, :, 1] > p[:, 1, None]) != (b[None, :, 1] > p[:, 1, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        x = a[:, 0] + (p[:, 1, None] - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
    return (cross & (p[:, 0, None] < x)).sum(1) % 2 == 1


out = []
for l in lines:
    q = np.array(l["path"])
    near = np.array([np.sqrt(((solid - c) ** 2).sum(1)).min() < 0.15 for c in q * K])
    keep = ~(inside(q) | near)
    for run in np.split(np.arange(len(q)), np.flatnonzero(~keep)):
        r = q[run[keep[run]]]
        if len(r) > 1 and np.linalg.norm(np.diff(r * K, axis=0), axis=1).sum() >= 0.3:
            out.append({"k": l["k"], "name": l["name"], "path": r.tolist()})
print(len(out), "lines outside the loops")
Path("docs/city.js").write_text("window.CITY=" + json.dumps(out, separators=(",", ":")), encoding="utf-8")
