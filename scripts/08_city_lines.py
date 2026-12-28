"""Cincinnati-wide numbered lines -> docs/city.js. One smooth field of house number on north-south streets; link=True where no real street runs along the line."""
import json, os, re, runpy, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
g = runpy.run_path("scripts/04_build_address_grid.py")
places, streets, ordinal, KX, KY, LON0, LAT0 = (g[k] for k in "places streets ordinal KX KY LON0 LAT0".split())
K, O = np.array([KX, KY]), np.array([LON0, LAT0])
H = 0.12  # km
pts = []
for rows in places["CINC"][0]:
    for sid in np.unique(rows[:, 3]):
        r = rows[rows[:, 3] == sid]
        if len(r) < 5 or np.ptp(r[:, 2]) < 60:
            continue
        xy = r[:, :2] - r[:, :2].mean(0)
        vec = np.linalg.eigh(np.cov(xy.T))[1][:, 1]
        corr = np.corrcoef(xy @ vec, r[:, 2])[0, 1]
        if abs(corr) > 0.8 and vec[1] * np.sign(corr) > 0.7:
            pts.append(r[:, :3])
STREETS = pts
P = np.vstack(pts)
allp = np.array([np.median(p, axis=0) for (pl, _), d in streets.items() if pl == "CINC" for p in d.values()])
lo = allp.min(0) - 0.6
nx, ny = (np.ceil((allp.max(0) + 0.6 - lo) / H).astype(int) + 1)
# data term: each point shared among its four surrounding nodes
f = (P[:, :2] - lo) / H
i0 = f.astype(int)
t = f - i0
idx = np.stack([(i0[:, 1] + b) * nx + i0[:, 0] + a for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))], 1)
w4 = np.stack([(t[:, 0] if a else 1 - t[:, 0]) * (t[:, 1] if b else 1 - t[:, 1]) for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))], 1)
y = P[:, 2]
LAM, RISE = 6.0, 25.0  # smoothness; least climb per node going north (~200 numbers per km)


def solve(z, rob, steep):
    def A(v):
        V = v.reshape(ny, nx)
        out = np.zeros_like(V)
        for ax in (0, 1):
            M = np.moveaxis(V, ax, 0)
            O_ = np.moveaxis(out, ax, 0)
            d = M[2:] - 2 * M[1:-1] + M[:-2]
            O_[2:] += LAM * d; O_[1:-1] -= 2 * LAM * d; O_[:-2] += LAM * d
        d = V[1:, 1:] - V[1:, :-1] - V[:-1, 1:] + V[:-1, :-1]
        for s, (a, b) in zip((1, -1, -1, 1), ((slice(1, None), slice(1, None)), (slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None)), (slice(None, -1), slice(None, -1)))):
            out[a, b] += 2 * LAM * s * d
        dy = (V[1:] - V[:-1]) * steep
        out[1:] += dy; out[:-1] -= dy
        out = out.ravel() + 1e-6 * v
        fit = (v[idx] * w4).sum(1) * rob
        np.add.at(out, idx.ravel(), (w4 * fit[:, None]).ravel())
        return out
    b = np.zeros(nx * ny)
    np.add.at(b, idx.ravel(), (w4 * (y * rob)[:, None]).ravel())
    push = steep * RISE
    B = b.reshape(ny, nx); B[1:] += push; B[:-1] -= push
    r = b - A(z); p = r.copy(); rr = r @ r
    for _ in range(600):
        Ap = A(p); a = rr / (p @ Ap)
        z = z + a * p; r = r - a * Ap; new = r @ r
        if new < 1e-6 * (b @ b) * 1e-3:
            break
        p = r + new / rr * p; rr = new
    return z


yy = lo[1] + np.arange(ny) * H
z = np.tile((np.polyval(np.polyfit(P[:, 1], y, 1), yy))[:, None], (1, nx)).ravel()
rob, steep = np.ones(len(y)), np.zeros((ny - 1, nx))
# drop pockets that count on their own: streets far off a very smooth city-wide trend
sids = np.concatenate([np.full(len(r), n) for n, r in enumerate(STREETS)])
base, LAM = LAM, 150.0
zz, rb = z.copy(), rob.copy()
for it in range(5):
    zz = solve(zz, rb, steep)
    res = (zz[idx] * w4).sum(1) - y
    rb = np.minimum(1, 200 / np.maximum(np.abs(res), 1)) ** 2
LAM = base
bad = [n for n in np.unique(sids) if abs(np.median(res[sids == n])) > 600]
keep = ~np.isin(sids, bad)
print(len(bad), "streets dropped of", len(np.unique(sids)))
P, idx, w4, y, rob = P[keep], idx[keep], w4[keep], y[keep], rob[keep]
z = zz
for it in range(8):
    z = solve(z, rob, steep)
    res = np.abs((z[idx] * w4).sum(1) - y)
    rob = np.minimum(1, 150 / np.maximum(res, 1))
    Z = z.reshape(ny, nx)
    steep = np.maximum(steep, np.where(np.diff(Z, axis=0) < RISE * 0.6, 8.0, 0.0))
    print(it, "median miss", int(np.median(res)), "nodes not climbing", int((np.diff(Z, axis=0) <= 0).sum()), flush=True)

# where to draw: near any Cincinnati address; solid where a counting street is close
def near(points, radius):
    m = np.zeros((ny, nx), bool)
    n = int(radius / H) + 1
    ij = np.unique(np.round((points - lo) / H).astype(int), axis=0)
    for a in range(-n, n + 1):
        for b in range(-n, n + 1):
            if np.hypot(a, b) * H <= radius:
                c, d = ij[:, 0] + a, ij[:, 1] + b
                ok = (c >= 0) & (c < nx) & (d >= 0) & (d < ny)
                m[d[ok], c[ok]] = True
    return m


domain, solid = near(allp, 0.35), near(P[:, :2], 0.2)
ENCLAVE = ["NOR", "STBRND", "ELMWPL"]
print("enclaves:", ENCLAVE, "of", sorted(places))
extra = [np.median(p, axis=0) for (pl, _), d in streets.items() if pl in ENCLAVE for p in d.values()]
if extra:
    domain |= near(np.array(extra), 0.35)
def grow(m, n):
    for i in range(n):
        g = m.copy()
        g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
        if i % 2:
            g[1:, 1:] |= m[:-1, :-1]; g[:-1, :-1] |= m[1:, 1:]; g[1:, :-1] |= m[:-1, 1:]; g[:-1, 1:] |= m[1:, :-1]
        m = g
    return m


def fill(m):
    free = np.pad(~m, 1, constant_values=True)
    out = np.zeros_like(free); out[0] = out[-1] = True; out[:, 0] = out[:, -1] = True
    while True:
        g = out.copy()
        g[1:] |= out[:-1]; g[:-1] |= out[1:]; g[:, 1:] |= out[:, :-1]; g[:, :-1] |= out[:, 1:]
        g &= free
        if (g == out).all():
            return ~out[1:-1, 1:-1]
        out = g


PAD = 9  # about 1 km
domain = fill(~grow(~grow(np.pad(domain, PAD), PAD), PAD)[PAD:-PAD, PAD:-PAD] | domain)
roads = json.loads(open("docs/roads.js", encoding="utf-8").read().split("=", 1)[1].rstrip(";\n "))
real = defaultdict(list)
for r in roads:
    if r["a"] != 0:
        continue
    xy = (np.array(r["path"]) - O) * K
    for a, b in zip(xy[:-1], xy[1:]):
        d = np.linalg.norm(b - a)
        if d > 0:
            n = int(d / 0.02) + 1
            real[r["k"]] += [np.r_[a + (b - a) * t, (b - a) / d] for t in np.linspace(0, 1, n)]
real = {k: np.array(v) for k, v in real.items()}


def on_street(q, k):
    xy = lo + q * H
    R = real.get(k)
    if R is None:
        return np.zeros(len(q), bool)
    d = np.gradient(xy, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    return np.array([((((R[:, :2] - p) ** 2).sum(1) < 0.09 ** 2) & (np.abs(R[:, 2:] @ t) > 0.85)).any() for p, t in zip(xy, d)])


roads = json.loads(open("docs/roads.js", encoding="utf-8").read().split("=", 1)[1].rstrip(";\n "))
real = defaultdict(list)
for r in roads:
    if r["a"] != 0:
        continue
    xy = (np.array(r["path"]) - O) * K
    for a, b in zip(xy[:-1], xy[1:]):
        d = np.linalg.norm(b - a)
        if d > 0:
            n = int(d / 0.02) + 1
            real[r["k"]] += [np.r_[a + (b - a) * t, (b - a) / d] for t in np.linspace(0, 1, n)]
real = {k: np.array(v) for k, v in real.items()}


def on_street(q, k):
    xy = lo + q * H
    R = real.get(k)
    if R is None:
        return np.zeros(len(q), bool)
    d = np.gradient(xy, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    return np.array([((((R[:, :2] - p) ** 2).sum(1) < 0.09 ** 2) & (np.abs(R[:, 2:] @ t) > 0.85)).any() for p, t in zip(xy, d)])


Z = z.reshape(ny, nx)
lines = []
for k in range(2, int(Z[domain].max() // 100) + 1):
    L = k * 100
    ss = []
    above = Z >= L
    mixed = (above[:-1, :-1] != above[1:, :-1]) | (above[:-1, :-1] != above[:-1, 1:]) | (above[:-1, :-1] != above[1:, 1:])
    for j, i in zip(*np.nonzero(mixed & domain[:-1, :-1])):
        c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        cut = []
        for e in range(4):
            a, b = sorted((c[e], c[(e + 1) % 4]))
            za, zb = Z[a[1], a[0]], Z[b[1], b[0]]
            if (za < L) != (zb < L):
                s = (L - za) / (zb - za)
                cut.append((round(float(a[0] + s * (b[0] - a[0])), 4), round(float(a[1] + s * (b[1] - a[1])), 4)))
        ss += [(cut[m], cut[m + 1]) for m in range(0, len(cut) - 1, 2)]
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
        if len(q) < 8:
            continue
        for _ in range(2):
            q = np.vstack([q[:1], np.ravel(np.column_stack([.75 * q[:-1] + .25 * q[1:], .25 * q[:-1] + .75 * q[1:]])).reshape(-1, 2), q[-1:]])
        for _ in range(2):
            q = np.insert(q, np.arange(1, len(q)), (q[:-1] + q[1:]) / 2, axis=0)
        have = on_street(q, k)
        start = 0
        for n in range(1, len(q)):
            if n == len(q) - 1 or have[n + 1] != have[start + 1]:
                lines.append({"k": k, "name": ordinal(k), "link": not bool(have[start + 1]),
                              "path": np.round((lo + q[start:n + 1] * H) / K + O, 5).tolist()})
                start = n
for l in lines:  # thin the points to keep the page light
    p = l["path"]
    l["path"] = p[:-1:3] + p[-1:]
Path("docs/city.js").write_text("window.CITY=" + json.dumps(lines, separators=(",", ":")), encoding="utf-8")
