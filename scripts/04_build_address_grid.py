"""Street grid implied by house numbers: local fit of house numbers, per municipality (used by 05); writes docs/violators.js

"34th St" runs where north-south streets are numbered ~3400; "3400 E/W" where east-west streets are.
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAT0, LON0 = 39.1018, -84.5125
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.95
STEP, RADIUS = 0.1, 0.35  # km: contour mesh, neighbourhood
XL, YL = (-12, 18), (-12, 17)

# (place, street) -> {number: [positions]}
streets = defaultdict(lambda: defaultdict(list))
for src in ("hamilton", "nky"):
    with open(ROOT / "data" / "raw" / f"{src}.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if src == "hamilton":
                num, street, place = r["Address"], r["StreetName"], r["CityCode"]
            else:
                num, place = r["Add_Number"], r["Post_Comm"].removesuffix(" KY")
                street = f'{r["St_PreDir"]} {r["St_Name"]} {r["St_PosTyp"]}'
            if not num.isdigit() or not 0 < int(num) < 100000:
                continue
            x, y = (float(r["lon"]) - LON0) * KX, (float(r["lat"]) - LAT0) * KY
            if XL[0] < x < XL[1] and YL[0] < y < YL[1]:
                streets[(place.strip().upper(), street.strip().upper())][int(num)].append((x, y))

# East/West numbering restarts at a dividing street (Vine, York...). Sign west numbers negative so the
# surface runs smoothly through zero instead of folding back on itself.
def prefix(street):
    return {"E": 1, "EAST": 1, "W": -1, "WEST": -1}.get(street.split()[0], 0)


sides = defaultdict(lambda: ([], []))  # place -> x of (W-prefixed, E-prefixed) addresses
for (place, street), nums in streets.items():
    if prefix(street):
        sides[place][prefix(street) > 0].extend(np.median(p, axis=0)[0] for p in nums.values())
divide = {}
for place, (west, east) in sides.items():
    if len(west) >= 20 and len(east) >= 20:
        w, e = np.sort(west), np.sort(east)
        cand = np.r_[w, e]
        wrong = [len(w) - np.searchsorted(w, c) + np.searchsorted(e, c) for c in cand]
        divide[place] = cand[int(np.argmin(wrong))]

# place -> orientation (0 north-south, 1 east-west) -> rows of x, y, number, street id
places = defaultdict(lambda: [[], []])
names = list(streets)
for sid, ((place, street), nums) in enumerate(streets.items()):
    rows = np.array([[*np.median(p, axis=0), n, sid] for n, p in nums.items()])
    if len(rows) < 5:
        continue
    w, v = np.linalg.eigh(np.cov(rows[:, :2].T))
    if w[1] > 6 * max(w[0], 1e-9):
        o = 0 if abs(v[1, 1]) > abs(v[0, 1]) else 1
        if o == 1 and place in divide:
            side = prefix(street) or np.where(rows[:, 0] > divide[place], 1, -1)
            rows[:, 2] *= side
        places[place][o].append(rows)


def drop_violators():
    """Addresses >3 blocks off same-direction neighbours on other streets, fewer than 10 per street."""
    tagged = []
    for place, groups in places.items():
        for o, g in enumerate(groups):
            if not g:
                continue
            a = np.vstack(g)
            sid = a[:, 3].astype(int)
            bins = defaultdict(list)
            for i, key in enumerate(map(tuple, np.floor(a[:, :2] / .25).astype(int))):
                bins[key].append(i)
            flagged = defaultdict(list)
            for (bx, by), members in bins.items():
                near = np.array([i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for i in bins.get((bx + dx, by + dy), ())])
                for i in members:
                    other = a[near[sid[near] != sid[i]], 2]
                    if len(other) >= 8 and abs(a[i, 2] - np.median(other)) > 300:
                        flagged[sid[i]].append(i)
            bad = [i for f in flagged.values() if len(f) < 10 for i in f]
            for i in bad:
                x, y, n, s = a[i]
                tagged.append([round(float(LON0 + x / KX), 5), round(float(LAT0 + y / KY), 5), int(abs(n)), names[int(s)][1]])
            keep = np.ones(len(a), bool)
            keep[bad] = False
            groups[o] = [a[keep]]
    return tagged


tagged = drop_violators()
print(len(tagged), "rule violators")
(ROOT / "docs" / "violators.js").write_text("window.VIOL=" + json.dumps(tagged, separators=(",", ":")), encoding="utf-8")


def surface(P, radius=RADIUS, reach=0.2):
    """Robust local-linear house number at each mesh node with at least two streets around it."""
    bins = defaultdict(list)
    for i, key in enumerate(map(tuple, np.floor(P[:, :2] / radius).astype(int))):
        bins[key].append(i)
    m = int(reach / STEP) if reach > 0.2 else 1
    cells = set(map(tuple, np.round(P[:, :2] / STEP).astype(int)))
    nodes = {(i + a, j + b) for i, j in cells for a in range(-m, m + 1) for b in range(-m, m + 1)}
    out = {}
    for i, j in nodes:
        p = np.array([i, j]) * STEP
        bi, bj = np.floor(p / radius).astype(int)
        idx = [k for a in (-1, 0, 1) for b in (-1, 0, 1) for k in bins.get((bi + a, bj + b), ())]
        if len(idx) < 8:
            continue
        Q = P[idx]
        d = Q[:, :2] - p
        r = np.hypot(*d.T)
        near = r < radius
        if near.sum() < 8 or len(set(Q[near, 3])) < 2 or r.min() > reach:
            continue
        d, y, w = d[near], Q[near, 2], (1 - (r[near] / radius) ** 2) ** 2
        A = np.c_[np.ones(len(y)), d]
        ridge = np.diag([0, .05, .05])
        rob = w
        for _ in range(4):
            c = np.linalg.solve(A.T @ (A * rob[:, None]) + ridge * rob.sum() * .1, A.T @ (rob * y))
            res = np.abs(y - A @ c)
            rob = w * np.minimum(1, max(np.median(res), 50) / np.maximum(res, 1))
        out[(i, j)] = c[0]
    return out


def block(k, signed):
    if not k:
        return "0 block"
    return f"{abs(k) * 100} {('E ' if k > 0 else 'W ') if signed else ''}block"


def ordinal(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"
