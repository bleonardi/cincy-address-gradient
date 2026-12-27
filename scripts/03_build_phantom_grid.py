"""Extrapolate Cincinnati / Covington / Newport numbered grids beyond where they exist -> docs/grid.js"""
import csv, json, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAT0, LON0 = 39.1018, -84.5125
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.95


def load(src):
    out = []
    with open(ROOT / "data" / "raw" / f"{src}.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if src == "hamilton":
                num, street, place = r["Address"], r["StreetName"], r["CityCode"]
            else:
                num, place = r["Add_Number"], r["Post_Comm"].removesuffix(" KY")
                street = f'{r["St_PreDir"]} {r["St_Name"]} {r["St_PosTyp"]}'
            if num.isdigit() and int(num) > 0:
                out.append((place, street.upper().strip(), int(num),
                            (float(r["lon"]) - LON0) * KX, (float(r["lat"]) - LAT0) * KY))
    return out


ham, nky = load("hamilton"), load("nky")


def fit(A, target):
    """Least squares with two rounds of outlier trimming."""
    keep = np.ones(len(target), bool)
    for _ in range(3):
        c = np.linalg.lstsq(A[keep], target[keep], rcond=None)[0]
        res = np.abs(target - A @ c)
        keep = res < max(3 * np.median(res), 0.05)
    return c, float(np.median(res))


def numbered(rows, place, kmax, xlim):
    """y = a + b*k + m*x from the existing numbered streets near the core."""
    pts = []
    for p, s, _, x, y in rows:
        m = re.search(r"\b(\d+)(ST|ND|RD|TH)\b", s)
        if p == place and m and 2 <= int(m[1]) <= kmax and xlim[0] < x < xlim[1]:
            pts.append((int(m[1]), x, y))
    k, x, y = np.array(pts).T
    # Tilt from the run of each street itself (demeaned by number), then spacing from the offsets.
    # Fitting both at once confounds them where higher numbers also sit farther east.
    ks = np.unique(k)
    dx, dy = x.copy(), y.copy()
    for v in ks:
        dx[k == v] -= x[k == v].mean()
        dy[k == v] -= np.median(y[k == v])
    m = fit(np.c_[dx, np.ones_like(dx)], dy)[0][0]
    ab, err = fit(np.c_[np.ones_like(k), k], y - m * x)
    c = np.array([ab[0], ab[1], m])
    print(f"{place}: {len(k)} pts, {c[1]*1000:.0f} m per street, tilt {np.degrees(np.arctan(c[2])):.0f} deg, median err {err*1000:.0f} m")
    return c


# Cincinnati east-west position -> address number, from downtown "E ..." streets
pts = np.array([(n, x, y) for p, s, n, x, y in ham
                if p == "CINC" and re.match(r"E \d+(ST|ND|RD|TH)\b|\d+(ST|ND|RD|TH) \w+ E\b", s) and -.5 < x < 1.5 and y < 1.3])
n, x, y = pts.T
ew, err = fit(np.c_[np.ones_like(n), n / 100, y], x)  # x = a + b*hundred + m*y
print(f"east addresses: {len(n)} pts, {ew[1]*1000:.0f} m per hundred, median err {err*1000:.0f} m")

CITIES = {  # numbered-street fit, side of river, x window, y window, numbers to draw
    "Cincinnati": (numbered(ham, "CINC", 15, (-1.5, 1.5)), ham, (-1, 16), (-1, 14), range(2, 121)),
    "Covington": (numbered(nky, "COVINGTON", 26, (-2, 2)), nky, (-7, 2), (-14, -.8), range(2, 101)),
    "Newport": (numbered(nky, "NEWPORT", 12, (.8, 3)), nky, (.8, 9), (-12, 0), range(2, 81)),
}


def ordinal(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def clip(t, x, y, cells, xl, yl):
    """Keep runs of the sampled line that sit near real addresses on this side of the river."""
    run = []
    for a, b in zip(x, y):
        if xl[0] <= a <= xl[1] and yl[0] <= b <= yl[1] and (int(a // .25), int(b // .25)) in cells:
            run.append([round(float(LON0 + a / KX), 5), round(float(LAT0 + b / KY), 5)])
        else:
            if len(run) > 3:
                yield run
            run = []
    if len(run) > 3:
        yield run


grid = {}
for city, (c, side, xl, yl, ks) in CITIES.items():
    cells = {(int(r[3] // .25), int(r[4] // .25)) for r in side}
    lines = []
    t = np.arange(xl[0], xl[1], .1)
    for k in ks:
        for path in clip(t, t, c[0] + c[1] * k + c[2] * t, cells, xl, yl):
            lines.append({"k": k, "name": f"{ordinal(k)} St", "path": path})
    if city == "Cincinnati":
        t = np.arange(yl[0], yl[1], .1)
        for h in range(1, 121):
            for path in clip(t, ew[0] + ew[1] * h + ew[2] * t, t, cells, xl, yl):
                lines.append({"k": h, "name": f"{h * 100} E", "path": path})
    grid[city] = lines

# How far off is the phantom street number from real house numbers on east-side north-south streets?
c = CITIES["Cincinnati"][0]
by_street = {}
for p, s, n, x, y in ham:
    if p == "CINC" and x > 2:
        by_street.setdefault(s, []).append((x, y, n))
diff = []
for g in by_street.values():
    a = np.array(g)
    if len(a) >= 5 and np.ptp(a[:, 1]) > 2 * np.ptp(a[:, 0]):
        diff.extend(a[:, 2] / 100 - (a[:, 1] - c[0] - c[2] * a[:, 0]) / c[1])
diff = np.array(diff)
print(f"east side N-S streets: house/100 minus phantom street: median {np.median(diff):.1f}, median abs {np.median(np.abs(diff)):.1f}, n={len(diff)}")

(ROOT / "docs" / "grid.js").write_text("window.GRID=" + json.dumps(grid, separators=(",", ":")), encoding="utf-8")
