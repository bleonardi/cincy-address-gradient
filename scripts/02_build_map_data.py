"""Dedupe addresses, classify street orientation, score gradient fit by distance -> docs/data.js"""
import base64, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAT0, LON0 = 39.1018, -84.5125  # Fountain Square
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.95  # km per degree

# (number, street, place) -> positions; apartments/units collapse to one point
pts = defaultdict(list)
for src in ("hamilton", "nky"):
    with open(ROOT / "data" / "raw" / f"{src}.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if src == "hamilton":
                num, street, place = r["Address"], r["StreetName"], r["CityCode"]
            else:
                num, place = r["Add_Number"], r["Post_Comm"].removesuffix(" KY")
                street = " ".join(r[k] for k in ("St_PreDir", "St_Name", "St_PosTyp") if r[k].strip() not in ("", "None"))
            if not num.isdigit() or not 0 < int(num) < 100000 or not street.strip():
                continue
            pts[(int(num), street.strip().upper(), place.strip().upper())].append((float(r["lon"]), float(r["lat"])))

keys = list(pts)
pos = np.array([np.median(pts[k], axis=0) for k in keys])
num = np.array([k[0] for k in keys])
xy = (pos - [LON0, LAT0]) * [KX, KY]
inb = (np.abs(xy) < 60).all(axis=1)  # drop mis-geocoded strays
keys = [k for k, ok in zip(keys, inb) if ok]
pos, num, xy = pos[inb], num[inb], xy[inb]

names, sid = {}, np.empty(len(keys), dtype=np.int32)
for i, k in enumerate(keys):
    sid[i] = names.setdefault((k[1], k[2]), len(names))

# Street axis by PCA: 0 = north-south, 1 = east-west, 2 = curvy / too short
ori_s = np.full(len(names), 2, dtype=np.uint8)
order = np.argsort(sid, kind="stable")
for g in np.split(order, np.flatnonzero(np.diff(sid[order])) + 1):
    if len(g) < 5:
        continue
    w, v = np.linalg.eigh(np.cov(xy[g].T))
    if w[1] > 6 * max(w[0], 1e-9):
        ori_s[sid[g[0]]] = 0 if abs(v[1, 1]) > abs(v[0, 1]) else 1
ori = ori_s[sid]

# Fit: within 500 m cells, R^2 of number ~ x + y, per orientation
dist = np.hypot(*xy.T)
rings = [(0, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 60)]
cell = np.floor(xy / 0.5).astype(int)
scores = defaultdict(list)
for o in (0, 1):
    cells = defaultdict(list)
    for i in np.flatnonzero(ori == o):
        cells[tuple(cell[i])].append(i)
    for g in cells.values():
        if len(g) < 30 or len(set(sid[g])) < 3:
            continue
        A = np.c_[np.ones(len(g)), xy[g]]
        y = num[g].astype(float)
        res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        if y.var() > 0:
            d = dist[g].mean()
            scores[next(r for r in rings if r[0] <= d < r[1])].append(1 - res.var() / y.var())
table = [{"km": f"{a}-{b}" if b < 60 else f"{a}+", "cells": len(scores[(a, b)]),
          "median_r2": round(float(np.median(scores[(a, b)])), 2) if scores[(a, b)] else None,
          "share_r2_over_0.8": round(float(np.mean(np.array(scores[(a, b)]) > .8)), 2) if scores[(a, b)] else None}
         for a, b in rings]


def b64(a):
    return base64.b64encode(a.tobytes()).decode()


data = {"n": len(keys), "pos": b64(pos.astype("<f4")), "num": b64(num.astype("<i4")),
        "sid": b64(sid.astype("<i4")), "ori": b64(ori),
        "streets": [f"{s}, {p}" for s, p in names], "fit": table}
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "data.js").write_text("window.DATA=" + json.dumps(data, separators=(",", ":")), encoding="utf-8")
print(len(keys), "addresses,", len(names), "streets; NS/EW/other:", np.bincount(ori))
for row in table:
    print(row)
