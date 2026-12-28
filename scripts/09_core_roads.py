"""River-core view -> docs/core.js: bold = geometry of streets actually named that number, thin = links around the river."""
import json, os, re, runpy, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
root = ROOT
src = (root/"scripts/07_core_contours.py").read_text(encoding="utf-8").replace('(ROOT / "docs" / "core.js")', '(ROOT / "data" / "raw" / "loops.js")')
g = {"__file__": str(root/"scripts/07_core_contours.py"), "__name__": "__main__"}
exec(compile(src, "07", "exec"), g)
K, O, CORES, origin, ray, radius, hits, J, ordinal = (g[k] for k in "K ORIGIN CORES origin ray radius hits J ordinal".split())
nums = [k for k in sorted(g["paths"]) if k >= 2]
boxes = [((np.array(b[:2]) - O) * K, (np.array(b[2:]) - O) * K) for b, _ in CORES.values()]
inside = lambda p: np.any([np.all((p >= lo) & (p <= hi), axis=1) for lo, hi in boxes], axis=0)
clip = lambda xy: [xy[r] for r in np.split(np.arange(len(xy)), np.flatnonzero(~inside(xy))) for r in [r[inside(xy[r])]] if len(r) > 1]

# 1. streets that really carry the number
named = defaultdict(list)
for w in json.loads((root/"data/raw/roads.json").read_text(encoding="utf-8"))["elements"]:
    m = re.search(r"\b(\d+)(st|nd|rd|th) (Street|Avenue)\b", w.get("tags", {}).get("name", ""), re.I)
    if m and "geometry" in w:
        named[int(m[1])] += clip((np.array([(n["lon"], n["lat"]) for n in w["geometry"]]) - O) * K)
dense = lambda q: np.vstack([q[:1]] + [a + (b - a) * np.linspace(0, 1, int(np.linalg.norm(b - a) / 0.02) + 2)[1:, None] for a, b in zip(q[:-1], q[1:])])
lines, prev = [], None
for k, base in zip(nums, radius):
    roads = []
    for q in named.get(k, []):
        # keep pieces close to where this number's loop belongs, and running along it rather than across
        d = dense(q)
        rel = d[:, None, :] - (origin + ray * base[:, None])[None]
        if np.median(np.sqrt((rel ** 2).sum(2)).min(1)) < 0.3:
            roads.append(q)
            lines.append({"k": k, "name": ordinal(k), "link": False, "path": np.round(q / K + O, 5).tolist()})
    off = np.full(J, np.nan)
    for j in range(J):
        h = np.concatenate([hits(q, j) for q in roads]) if roads else np.array([])
        h = h[np.abs(h - base[j]) < 0.3]
        if len(h):
            off[j] = h[np.abs(h - base[j]).argmin()] - base[j]
    ok = np.flatnonzero(~np.isnan(off))
    full = np.interp(np.arange(J), ok, off[ok], period=J) if len(ok) else np.zeros(J)
    g7 = np.exp(-0.5 * (np.arange(-6, 7) / 3) ** 2)
    soft = np.convolve(np.r_[full[-6:], full, full[:6]], g7 / g7.sum(), mode="valid")
    r = base + np.where(np.isnan(off), soft, off)
    if prev is not None:
        r = np.where(np.isnan(off), np.maximum(r, prev + 0.03), r)
    prev = r
    loop = origin + ray * r[:, None]
    loop, have = np.vstack([loop, loop[:1]]), np.r_[~np.isnan(off), ~np.isnan(off[:1])]
    # thin links only across the gaps, touching the road on both sides
    gap = ~(have[:-1] & have[1:])
    start = None
    for i, isgap in enumerate(np.r_[gap, False]):
        if isgap and start is None:
            start = i
        elif not isgap and start is not None:
            lines.append({"k": k, "name": ordinal(k), "link": True, "path": np.round(loop[start:i + 1] / K + O, 5).tolist()})
            start = None
    print(k, "streets", len(named.get(k, [])), "used", len(roads))

(ROOT / "docs" / "core.js").write_text("window.CORE=" + json.dumps(lines, separators=(",", ":")), encoding="utf-8")
