"""Download address points: Hamilton Co. (CAGIS/ECC CAD) and Kenton/Campbell/Boone (KY 911) -> data/raw/*.csv"""
import csv, json, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCES = {
    "hamilton": (
        "https://services.arcgis.com/JyZag7oO4NteHGiq/arcgis/rest/services/Addresses_Points/FeatureServer/0/query",
        "CountyCode='HAM'", ["Address", "StreetName", "CityCode"], 2000),
    "nky": (
        "https://kygisserver.ky.gov/arcgis/rest/services/WGS84WM_Services/Ky_911_Site_Structure_Address_Points_WGS84WM/MapServer/0/query",
        "County LIKE '%KENTON%' OR County LIKE '%CAMPBELL%' OR County LIKE '%BOONE%'",
        ["Add_Number", "St_PreDir", "St_Name", "St_PosTyp", "Post_Comm"], 2000),
}


def get(url, params):
    body = urllib.parse.urlencode(params | {"f": "json"}).encode()
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, body, timeout=120) as r:
                d = json.load(r)
            if "error" not in d:
                return d
            raise RuntimeError(d["error"])
        except Exception:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))


RAW.mkdir(parents=True, exist_ok=True)
for name, (url, where, fields, size) in SOURCES.items():
    ids = sorted(get(url, {"where": where, "returnIdsOnly": "true"})["objectIds"])

    def page(i):
        chunk = ids[i:i + size]
        d = get(url, {"objectIds": ",".join(map(str, chunk)), "outFields": ",".join(fields), "outSR": 4326})
        assert len(d["features"]) == len(chunk), "truncated page"
        return [[f["geometry"]["x"], f["geometry"]["y"]] + [f["attributes"][k] for k in fields]
                for f in d["features"] if f.get("geometry")]

    with ThreadPoolExecutor(6) as ex:
        rows = [r for p in ex.map(page, range(0, len(ids), size)) for r in p]
    with open(RAW / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["lon", "lat"] + fields)
        w.writerows(rows)
    print(name, len(ids), "ids,", len(rows), "rows")
