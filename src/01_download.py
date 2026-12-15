"""Download raw datasets from the data.gov.my open API and archive them untouched."""
import json, urllib.request, csv, pathlib, datetime

RAW = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
BASE = "https://api.data.gov.my/data-catalogue"
IDS = ["cpi_headline", "cpi_core", "cpi_state", "fuelprice", "hh_income_state"]

def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)

manifest = {}
for i in IDS:
    meta = fetch(f"{BASE}?id={i}&limit=1&meta=true")["meta"]
    rows = fetch(f"{BASE}?id={i}&limit=200000")
    keys = list(rows[0].keys())
    with open(RAW / f"{i}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    manifest[i] = {"rows": len(rows), "data_as_of": meta["data_as_of"],
                   "source": meta["data_source"], "frequency": meta["update_frequency"],
                   "downloaded": datetime.date.today().isoformat()}
    print(i, len(rows), meta["data_as_of"])
(RAW / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
