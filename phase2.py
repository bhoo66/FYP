"""Acquire pinned v1 objects atomically and profile their real contents."""
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from src.project import MANIFEST, RAW, ROOT, digest, parse_list, write_json


def acquire(item, folder=RAW):
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / Path(item["path"]).name
    if dest.is_file() and dest.stat().st_size == item["bytes"] and digest(dest) == item["sha256"]:
        return dest
    print(f"Downloading {dest.name} ({item['bytes']:,} bytes)", flush=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as target:
        partial = Path(target.name)
    try:
        with urlopen(Request(item["url"], headers={"User-Agent": "HODDI-research"}), timeout=90) as src, partial.open("wb") as out:
            shutil.copyfileobj(src, out, length=1024 * 1024)
        if partial.stat().st_size != item["bytes"] or digest(partial) != item["sha256"]:
            raise ValueError(f"Size or SHA-256 mismatch for {dest.name}")
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


def main():
    files = {}
    drugs, events = set(), set()
    counts = {}
    for item in MANIFEST["inputs"]:
        path = acquire(item)
        df = pd.read_csv(path, dtype={"report_id": str})
        meta = {"size": item["bytes"], "sha256": digest(path), "shape": list(df.shape),
                "dtypes": df.dtypes.astype(str).to_dict(), "missing": df.isna().sum().to_dict(),
                "duplicate_rows": int(df.duplicated().sum()), "preview": json.loads(df.head().to_json(orient="records"))}
        if path.name in ("neg.csv", "pos.csv"):
            label = 1 if path.name == "pos.csv" else -1
            if not df.hyperedge_label.eq(label).all():
                raise ValueError(f"Unexpected class in {path.name}")
            ids = {s for value in df.DrugBankID for s in parse_list(value)}
            cuis = set(df["SE_above_0.9"].dropna())
            meta.update(unique_drug_tokens=len(ids), unique_events=len(cuis))
            counts[path.stem] = len(df)
            drugs.update(ids)
            events.update(cuis)
        files[path.name] = meta
        print(path.name, df.shape, "duplicate rows", meta["duplicate_rows"])
    report = {"commit": MANIFEST["commit"], "counts": counts, "total_rows": sum(counts.values()),
              "unique_drug_tokens_union": len(drugs), "unique_cuis_union": len(events), "files": files}
    write_json(ROOT / "reports/phase2.json", report)
    print("Class counts:", counts, "union:", len(drugs), "drug tokens,", len(events), "CUIs")


if __name__ == "__main__":
    main()
