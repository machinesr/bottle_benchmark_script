"""
Stage 1 — ABO (Amazon Berkeley Objects) download  [v7 — permissive bottle filter]

Goal: every ABO 3D model that is a bottle. The prior version's EXCLUDE_KEYWORDS
list (cap, lid, case, holder, ...) silently dropped real bottles whose titles
mention any of those words ("water bottle with screw cap", "wine bottle in
gift case"). The exclude list is now minimal and the positive list is
narrowed to truly bottle-shaped items only.

Diagnostics:
  --dry-run   scan listings, log match/reject stats with samples; no downloads
  --limit N   cap downloads (smoke test)

License : CC-BY-NC-4.0 (non-commercial research use)
Usage   : conda activate bottle-data
          python scripts/01_download/02_abo.py --dry-run
          python scripts/01_download/02_abo.py --limit 10
          python scripts/01_download/02_abo.py
"""

import argparse
import csv
import gzip
import hashlib
import json
import logging
import os
import time
import tarfile
import re
from pathlib import Path
import requests
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
ABO_DIR = ROOT / "data" / "raw" / "abo"
META_DIR = ABO_DIR / "listings" / "metadata"
MANIFEST = ROOT / "data" / "raw" / "manifest_abo.csv"
ABO_DIR.mkdir(parents=True, exist_ok=True)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(ROOT / "data" / "raw" / "abo_download.log"),
    ],
)
log = logging.getLogger(__name__)


S3_BASE = "https://amazon-berkeley-objects.s3.amazonaws.com"


BOTTLE_KEYWORDS = {
    "bottle",
    "flask",
    "canteen",
    "thermos",
    "decanter",
    "carafe",
    "jug",
    "pitcher",
}


EXCLUDE_KEYWORDS = {
    "brush",
    "cleaner",
    "cleaning",
}


BOTTLE_PATTERN = re.compile(r"\b(?:" + "|".join(BOTTLE_KEYWORDS) + r")s?\b", re.IGNORECASE)
EXCLUDE_PATTERN = re.compile(r"\b(?:" + "|".join(EXCLUDE_KEYWORDS) + r")s?\b", re.IGNORECASE)

MANIFEST_COLS = [
    "uid",
    "source",
    "source_id",
    "license",
    "attribution",
    "original_format",
    "file_size_bytes",
    "sha256",
    "download_url",
    "downloaded_at",
    "local_path",
]
TIMEOUT = 60


MODEL_PATH_INDEX: dict[str, str] = {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_product_type(rec) -> str:
    """Concatenated lowercase product_type values. This is the canonical,
    machine-curated category — far more reliable than item_keywords which
    contains marketing fluff (a sofa with 'bottle' in its keywords for
    'entertaining' shouldn't pass).

    Underscores are turned into spaces because ABO uses enum-style values
    like WATER_BOTTLE, and \\b in regex treats `_` as a word character,
    so `\\bbottle\\b` would not match inside `water_bottle`.
    """
    pts = rec.get("product_type") or []
    if not isinstance(pts, list):
        return ""
    values = []
    for pt in pts:
        if isinstance(pt, dict):
            v = pt.get("value")
            if isinstance(v, str):
                values.append(v.lower().replace("_", " "))
        elif isinstance(pt, str):
            values.append(pt.lower().replace("_", " "))
    return " ".join(values)


def get_item_name(rec) -> str:
    """Concatenated lowercase item_name values (for diagnostics, not matching)."""
    names = rec.get("item_name") or []
    if not isinstance(names, list):
        return ""
    out = []
    for n in names:
        if isinstance(n, dict):
            v = n.get("value")
            if isinstance(v, str):
                out.append(v.lower())
        elif isinstance(n, str):
            out.append(n.lower())
    return " | ".join(out)


def classify(rec) -> tuple[str, str]:
    """Return (verdict, evidence). Match requires the bottle keyword to appear
    in the canonical product_type field. Evidence is the matched/triggering word.
    """
    pt = get_product_type(rec)
    bm = BOTTLE_PATTERN.search(pt)
    if not bm:
        return "no_keyword", ""
    em = EXCLUDE_PATTERN.search(pt)
    if em:
        return "excluded", em.group(0)
    return "match", bm.group(0)


def load_model_path_index() -> None:
    """
    Loads 3dmodels/metadata/3dmodels.csv.gz — the authoritative mapping from
    3dmodel_id to the exact relative path under 3dmodels/original/.
    """
    global MODEL_PATH_INDEX
    if MODEL_PATH_INDEX:
        return

    csv_path = ABO_DIR / "3dmodels.csv.gz"
    if not csv_path.exists():
        url = f"{S3_BASE}/3dmodels/metadata/3dmodels.csv.gz"
        log.info(f"Fetching 3D model path index from {url}")
        try:
            r = requests.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            csv_path.write_bytes(r.content)
        except Exception as e:
            log.warning(f"Could not fetch 3dmodels.csv.gz ({e}); fallback only.")
            return

    try:
        with gzip.open(csv_path, "rt", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mid = row.get("3dmodel_id", "").strip()
                path = row.get("path", "").strip()
                if mid and path:
                    MODEL_PATH_INDEX[mid] = path
        log.info(f"Loaded {len(MODEL_PATH_INDEX)} model paths from index.")
    except Exception as e:
        log.warning(f"Could not parse 3dmodels.csv.gz ({e}); fallback only.")


def download_glb(model_id: str, dest: Path) -> str | None:
    urls_to_try: list[str] = []

    rel = MODEL_PATH_INDEX.get(model_id)
    if rel:
        urls_to_try.append(f"{S3_BASE}/3dmodels/original/{rel}")

    last_upper = model_id[-1].upper()
    fallback_url = f"{S3_BASE}/3dmodels/original/{last_upper}/{model_id}.glb"
    if fallback_url not in urls_to_try:
        urls_to_try.append(fallback_url)

    for url in urls_to_try:
        try:
            head = requests.head(url, timeout=10)
            if head.status_code != 200:
                continue

            r = requests.get(url, timeout=TIMEOUT, stream=True)
            r.raise_for_status()

            total = int(r.headers.get("content-length", 0))
            with (
                open(dest, "wb") as f,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name[:40],
                    leave=False,
                ) as bar,
            ):
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)
                    bar.update(len(chunk))

            if dest.stat().st_size < 1000:
                log.warning(f"Suspiciously small file ({dest.stat().st_size}B): {dest.name}")
                dest.unlink()
                return None

            return url

        except Exception as e:
            log.debug(f"Attempt failed for {url}: {e}")
            continue

    log.warning(f"Download failed [{model_id}]")
    dest.unlink(missing_ok=True)
    return None


def fetch_listings() -> bool:
    tar_dest = ABO_DIR / "abo-listings.tar"
    listings_url = f"{S3_BASE}/archives/abo-listings.tar"

    log.info("Downloading ABO metadata listings (~160MB) ...")
    try:
        r = requests.get(listings_url, stream=True, timeout=TIMEOUT)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tar_dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="abo-listings.tar") as bar:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
                bar.update(len(chunk))
    except Exception as e:
        log.error(f"Failed to download listings: {e}")
        if tar_dest.exists():
            tar_dest.unlink()
        return False

    log.info("Extracting abo-listings.tar ...")
    try:
        with tarfile.open(tar_dest) as tar:
            tar.extractall(path=ABO_DIR)
    except Exception as e:
        log.error(f"Failed to extract listings: {e}")
        return False

    if tar_dest.exists():
        tar_dest.unlink()

    log.info("Metadata successfully extracted.")
    return True


def scan_listings() -> list[dict]:
    shards = sorted(META_DIR.glob("listings_*.json.gz"))
    log.info(f"Scanning {len(shards)} shards in {META_DIR}")

    bottles: list[dict] = []
    excluded_samples: list[dict] = []
    total_listings = 0
    total_3d_models = 0
    excluded_count = 0
    no_keyword_count = 0

    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue

                total_listings += 1

                model_id = rec.get("3dmodel_id")
                if not model_id:
                    continue

                total_3d_models += 1

                verdict, evidence = classify(rec)
                pt = get_product_type(rec)
                snippet = (get_item_name(rec) or pt)[:150].replace("\n", " ")

                if verdict == "match":
                    bottles.append(
                        {
                            "3dmodel_id": model_id,
                            "item_id": rec.get("item_id", model_id),
                            "product_type": pt,
                            "matched_text": snippet,
                        }
                    )
                elif verdict == "excluded":
                    excluded_count += 1
                    if len(excluded_samples) < 10:
                        excluded_samples.append(
                            {
                                "3dmodel_id": model_id,
                                "trigger": evidence,
                                "product_type": pt,
                                "matched_text": snippet,
                            }
                        )
                else:
                    no_keyword_count += 1

        log.info(f"  {shard.name}: {len(bottles)} bottles found so far")

    log.info(f"Scanned {total_listings} total listings.")
    log.info(f"Found {total_3d_models} actual 3D models in dataset.")
    log.info(
        f"Filter results: {len(bottles)} matched, "
        f"{excluded_count} rejected by exclude list, "
        f"{no_keyword_count} no bottle keyword."
    )

    if bottles:
        log.info("Sample MATCHES (audit product_type — should all look bottle-shaped):")
        for b in bottles[:10]:
            log.info(f"  {b['3dmodel_id']} [pt={b['product_type']!r}] | {b['matched_text']}...")

    if excluded_samples:
        log.info("Sample REJECTED-BY-EXCLUDE (audit these for false rejects):")
        for b in excluded_samples:
            log.info(
                f"  {b['3dmodel_id']} [trigger={b['trigger']!r}, pt={b['product_type']!r}] | {b['matched_text']}..."
            )

    return bottles


def download_all(bottles: list[dict], limit: int | None = None) -> None:
    existing: set[str] = set()
    if MANIFEST.exists():
        with open(MANIFEST, newline="") as f:
            existing = {row["uid"] for row in csv.DictReader(f)}

    write_header = not MANIFEST.exists()
    ok = skip = fail = 0

    with open(MANIFEST, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        if write_header:
            writer.writeheader()
            f.flush()
            os.fsync(f.fileno())

        for rec in tqdm(bottles, desc="ABO S3 Download"):
            if limit is not None and ok >= limit:
                log.info(f"--limit {limit} reached; stopping.")
                break

            model_id = rec["3dmodel_id"]
            uid = f"abo_{model_id}"

            if uid in existing:
                skip += 1
                continue

            dest = ABO_DIR / f"{model_id}.glb"

            if not dest.exists():
                url = download_glb(model_id, dest)
                if not url:
                    fail += 1
                    continue
            else:
                rel = MODEL_PATH_INDEX.get(model_id)
                if rel:
                    url = f"{S3_BASE}/3dmodels/original/{rel}"
                else:
                    url = f"{S3_BASE}/3dmodels/original/{model_id[-1].upper()}/{model_id}.glb"

            size = dest.stat().st_size
            sha = sha256_file(dest)

            writer.writerow(
                {
                    "uid": uid,
                    "source": "abo",
                    "source_id": model_id,
                    "license": "CC-BY-NC-4.0",
                    "attribution": f"Amazon Berkeley Objects / {model_id}",
                    "original_format": "glb",
                    "file_size_bytes": size,
                    "sha256": sha,
                    "download_url": url,
                    "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "local_path": str(dest),
                }
            )
            f.flush()
            os.fsync(f.fileno())
            ok += 1

    log.info(f"ABO done — Downloaded: {ok}  Failed: {fail}  Already present: {skip}")


def main():
    parser = argparse.ArgumentParser(description="ABO bottle scraper")
    parser.add_argument("--dry-run", action="store_true", help="Scan listings and log filter stats; skip downloads.")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of downloads (smoke test).")
    args = parser.parse_args()

    log.info("=== Stage 1 — ABO download (v7, permissive bottle filter) ===")

    if not META_DIR.exists():
        log.info(f"Listings not found at {META_DIR}. Fetching automatically...")
        if not fetch_listings():
            log.error("Failed to acquire listings metadata. Aborting.")
            return

    bottles = scan_listings()
    if not bottles:
        log.warning("0 matches — No 3D models matched the keywords.")
        return

    if args.dry_run:
        log.info(f"Dry run: would download {len(bottles)} models. Exiting.")
        return

    load_model_path_index()
    download_all(bottles, limit=args.limit)
    log.info("Done.")


if __name__ == "__main__":
    main()
