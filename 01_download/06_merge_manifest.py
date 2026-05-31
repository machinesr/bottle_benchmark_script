"""
Stage 1 — Merge all per-source manifests into a single manifest.csv
Deduplicates by SHA-256 (byte-identical files across sources).

Usage:
    conda activate bottle-data
    python scripts/01_download/06_merge_manifest.py

Output:
    data/raw/manifest.csv   ← single source of truth for Stage 2+
"""

import csv
import logging
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_CSV = RAW_DIR / "manifest.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
log = logging.getLogger(__name__)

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

SOURCE_MANIFESTS = [
    "manifest_objaverse.csv",
    "manifest_abo.csv",
    "manifest_gso.csv",
    "manifest_sketchfab.csv",
    "manifest_thingiverse.csv",
]


def main():
    log.info("=== Stage 1 — Merging manifests ===")

    all_rows: list[dict] = []
    for fname in SOURCE_MANIFESTS:
        fpath = RAW_DIR / fname
        if not fpath.exists():
            log.warning(f"Not found (skipping): {fname}")
            continue
        with open(fpath, newline="") as f:
            rows = list(csv.DictReader(f))
        log.info(f"  {fname}: {len(rows)} rows")
        all_rows.extend(rows)

    log.info(f"Total before dedup: {len(all_rows)}")

    seen_sha: dict[str, str] = {}
    seen_uid: set[str] = set()
    deduped: list[dict] = []
    dup_count = 0

    for row in all_rows:
        sha = row.get("sha256", "")
        uid = row.get("uid", "")

        if uid in seen_uid:
            dup_count += 1
            continue

        if sha and sha in seen_sha:
            log.debug(f"SHA dup: {uid} matches {seen_sha[sha]}")
            dup_count += 1
            continue

        deduped.append(row)
        seen_uid.add(uid)
        if sha:
            seen_sha[sha] = uid

    log.info(f"Duplicates removed: {dup_count}")
    log.info(f"Final manifest size: {len(deduped)}")

    source_counts: dict[str, int] = defaultdict(int)
    for row in deduped:
        source_counts[row.get("source", "unknown")] += 1
    for src, cnt in sorted(source_counts.items()):
        log.info(f"  {src:20s}: {cnt}")

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(deduped)

    log.info(f"Written to {OUT_CSV}")
    log.info("Stage 1 complete. Move to Stage 2: format standardization.")


if __name__ == "__main__":
    main()
