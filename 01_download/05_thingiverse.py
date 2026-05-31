"""
Stage 1 — Thingiverse / Thingi10K download
Pulls CC-licensed bottle designs from Thingiverse API.

License filter : CC0, CC-BY, CC-BY-SA only
Target         : 500–1000 models

Usage:
    conda activate bottle-data
    python scripts/01_download/05_thingiverse.py

Requires:
    THINGIVERSE_TOKEN in .env  (project root)
    Get a free token at: https://www.thingiverse.com/apps/create

Outputs:
    data/raw/thingiverse/<thing_id>/
    data/raw/manifest_thingiverse.csv
"""

import csv
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

TOKEN = os.getenv("THINGIVERSE_TOKEN", "")
if not TOKEN:
    raise SystemExit(
        "THINGIVERSE_TOKEN not found.\n"
        "Add it to your .env file:\n"
        "  THINGIVERSE_TOKEN=your_token_here\n"
        "Get a token at: https://www.thingiverse.com/apps/create"
    )

RAW_DIR = ROOT / "data" / "raw" / "thingiverse"
MANIFEST = ROOT / "data" / "raw" / "manifest_thingiverse.csv"
STATE = ROOT / "data" / "raw" / "thingiverse_state.json"
RAW_DIR.mkdir(parents=True, exist_ok=True)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(ROOT / "data" / "raw" / "thingiverse_download.log"),
    ],
)
log = logging.getLogger(__name__)


API_BASE = "https://api.thingiverse.com"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}

ALLOWED_LICENSE_KEYWORDS = (
    "attribution",
    "public domain",
    "cc0",
    "gpl",
)
DISALLOWED_LICENSE_KEYWORDS = (
    "noncommercial",
    "non-commercial",
    "non commercial",
    "no derivatives",
    "noderivatives",
    "no-derivatives",
    "all rights reserved",
)

SEARCH_TERMS = [
    "bottle",
    "water bottle",
    "wine bottle",
    "beer bottle",
    "flask",
    "thermos",
    "canteen",
    "spray bottle",
    "perfume bottle",
    "sauce bottle",
    "medicine bottle",
    "decanter",
    "carafe",
    "shaker bottle",
]

MESH_EXTENSIONS = {".stl", ".obj", ".glb", ".gltf", ".3mf", ".ply"}

EXT_PRIORITY = [".obj", ".stl", ".glb", ".gltf", ".3mf", ".ply"]

MAX_PAGES = 500
PER_PAGE = 20
TARGET_TOTAL = 0
TIMEOUT = 60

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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


RATE_MIN_BACKOFF = 30
RATE_MAX_BACKOFF = 300
RATE_MAX_RETRIES = 6


def tv_get(url: str, params: dict = None) -> dict | list | None:
    backoff = RATE_MIN_BACKOFF
    for attempt in range(RATE_MAX_RETRIES):
        try:
            r = requests.get(url, headers=HEADERS, params=params, timeout=TIMEOUT)
            if r.status_code == 429:
                hdr = r.headers.get("Retry-After", "")
                try:
                    hdr_wait = int(hdr) if hdr else 0
                except ValueError:
                    hdr_wait = 0
                wait = max(hdr_wait, backoff)
                log.warning(f"429 on {url} — sleeping {wait}s (attempt {attempt + 1}/{RATE_MAX_RETRIES})")
                time.sleep(wait)
                backoff = min(backoff * 2, RATE_MAX_BACKOFF)
                continue
            if 500 <= r.status_code < 600:
                log.warning(
                    f"{r.status_code} on {url} — sleeping {backoff}s (attempt {attempt + 1}/{RATE_MAX_RETRIES})"
                )
                time.sleep(backoff)
                backoff = min(backoff * 2, RATE_MAX_BACKOFF)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            log.warning(f"GET {url} failed (attempt {attempt + 1}): {e}")
            time.sleep(backoff)
            backoff = min(backoff * 2, RATE_MAX_BACKOFF)
    log.error(f"GET {url} giving up after {RATE_MAX_RETRIES} attempts")
    return None


def license_ok(thing: dict) -> bool:
    lic = (thing.get("license") or "").lower()
    if not lic:
        return False
    if any(bad in lic for bad in DISALLOWED_LICENSE_KEYWORDS):
        return False
    return any(good in lic for good in ALLOWED_LICENSE_KEYWORDS)


def download_file(url: str, dest: Path, desc: str = "") -> bool:
    backoff = RATE_MIN_BACKOFF
    for attempt in range(RATE_MAX_RETRIES):
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
            if r.status_code == 429 or 500 <= r.status_code < 600:
                hdr = r.headers.get("Retry-After", "")
                try:
                    hdr_wait = int(hdr) if hdr else 0
                except ValueError:
                    hdr_wait = 0
                wait = max(hdr_wait, backoff)
                log.warning(
                    f"{r.status_code} on download — sleeping {wait}s (attempt {attempt + 1}/{RATE_MAX_RETRIES})"
                )
                r.close()
                time.sleep(wait)
                backoff = min(backoff * 2, RATE_MAX_BACKOFF)
                continue
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with (
                open(dest, "wb") as f,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=desc[:40],
                    leave=False,
                ) as bar,
            ):
                for chunk in r.iter_content(chunk_size=1 << 16):
                    f.write(chunk)
                    bar.update(len(chunk))
            return True
        except requests.RequestException as e:
            log.warning(f"Download failed [{url}] attempt {attempt + 1}: {e}")
            if dest.exists():
                dest.unlink()
            time.sleep(backoff)
            backoff = min(backoff * 2, RATE_MAX_BACKOFF)
    log.error(f"Download giving up after {RATE_MAX_RETRIES} attempts: {url}")
    return False


def fetch_thing_detail(thing_id: str) -> dict | None:
    """Fetch full thing record (search results lack a `license` field)."""
    data = tv_get(f"{API_BASE}/things/{thing_id}")
    if isinstance(data, dict):
        return data
    return None


def search_page(term: str, page: int) -> list[dict]:
    data = tv_get(
        f"{API_BASE}/search/{requests.utils.quote(term)}",
        params={"page": page, "per_page": PER_PAGE, "type": "things"},
    )
    if isinstance(data, dict):
        hits = data.get("hits", []) or []
    elif isinstance(data, list):
        hits = data
    else:
        hits = []
    return [h for h in hits if isinstance(h, dict)]


def load_state() -> dict:
    if STATE.exists():
        try:
            with open(STATE) as f:
                s = json.load(f)
            s.setdefault("completed_terms", [])
            s.setdefault("term_progress", {})
            s.setdefault("seen_ids", [])
            return s
        except Exception as e:
            log.warning(f"State file unreadable, starting fresh: {e}")
    return {"completed_terms": [], "term_progress": {}, "seen_ids": []}


def save_state(state: dict) -> None:
    tmp = STATE.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    tmp.replace(STATE)


def download_thing(thing_id: str, dest_dir: Path) -> tuple[str, str]:
    """
    Download exactly ONE mesh file for a thing, choosing by EXT_PRIORITY.
    If the same model is published in multiple formats, only the highest-
    priority one is fetched. Returns (mesh_path, format) or ("", "") on failure.
    """
    files_data = tv_get(f"{API_BASE}/things/{thing_id}/files")
    if not files_data or not isinstance(files_data, list):
        return "", ""

    by_ext: dict[str, list[dict]] = {}
    for fmeta in files_data:
        name = fmeta.get("name", "")
        ext = Path(name).suffix.lower()
        if ext not in MESH_EXTENSIONS:
            continue
        if not (fmeta.get("download_url") or fmeta.get("public_url")):
            continue
        by_ext.setdefault(ext, []).append(fmeta)

    if not by_ext:
        return "", ""

    chosen_ext = next((e for e in EXT_PRIORITY if e in by_ext), None)
    if chosen_ext is None:
        return "", ""

    thing_dir = dest_dir / thing_id
    thing_dir.mkdir(exist_ok=True)

    for fmeta in by_ext[chosen_ext]:
        name = fmeta.get("name", "")
        dl_url = fmeta.get("download_url") or fmeta.get("public_url")
        fdest = thing_dir / name
        if fdest.exists() or download_file(dl_url, fdest, desc=name):
            return str(fdest), chosen_ext.lstrip(".")

    return "", ""


def process_thing(
    thing_id: str,
    detail: dict,
    existing: set[str],
    writer: csv.DictWriter,
    fhandle,
) -> str:
    """Download one thing and append a manifest row. Returns 'ok'|'fail'|'skip'."""
    uid = f"thingiverse_{thing_id}"
    if uid in existing:
        return "skip"

    primary, fmt = download_thing(thing_id, RAW_DIR)
    if not primary:
        return "fail"

    primary_path = Path(primary)
    size = sum(p.stat().st_size for p in primary_path.parent.rglob("*") if p.is_file())
    sha = sha256_file(primary_path)

    writer.writerow(
        {
            "uid": uid,
            "source": "thingiverse",
            "source_id": thing_id,
            "license": detail.get("license", "CC-BY"),
            "attribution": f"{(detail.get('creator') or {}).get('name', 'unknown')} / {detail.get('name', thing_id)}",
            "original_format": fmt,
            "file_size_bytes": size,
            "sha256": sha,
            "download_url": detail.get("public_url", ""),
            "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "local_path": primary,
        }
    )
    fhandle.flush()
    existing.add(uid)
    return "ok"


def main():
    log.info("=== Stage 1 — Thingiverse download (checkpointed) ===")

    existing: set[str] = set()
    if MANIFEST.exists():
        with open(MANIFEST, newline="") as f:
            existing = {row["uid"] for row in csv.DictReader(f)}
    log.info(f"Already in manifest: {len(existing)}")

    state = load_state()
    seen_ids: set[str] = set(state["seen_ids"])
    completed_terms: set[str] = set(state["completed_terms"])
    term_progress: dict[str, int] = state["term_progress"]
    log.info(
        f"Resume: {len(completed_terms)} terms done, "
        f"{len(seen_ids)} ids seen, in-progress: "
        f"{ {k: v for k, v in term_progress.items() if k not in completed_terms} }"
    )

    write_header = not MANIFEST.exists()
    ok = fail = skip = 0

    with open(MANIFEST, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLS)
        if write_header:
            writer.writeheader()

        for term in SEARCH_TERMS:
            if TARGET_TOTAL and len(existing) >= TARGET_TOTAL:
                log.info(f"Reached TARGET_TOTAL={TARGET_TOTAL}, stopping.")
                break
            if term in completed_terms:
                log.info(f"Skipping completed term: '{term}'")
                continue

            start_page = term_progress.get(term, 1)
            log.info(f"Searching '{term}' from page {start_page} …")

            term_done = False
            for page in range(start_page, MAX_PAGES + 1):
                hits = search_page(term, page)
                if not hits:
                    term_done = True
                    break

                kept = 0
                for thing in hits:
                    if not isinstance(thing, dict):
                        continue
                    tid = str(thing.get("id", ""))
                    if not tid or tid in seen_ids:
                        continue
                    seen_ids.add(tid)

                    detail = thing if thing.get("license") else fetch_thing_detail(tid)
                    if not detail or not license_ok(detail):
                        continue

                    status = process_thing(tid, detail, existing, writer, fh)
                    if status == "ok":
                        ok += 1
                        kept += 1
                    elif status == "skip":
                        skip += 1
                    else:
                        fail += 1
                    time.sleep(0.3)
                    if TARGET_TOTAL and len(existing) >= TARGET_TOTAL:
                        break

                term_progress[term] = page + 1
                state["seen_ids"] = sorted(seen_ids)
                state["term_progress"] = term_progress
                save_state(state)

                log.info(f"  '{term}' page {page}: {len(hits)} hits, {kept} downloaded, manifest total {len(existing)}")

                if len(hits) < PER_PAGE:
                    term_done = True
                    break
                if TARGET_TOTAL and len(existing) >= TARGET_TOTAL:
                    break
                time.sleep(0.5)

            if term_done or term_progress.get(term, 1) > MAX_PAGES:
                completed_terms.add(term)
                state["completed_terms"] = sorted(completed_terms)
                save_state(state)
                log.info(f"Term '{term}' marked complete.")

    log.info(f"Thingiverse done — ok: {ok}  fail: {fail}  skipped: {skip}")
    log.info(f"State checkpoint: {STATE}")


if __name__ == "__main__":
    main()
