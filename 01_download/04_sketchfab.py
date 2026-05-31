"""
Stage 1 — Sketchfab download  [v5 — no license filter, multi-sort coverage]

Goal: every downloadable bottle on Sketchfab. License is recorded in the
manifest so downstream stages can filter as needed; we do not filter here.

Coverage strategy: Sketchfab's /v3/search cursor pagination caps reachable
results per query at ~1000. To escape that cap we run each query under
multiple sort axes (likeCount, viewCount, publishedAt asc/desc), so each
axis surfaces a different ~1k slice. Combined with dedup by uid, we
collect tens of thousands of unique candidates.

Diagnostics:
  --probe     hit /v3/me + a 10-result search and dump the raw license
              shape, so we can verify the API response before any disk I/O
  --dry-run   run the full search but skip downloads; prints slug histogram
  --limit N   cap the number of downloads (smoke test)

Usage:
    conda activate bottle-data
    python scripts/01_download/04_sketchfab.py --probe
    python scripts/01_download/04_sketchfab.py --dry-run
    python scripts/01_download/04_sketchfab.py --limit 10
    python scripts/01_download/04_sketchfab.py

Requires: SKETCHFAB_TOKEN in .env
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator, Optional

import requests
from dotenv import load_dotenv
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

TOKEN = os.getenv("SKETCHFAB_TOKEN", "").strip()
if not TOKEN:
    raise SystemExit("SKETCHFAB_TOKEN not found in .env")

RAW_DIR = ROOT / "data" / "raw" / "sketchfab"
MANIFEST = ROOT / "data" / "raw" / "manifest_sketchfab.csv"
LOG_FILE = ROOT / "data" / "raw" / "sketchfab_download.log"
SEARCH_STATE = ROOT / "data" / "raw" / "sketchfab_search_state.json"
RAW_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST.parent.mkdir(parents=True, exist_ok=True)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE)],
)
log = logging.getLogger(__name__)


API_BASE = "https://api.sketchfab.com/v3"


SESSION = requests.Session()
SESSION.headers.update(
    {
        "Authorization": f"Token {TOKEN}",
        "User-Agent": "bottle-data-pipeline/1.0",
    }
)

SEARCH_QUERIES = [
    "bottle",
    "water bottle",
    "wine bottle",
    "beer bottle",
    "perfume bottle",
    "glass bottle",
    "plastic bottle",
    "spray bottle",
    "medicine bottle",
    "whiskey bottle",
    "rum bottle",
    "vodka bottle",
    "sauce bottle",
    "potion bottle",
    "milk bottle",
    "soda bottle",
    "shampoo bottle",
    "oil bottle",
    "liquor bottle",
    "flask",
    "thermos",
    "canteen",
    "decanter",
    "carafe",
    "jug",
    "pitcher",
    "botella",
    "bouteille",
    "flasche",
    "bottiglia",
    "garrafa",
]


SORT_AXES = ["-likeCount", "-viewCount", "-publishedAt", "publishedAt"]


EXCLUDE_KEYWORDS = {
    "cap",
    "caps",
    "cork",
    "corks",
    "label",
    "labels",
    "holder",
    "holders",
    "rack",
    "racks",
    "brush",
    "brushes",
    "carrier",
    "carriers",
    "sleeve",
    "sleeves",
    "mount",
    "mounts",
    "cage",
    "cages",
    "coaster",
    "coasters",
    "lid",
    "lids",
    "stopper",
    "stoppers",
    "opener",
    "openers",
    "shelf",
    "shelves",
    "cabinet",
    "cabinets",
}

EXCLUDE_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in EXCLUDE_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

PER_PAGE = 24
MAX_PAGES_PER_QUERY = 80
HTTP_TIMEOUT = 60
DOWNLOAD_WORKERS = 4
DOWNLOAD_RETRIES = 3
META_PAUSE = 0.0


API_RPM = int(os.getenv("SKETCHFAB_API_RPM", "20"))


TRANSIENT_RETRIES = 3
MAX_429_BACKOFF = 600
INITIAL_429_BACKOFF = 60


MIN_FILE_BYTES = 1024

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


MANIFEST_LOCK = threading.Lock()


class RateLimiter:
    """Thread-safe global gate.

    - wait() enforces a minimum interval between calls (steady state).
    - report_429() records a 429 from any thread, advancing `next_allowed`
      so EVERY thread waits out the backoff (instead of each thread
      sleeping its own 600s in parallel). Returns (count, wait_seconds).
    - report_success() resets the consecutive-429 counter.
    """

    def __init__(self, requests_per_minute: int):
        self.interval = 60.0 / max(1, requests_per_minute)
        self.lock = threading.Lock()
        self.next_allowed = 0.0
        self.consec_429 = 0

    def wait(self) -> None:

        while True:
            with self.lock:
                now = time.monotonic()
                sleep_for = self.next_allowed - now
                if sleep_for <= 0:
                    self.next_allowed = now + self.interval
                    return
            time.sleep(sleep_for)

    def report_429(self, hinted_retry_after: int) -> tuple[int, float]:
        with self.lock:
            self.consec_429 += 1
            wait = max(hinted_retry_after, INITIAL_429_BACKOFF * (2 ** (self.consec_429 - 1)))
            wait = min(wait, MAX_429_BACKOFF)
            self.next_allowed = max(self.next_allowed, time.monotonic() + wait)
            return self.consec_429, wait

    def report_success(self) -> None:
        with self.lock:
            self.consec_429 = 0


API_LIMITER = RateLimiter(API_RPM)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sf_get(url: str, params: Optional[dict] = None) -> Optional[dict]:
    """GET with rate limiting and proper 401 / 429 / 5xx handling.

    429 is shared globally via API_LIMITER — when any thread sees a 429, it
    advances the limiter's next_allowed so every other thread waits out the
    same backoff. Without this, 4 workers all hitting 429 used to each sleep
    independently (effectively no penalty since they slept in parallel).
    """
    transient_attempts = 0
    while True:
        API_LIMITER.wait()
        try:
            r = SESSION.get(url, params=params, timeout=HTTP_TIMEOUT)
            if r.status_code == 401:
                log.error("401 Unauthorized — check SKETCHFAB_TOKEN in .env")
                return None
            if r.status_code == 429:
                hinted = int(r.headers.get("Retry-After", 0) or 0)
                n, wait = API_LIMITER.report_429(hinted)

                rl_hdrs = {
                    k: v
                    for k, v in r.headers.items()
                    if k.lower().startswith(("x-ratelimit", "x-quota", "retry-after"))
                }
                log.warning(
                    f"429 (global #{n}) — pausing all workers {wait:.0f}s  "
                    f"hdrs={rl_hdrs}  body={r.text[:160]!r}  url={url}"
                )

                continue
            API_LIMITER.report_success()
            if 500 <= r.status_code < 600:
                if transient_attempts >= TRANSIENT_RETRIES:
                    log.error(f"Giving up on {url} after {transient_attempts} 5xx retries")
                    return None
                wait = 2**transient_attempts
                transient_attempts += 1
                log.warning(f"{r.status_code} from API — retry in {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException as e:
            if transient_attempts >= TRANSIENT_RETRIES:
                log.error(f"Giving up on {url} after {transient_attempts} network retries: {e}")
                return None
            wait = 2**transient_attempts
            transient_attempts += 1
            log.warning(f"Request failed ({e}); retry in {wait}s  url={url}")
            time.sleep(wait)


def is_valid_bottle(model: dict) -> bool:
    """Reject obvious accessories / non-bottle items by name."""

    name = (model.get("name") or "").lower()
    if EXCLUDE_PATTERN.search(name):
        return False
    return True


def _load_search_state() -> tuple[dict[str, dict], set[tuple[str, str]]]:
    """Restore (collected, done_pairs) from disk if a prior run was interrupted."""
    if not SEARCH_STATE.exists():
        return {}, set()
    try:
        with open(SEARCH_STATE) as f:
            state = json.load(f)
        collected = state.get("collected", {})
        done = {tuple(p) for p in state.get("done", [])}
        log.info(f"Resuming search: {len(collected)} candidates, {len(done)} (query, sort) pairs already done")
        return collected, done
    except (json.JSONDecodeError, OSError) as e:
        log.warning(f"Could not read {SEARCH_STATE}: {e}; starting fresh")
        return {}, set()


def _save_search_state(collected: dict[str, dict], done: set[tuple[str, str]]) -> None:
    """Atomic-ish snapshot. Write to .tmp + rename so a crash mid-write doesn't corrupt."""
    tmp = SEARCH_STATE.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump({"collected": collected, "done": [list(p) for p in done]}, f)
    os.replace(tmp, SEARCH_STATE)


def search_models(max_candidates: Optional[int] = None) -> Iterator[dict[str, dict]]:
    """
    Generator. After each (query, sort_by) pass, yields the *new* candidates
    discovered in that pass so the caller can download them right away.

    Why sort cycling: Sketchfab's cursor pagination caps a single query at
    around 1000 reachable results. Different sort axes expose different
    slices, so cycling axes lets us collect more.

    Resumability: search state is checkpointed to
    data/raw/sketchfab_search_state.json after every completed pair, and a
    "catchup" batch of any saved-but-not-yet-downloaded candidates is
    yielded first on resume.

    `max_candidates` short-circuits search once we've collected that many
    unique models — useful for smoke tests. Pairs interrupted by the cap
    are NOT marked done, so a later full run still completes them.
    """
    collected, done_pairs = _load_search_state()
    slug_counter: Counter[str] = Counter()
    sampled: set[tuple[str, str]] = set()

    def cap_hit() -> bool:
        return max_candidates is not None and len(collected) >= max_candidates

    if collected:
        log.info(f"Catchup batch: {len(collected)} candidates from prior search state")
        yield dict(collected)

    for query in SEARCH_QUERIES:
        if cap_hit():
            break
        for sort_by in SORT_AXES:
            if cap_hit():
                break
            if (query, sort_by) in done_pairs:
                continue
            log.info(f"Query: '{query}'  sort={sort_by}")
            next_url: Optional[str] = f"{API_BASE}/search"
            params: Optional[dict] = {
                "q": query,
                "type": "models",
                "downloadable": "true",
                "count": PER_PAGE,
                "sort_by": sort_by,
            }

            new_in_pair: dict[str, dict] = {}
            for page in range(MAX_PAGES_PER_QUERY):
                data = sf_get(next_url, params=params)
                if not data:
                    break

                results = data.get("results") or []

                key = (query, sort_by)
                if results and key not in sampled:
                    s = results[0]
                    slic = s.get("license") or {}
                    log.info(
                        f"  SAMPLE — uid={s.get('uid')} "
                        f"name={(s.get('name') or '')[:40]!r} "
                        f"license_slug={slic.get('slug')!r} "
                        f"isDownloadable={s.get('isDownloadable')}"
                    )
                    sampled.add(key)

                kept_this_page = 0
                keyword_filtered = 0
                already_seen = 0
                for m in results:
                    uid = m.get("uid")
                    if not uid:
                        continue
                    lic = m.get("license") or {}
                    slug_counter[(lic.get("slug") or "<none>").lower()] += 1
                    if uid in collected:
                        already_seen += 1
                        continue
                    if not is_valid_bottle(m):
                        keyword_filtered += 1
                        continue
                    collected[uid] = m
                    new_in_pair[uid] = m
                    kept_this_page += 1

                log.info(
                    f"  page {page + 1}: {len(results)} raw, "
                    f"{kept_this_page} new, {already_seen} dup, "
                    f"{keyword_filtered} keyword-rejected, "
                    f"{len(collected)} total unique"
                )

                if not results:
                    break
                if cap_hit():
                    break

                next_url = data.get("next")
                if not next_url:
                    break

                params = None

            if cap_hit():
                if new_in_pair:
                    yield new_in_pair
                break

            done_pairs.add((query, sort_by))
            _save_search_state(collected, done_pairs)
            yield new_in_pair

    log.info(f"Search complete — {len(collected)} unique candidates total")
    log.info("License slug histogram (across all results seen, not unique):")
    for slug, count in slug_counter.most_common():
        log.info(f"  {slug}: {count}")


DOWNLOAD_FORMATS = [
    ("glb", ".glb"),
    ("gltf", ".gltf"),
    ("usdz", ".usdz"),
    ("source", ".zip"),
]

USABLE_EXTS = {".glb", ".gltf", ".obj", ".fbx", ".usdz"}


def request_download_url(uid: str) -> tuple[str, str]:
    """Return (url, ext) for the best available format, or ('', '')."""
    data = sf_get(f"{API_BASE}/models/{uid}/download")
    if not data:
        return "", ""
    for fmt, ext in DOWNLOAD_FORMATS:
        entry = data.get(fmt)
        if entry and entry.get("url"):
            return entry["url"], ext
    return "", ""


def _extract_archive(zip_path: Path, uid: str) -> Optional[Path]:
    """Unpack a zip and return the path to the most useful 3D file inside, or None."""
    extract_dir = zip_path.parent / f"_unzip_{uid}"
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    except zipfile.BadZipFile:
        log.warning(f"Bad zip for {uid}")
        shutil.rmtree(extract_dir, ignore_errors=True)
        return None

    for ext in (".glb", ".gltf", ".obj", ".fbx", ".usdz"):
        hits = list(extract_dir.rglob(f"*{ext}"))
        if hits:
            chosen = hits[0]
            new_path = zip_path.with_suffix(ext)

            if new_path.exists():
                new_path.unlink()
            shutil.move(str(chosen), str(new_path))
            shutil.rmtree(extract_dir, ignore_errors=True)
            zip_path.unlink(missing_ok=True)
            return new_path

    log.warning(f"No usable 3D file inside zip for {uid}")
    shutil.rmtree(extract_dir, ignore_errors=True)
    zip_path.unlink(missing_ok=True)
    return None


def download_model(url: str, dest: Path, uid: str) -> Optional[Path]:
    """
    Download to `dest`. If it's a zip, unpack and return the resolved file path.
    Returns the final path on success, None on failure.

    The download URL is a presigned S3 URL — sending our Sketchfab
    Authorization header alongside the query-string signature triggers
    "Only one auth mechanism allowed" (HTTP 400) from S3, so we strip it.
    """
    last_err: Optional[Exception] = None
    for attempt in range(DOWNLOAD_RETRIES):
        try:
            with SESSION.get(
                url,
                timeout=HTTP_TIMEOUT,
                stream=True,
                headers={"Authorization": None},
            ) as r:
                if 400 <= r.status_code < 500:
                    body = r.text[:200]
                    log.warning(f"Download {r.status_code} for {uid} (no retry): {body!r}")
                    dest.unlink(missing_ok=True)
                    return None
                if 500 <= r.status_code < 600:
                    raise requests.exceptions.HTTPError(f"{r.status_code} from CDN")
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        if chunk:
                            f.write(chunk)
            last_err = None
            break
        except requests.exceptions.RequestException as e:
            last_err = e
            dest.unlink(missing_ok=True)
            wait = 2**attempt
            log.warning(f"Download attempt {attempt + 1} failed for {uid}: {e}; retry in {wait}s")
            time.sleep(wait)
    if last_err is not None:
        log.warning(f"Giving up on {uid} after {DOWNLOAD_RETRIES} attempts")
        return None

    if zipfile.is_zipfile(dest):
        resolved = _extract_archive(dest, uid)
        if resolved is None:
            return None
        dest = resolved

    if not dest.exists() or dest.stat().st_size < MIN_FILE_BYTES:
        log.warning(f"File too small for {uid}: {dest.stat().st_size if dest.exists() else 0}B")
        dest.unlink(missing_ok=True)
        return None

    return dest


SKIP = "skip"
NO_URL = "no_url"
DOWNLOAD_FAILED = "download_failed"
UNUSABLE_FORMAT = "unusable_format"


def process_one(uid: str, meta: dict, existing: set[str]):
    """Full pipeline for a single model. Returns a manifest row dict on success
    or one of {SKIP, NO_URL, DOWNLOAD_FAILED, UNUSABLE_FORMAT} on non-success."""
    sf_uid = f"sketchfab_{uid}"
    if sf_uid in existing:
        return SKIP

    dl_url, ext = request_download_url(uid)
    if not dl_url:
        log.info(f"No download URL for {uid}")
        return NO_URL

    initial_dest = RAW_DIR / f"{uid}{ext}"

    if not initial_dest.exists():
        existing_local = [p for p in RAW_DIR.glob(f"{uid}.*") if p.suffix.lower() in USABLE_EXTS]
        if existing_local:
            final = existing_local[0]
        else:
            final = download_model(dl_url, initial_dest, uid)
            if final is None:
                return DOWNLOAD_FAILED
    else:
        if zipfile.is_zipfile(initial_dest):
            final = _extract_archive(initial_dest, uid)
            if final is None:
                return DOWNLOAD_FAILED
        else:
            final = initial_dest

    if final.suffix.lower() not in USABLE_EXTS:
        log.warning(f"Skipping {uid}: resolved extension {final.suffix} not usable")
        return UNUSABLE_FORMAT

    size = final.stat().st_size
    sha = sha256_file(final)
    lic = meta.get("license") or {}
    user = meta.get("user") or {}

    return {
        "uid": sf_uid,
        "source": "sketchfab",
        "source_id": uid,
        "license": lic.get("label") or lic.get("slug") or "unknown",
        "attribution": f"{user.get('displayName', 'unknown')} / {meta.get('name', uid)}",
        "original_format": final.suffix.lstrip("."),
        "file_size_bytes": size,
        "sha256": sha,
        "download_url": dl_url,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "local_path": str(final),
    }


def load_existing() -> set[str]:
    if not MANIFEST.exists():
        return set()
    with open(MANIFEST, newline="") as f:
        return {row["uid"] for row in csv.DictReader(f) if row.get("uid")}


def token_ping() -> bool:
    """Hit /v3/me to validate the token. Returns True if ok, False otherwise."""
    data = sf_get(f"{API_BASE}/me")
    if not data:
        return False
    log.info(f"Token OK — authed as {data.get('username') or data.get('displayName') or '?'}")
    return True


def probe() -> int:
    """Hit /v3/me + a small search and dump raw API shape. No disk writes."""
    log.info("=== Sketchfab probe ===")
    if not token_ping():
        log.error("Token ping failed — check SKETCHFAB_TOKEN")
        return 1

    data = sf_get(
        f"{API_BASE}/search",
        params={
            "q": "bottle",
            "type": "models",
            "downloadable": "true",
            "count": 10,
            "sort_by": "-likeCount",
        },
    )
    if not data:
        log.error("Search probe failed")
        return 1

    results = data.get("results") or []
    log.info(f"Probe got {len(results)} results")
    for i, r in enumerate(results, 1):
        log.info(
            f"  [{i}] uid={r.get('uid')} "
            f"name={(r.get('name') or '')[:50]!r} "
            f"isDownloadable={r.get('isDownloadable')} "
            f"has_tags={'tags' in r}"
        )
        log.info(f"      license={json.dumps(r.get('license'))}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Sketchfab bottle scraper")
    parser.add_argument("--probe", action="store_true", help="Validate token and dump API shape; no disk writes.")
    parser.add_argument("--dry-run", action="store_true", help="Run search but skip downloads.")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of downloads (for smoke testing).")
    args = parser.parse_args()

    if args.probe:
        raise SystemExit(probe())

    log.info("=== Stage 1 — Sketchfab download (v5) ===")

    if not token_ping():
        log.error("Token ping failed — aborting. Check SKETCHFAB_TOKEN in .env")
        raise SystemExit(1)

    existing = load_existing()
    log.info(f"Manifest already has {len(existing)} entries; will skip those.")

    max_search = args.limit * 3 if args.limit is not None else None

    write_header = not MANIFEST.exists()
    counts: Counter = Counter()
    batch_idx = 0

    with open(MANIFEST, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        if write_header:
            writer.writeheader()
            f.flush()
            os.fsync(f.fileno())

        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
            for batch in search_models(max_candidates=max_search):
                batch_idx += 1

                todo = [(uid, meta) for uid, meta in batch.items() if f"sketchfab_{uid}" not in existing]

                if args.limit is not None:
                    room = args.limit - counts["ok"]
                    if room <= 0:
                        log.info(f"--limit {args.limit} reached; stopping.")
                        break
                    todo = todo[:room]

                if not todo:
                    log.info(f"Batch {batch_idx}: nothing to download (all skipped).")
                    continue

                if args.dry_run:
                    log.info(f"Batch {batch_idx} (dry-run): would download {len(todo)} models.")
                    continue

                log.info(f"Batch {batch_idx}: downloading {len(todo)} models …")
                futures = {ex.submit(process_one, uid, meta, existing): uid for uid, meta in todo}

                with tqdm(total=len(futures), desc=f"Batch {batch_idx}", leave=False) as bar:
                    for fut in as_completed(futures):
                        uid = futures[fut]
                        try:
                            outcome = fut.result()
                        except Exception as e:
                            log.warning(f"Worker crashed on {uid}: {e}")
                            outcome = "crashed"

                        if isinstance(outcome, dict):
                            with MANIFEST_LOCK:
                                writer.writerow(outcome)
                                f.flush()
                                os.fsync(f.fileno())
                            existing.add(outcome["uid"])
                            counts["ok"] += 1
                        else:
                            counts[outcome] += 1
                        bar.update(1)
                        bar.set_postfix(
                            ok=counts["ok"],
                            no_url=counts[NO_URL],
                            dl_fail=counts[DOWNLOAD_FAILED],
                            unusable=counts[UNUSABLE_FORMAT],
                        )

                log.info(
                    f"Batch {batch_idx} done — "
                    f"running totals: ok={counts['ok']} "
                    f"skip={counts[SKIP]} no_url={counts[NO_URL]} "
                    f"dl_fail={counts[DOWNLOAD_FAILED]} unusable={counts[UNUSABLE_FORMAT]}"
                )

    log.info(
        "Sketchfab done — "
        f"ok: {counts['ok']}  "
        f"skipped: {counts[SKIP]}  "
        f"no_url: {counts[NO_URL]}  "
        f"download_failed: {counts[DOWNLOAD_FAILED]}  "
        f"unusable_format: {counts[UNUSABLE_FORMAT]}  "
        f"crashed: {counts['crashed']}"
    )


if __name__ == "__main__":
    main()
