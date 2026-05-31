"""
Stage 1 — Objaverse download

Grab every UID whose annotation indicates a bottle. We cast a wide recall net
(name + description + tags + categories, multilingual) and apply a precision
filter that drops obvious accessories (caps, openers, holders, racks, ...).
Stage 4 still does the final "is this a bottle" pass; this stage just keeps
the candidate set bottle-shaped enough that cleaning is tractable.

Labels checked:
  - LVIS categories (hand-labeled — explicit whitelist, not substring)
  - Full annotations: name + description + tags[].name + categories[].name

Why an explicit LVIS whitelist: substring matching on category names pulled
in `thermostat` (contains "thermos"), `bottle_cap`, `bottle_opener`, and
`cork_(bottle_plug)`. We want bottles, not their accessories.

Why word-boundary matching everywhere else: substring matching turned `jug`
into a free pass for `juggler / jugular / juggernaut`, etc. \b...\b kills
those without losing real hits.

Usage:
    conda activate bottle-data
    python scripts/01_download/01_objaverse.py
"""

import csv
import hashlib
import logging
import re
import shutil
import time
from pathlib import Path

import objaverse

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "objaverse"
MANIFEST = ROOT / "data" / "raw" / "manifest_objaverse.csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(ROOT / "data" / "raw" / "objaverse_download.log"),
    ],
)
log = logging.getLogger(__name__)

KEYWORDS = {
    "bottle",
    "bottles",
    "flask",
    "flasks",
    "jug",
    "jugs",
    "canteen",
    "canteens",
    "thermos",
    "decanter",
    "decanters",
    "carafe",
    "carafes",
    "botella",
    "botellas",
    "bouteille",
    "bouteilles",
    "flasche",
    "flaschen",
    "bottiglia",
    "bottiglie",
    "garrafa",
    "garrafas",
}

KEYWORD_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in sorted(KEYWORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


LVIS_BOTTLE_CATEGORIES = {
    "beer_bottle",
    "bottle",
    "canteen",
    "thermos_bottle",
    "water_bottle",
    "water_jug",
    "wine_bottle",
}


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
    "thermostat",
    "thermostats",
}
EXCLUDE_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in EXCLUDE_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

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

DOWNLOAD_PROCESSES = 4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_has_keyword(label: str) -> bool:
    if not label:
        return False
    return KEYWORD_PATTERN.search(label) is not None


def label_has_excluded(label: str) -> bool:
    if not label:
        return False
    return EXCLUDE_PATTERN.search(label) is not None


def collect_from_lvis() -> dict[str, str]:
    log.info("Loading LVIS annotations …")
    lvis = objaverse.load_lvis_annotations()
    log.info(f"LVIS has {len(lvis)} categories")

    matched: dict[str, str] = {}
    for cat_name, uids in lvis.items():
        if cat_name not in LVIS_BOTTLE_CATEGORIES:
            continue
        for uid in uids:
            matched.setdefault(uid, f"lvis:{cat_name}")
        log.info(f"  matched LVIS '{cat_name}': {len(uids)} UIDs")

    log.info(f"LVIS total: {len(matched)} UIDs")
    return matched


def _match_annotation(ann: dict) -> tuple[bool, str]:
    """Return (is_match, origin_label).

    Recall: search name + description + tags[].name + categories[].name, all
    with word-boundary matching across the multilingual KEYWORDS set.

    Precision: even if a keyword hits, drop the model when the name contains
    an accessory/packaging word (cap, opener, holder, rack, ...). We only
    apply the exclude filter to `name` — descriptions and tags often mention
    accessories incidentally ("bottle with cork stopper" is still a bottle).
    """
    name = ann.get("name") or ""
    if label_has_keyword(name):
        if label_has_excluded(name):
            return False, ""
        return True, f"name:{name[:40]}"

    name_excluded = label_has_excluded(name)

    desc = ann.get("description") or ""
    if label_has_keyword(desc):
        if name_excluded:
            return False, ""
        return True, "description"

    for tag in ann.get("tags") or []:
        if isinstance(tag, dict):
            tname = tag.get("name", "")
            if label_has_keyword(tname):
                if name_excluded or label_has_excluded(tname):
                    return False, ""
                return True, f"tag:{tname}"

    for cat in ann.get("categories") or []:
        if isinstance(cat, dict):
            cname = cat.get("name", "")
            if label_has_keyword(cname):
                if name_excluded or label_has_excluded(cname):
                    return False, ""
                return True, f"cat:{cname}"

    return False, ""


def collect_from_annotations(already_have: set[str]) -> dict[str, str]:
    log.info("Loading full Objaverse annotations (~1 GB cache on first run) …")
    annotations = objaverse.load_annotations()
    log.info(f"Loaded {len(annotations)} annotations")

    matched: dict[str, str] = {}
    excluded = 0
    for uid, ann in annotations.items():
        if uid in already_have:
            continue
        ok, origin = _match_annotation(ann)
        if ok:
            matched[uid] = origin
        elif origin == "" and (
            label_has_keyword(ann.get("name") or "") or label_has_keyword(ann.get("description") or "")
        ):
            excluded += 1

    log.info(f"Annotation matches: {len(matched)} new UIDs  (rejected by exclude filter: {excluded})")
    return matched


def download_all(uids: list[str]) -> dict[str, str]:
    log.info(f"Downloading {len(uids)} GLB files …")
    paths = objaverse.load_objects(uids=uids, download_processes=DOWNLOAD_PROCESSES)
    log.info(f"Downloaded {len(paths)} / {len(uids)}")
    return paths


def load_manifest_uids() -> set[str]:
    if not MANIFEST.exists():
        return set()
    with open(MANIFEST, newline="") as f:
        return {row["uid"] for row in csv.DictReader(f) if row.get("uid")}


def write_manifest(uid_to_origin: dict[str, str], uid_to_path: dict[str, str]) -> None:
    existing = load_manifest_uids()
    write_header = not MANIFEST.exists()
    added = skipped = missing = 0

    with open(MANIFEST, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        if write_header:
            writer.writeheader()

        for uid, src_path_str in uid_to_path.items():
            if uid in existing:
                skipped += 1
                continue

            src_path = Path(src_path_str)
            if not src_path.exists():
                log.warning(f"Downloaded but missing on disk: {uid}")
                missing += 1
                continue

            link = RAW_DIR / f"{uid}.glb"
            if not link.exists():
                try:
                    shutil.copy2(src_path, link)
                except Exception as e:
                    log.warning(f"Copy failed for {uid}: {e}")
                    link = src_path

            writer.writerow(
                {
                    "uid": uid,
                    "source": "objaverse",
                    "source_id": uid,
                    "license": "CC-BY-4.0",
                    "attribution": f"Objaverse / {uid_to_origin.get(uid, 'unknown')}",
                    "original_format": "glb",
                    "file_size_bytes": src_path.stat().st_size,
                    "sha256": sha256_file(src_path),
                    "download_url": f"https://objaverse.s3.amazonaws.com/{uid}.glb",
                    "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "local_path": str(link),
                }
            )
            added += 1

    log.info(f"Manifest — added: {added}  skipped: {skipped}  missing: {missing}")


def main():
    log.info("=== Stage 1 — Objaverse download (simple) ===")
    log.info(f"Keywords: {sorted(KEYWORDS)}")

    lvis = collect_from_lvis()
    tags = collect_from_annotations(already_have=set(lvis.keys()))

    uid_to_origin = {**lvis, **tags}
    all_uids = list(uid_to_origin.keys())
    log.info(f"Total candidate UIDs: {len(all_uids)}")

    if not all_uids:
        log.error("No UIDs matched — check keyword list vs LVIS/tag values")
        return

    already_done = load_manifest_uids()
    todo_uids = [u for u in all_uids if u not in already_done]
    log.info(f"Already in manifest: {len(already_done)}  →  to download: {len(todo_uids)}")

    if not todo_uids:
        log.info("Nothing new to download.")
        log.info(f"GLBs on disk: {len(list(RAW_DIR.glob('*.glb')))}")
        return

    uid_to_path = download_all(todo_uids)
    write_manifest(uid_to_origin, uid_to_path)

    log.info(f"GLBs on disk: {len(list(RAW_DIR.glob('*.glb')))}")
    log.info("Done.")


if __name__ == "__main__":
    main()
