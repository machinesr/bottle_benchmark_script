"""
Stage 1 — GSO (Google Scanned Objects) download  [v4 — direct extract]
Downloads the full GSO zip from INRIA MegaPose mirror, but directly
filters the zip contents and extracts ONLY the matching bottles straight
into the target directory, saving ~13GB of uncompressed disk space.

Source  : https://www.paris.inria.fr/archive_ylabbeprojectsdata/megapose/tars/google_scanned_objects.zip
License : CC-BY 4.0  (original GSO data)
Size    : ~13 GB

Usage:
    conda activate bottle-data
    python scripts/01_download/03_gso.py
"""

import argparse
import csv
import hashlib
import logging
import shutil
import time
import zipfile
import re
from pathlib import Path

import requests
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
GSO_DIR = ROOT / "data" / "raw" / "gso"
MANIFEST = ROOT / "data" / "raw" / "manifest_gso.csv"
LOG_FILE = ROOT / "data" / "raw" / "gso_download.log"

GSO_DIR.mkdir(parents=True, exist_ok=True)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE)],
)
log = logging.getLogger(__name__)


ZIP_URL = "https://www.paris.inria.fr/archive_ylabbeprojectsdata/megapose/tars/google_scanned_objects.zip"
ZIP_DEST = ROOT / "data" / "raw" / "google_scanned_objects.zip"

MIN_EXPECTED_GB = 10.0
MAX_EXPECTED_GB = 20.0


BOTTLE_KEYWORDS = {
    "bottle",
    "flask",
    "jug",
    "canteen",
    "thermos",
    "decanter",
    "carafe",
    "vial",
    "pitcher",
    "syrup",
    "oil",
    "shampoo",
    "lotion",
    "cream",
    "moisturizer",
    "serum",
    "cleanser",
    "supplements",
    "vitamin",
    "dropper",
    "soap",
    "tonic",
    "elixir",
}


EXCLUDE_KEYWORDS = {
    "shoe",
    "loafer",
    "boot",
    "boat",
    "sneaker",
    "sandal",
    "flat",
    "kcup",
    "k_cup",
    "cake",
    "cupcake",
    "coffeemaker",
    "frother",
    "blender",
    "holder",
    "saucer",
    "brush",
    "dish",
}


ALLOWLIST = {
    "Krill_Oil",
    "Black_Elderberry_Syrup_54_oz_Gaia_Herbs",
    "Phillips_Milk_of_Magnesia_Saline_Laxative_Liquid_Original",
    "Phillips_Stool_Softener_Liquid_Gels_30_liquid_gels",
    "YumYum_D3_Liquid",
    "JarroSil_Activated_Silicon",
    "JarroSil_Activated_Silicon_5exdZHIeLAp",
    "AllergenFree_JarroDophilus",
    "JarroDophilusFOS_Value_Size",
    "Ultra_JarroDophilus",
    "Jarrow_Formulas_Glucosamine_Hci_Mega_1000_100_ct",
    "Jarrow_Glucosamine_Chondroitin_Combination_120_Caps",
    "Perricone_MD_Blue_Plasma_Orbital",
    "Perricone_MD_Cold_Plasma",
    "Perricone_MD_Cold_Plasma_Body",
    "Perricone_MD_Photo_Plasma",
    "Perricone_MD_Firming_Neck_Therapy_Treatment",
    "Perricone_MD_High_Potency_Evening_Repair",
    "Perricone_MD_Neuropeptide_Facial_Conformer",
    "Crayola_Washable_Fingerpaint_Red_Blue_Yellow_3_count_8_fl_oz_bottes_each",
    "5_HTP",
    "Organic_Whey_Protein_Vanilla",
    "Whey_Protein_Vanilla",
    "Twinlab_100_Whey_Protein_Fuel_Vanilla",
    "Nestle_Nesquik_Chocolate_Powder_Flavored_Milk_Additive_109_Oz_Canister",
}

BOTTLE_PATTERN = re.compile(r"\b(?:" + "|".join(BOTTLE_KEYWORDS) + r")s?\b", re.IGNORECASE)
EXCLUDE_PATTERN = re.compile(r"\b(?:" + "|".join(EXCLUDE_KEYWORDS) + r")s?\b", re.IGNORECASE)

MESH_EXT_PRIORITY = [".obj", ".glb", ".gltf", ".ply", ".dae", ".stl"]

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

HTTP_TIMEOUT = 300


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_bottle_folder(name: str) -> bool:
    if name in ALLOWLIST:
        return True

    spaced = re.sub(r"(?<!^)(?=[A-Z])", " ", name)
    clean_name = spaced.replace("_", " ").replace("-", " ")
    if EXCLUDE_PATTERN.search(clean_name):
        return False
    return bool(BOTTLE_PATTERN.search(clean_name))


def find_primary_mesh(folder: Path) -> Path | None:
    found_by_ext: dict[str, list[Path]] = {}
    for p in folder.rglob("*"):
        if p.is_file():
            ext = p.suffix.lower()
            if ext in {e.lower() for e in MESH_EXT_PRIORITY}:
                found_by_ext.setdefault(ext, []).append(p)

    for ext in MESH_EXT_PRIORITY:
        if ext in found_by_ext:
            for p in found_by_ext[ext]:
                if p.stem.lower() == "model":
                    return p
            return found_by_ext[ext][0]
    return None


def preflight() -> int | None:
    log.info(f"Preflight HEAD: {ZIP_URL}")
    try:
        r = requests.head(ZIP_URL, allow_redirects=True, timeout=60)
        r.raise_for_status()
    except Exception as e:
        log.error(f"HEAD failed: {e}")
        return None

    total = int(r.headers.get("content-length", 0))
    gb = total / 1e9
    log.info(f"  Server reports size: {gb:.2f} GB")

    if not (MIN_EXPECTED_GB <= gb <= MAX_EXPECTED_GB):
        log.warning("  Size outside expected range. Proceeding anyway.")
    return total


def download_zip(expected_size: int | None) -> bool:
    if ZIP_DEST.exists():
        have = ZIP_DEST.stat().st_size
        if expected_size and have == expected_size:
            log.info(f"ZIP already complete on disk ({have / 1e9:.2f} GB), skipping download")
            return True
        if expected_size and have > expected_size:
            log.warning("Local file larger than expected — re-downloading")
            ZIP_DEST.unlink()
            have = 0
        if have and expected_size:
            log.info(f"Partial download detected ({have / 1e9:.2f} / {expected_size / 1e9:.2f} GB) — resuming")
        else:
            log.info("Local file exists but size unknown — redownloading from scratch")
            ZIP_DEST.unlink()
            have = 0
    else:
        have = 0

    headers = {}
    mode = "wb"
    if have > 0:
        headers["Range"] = f"bytes={have}-"
        mode = "ab"

    log.info("Downloading GSO zip from INRIA mirror …")
    if not have:
        log.info("Full download, ~13 GB. Expect 20-90 min.")

    try:
        r = requests.get(ZIP_URL, headers=headers, stream=True, timeout=HTTP_TIMEOUT)
        if have > 0 and r.status_code == 200:
            log.warning("Server ignored Range request — starting over from byte 0")
            ZIP_DEST.unlink(missing_ok=True)
            have = 0
            mode = "wb"
        r.raise_for_status()

        total = have + int(r.headers.get("content-length", 0))
        with (
            open(ZIP_DEST, mode) as f,
            tqdm(total=total, initial=have, unit="B", unit_scale=True, desc="GSO zip") as bar,
        ):
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
                bar.update(len(chunk))

        log.info(f"Download complete: {ZIP_DEST.stat().st_size / 1e9:.2f} GB")
        return True

    except Exception as e:
        log.error(f"Download failed: {e}  (partial file kept for resume)")
        return False


def extract_and_filter(dry_run: bool = False) -> list[dict]:
    log.info("Reading zip file contents …")
    try:
        zf = zipfile.ZipFile(ZIP_DEST, "r")
    except zipfile.BadZipFile as e:
        log.error(f"Zip file is corrupted or incomplete: {e}.")
        log.info("Deleting corrupted zip file so it can be re-downloaded on next run.")
        ZIP_DEST.unlink(missing_ok=True)
        return []
    except Exception as e:
        log.error(f"Failed to open zip: {e}")
        return []

    members = zf.namelist()

    MODEL_ROOT = "models_orig"

    matched_object_prefixes: dict[str, str] = {}
    rejected: list[str] = []
    seen_obj_names: set[str] = set()

    for m in members:
        if not (m.endswith(".obj") or m.endswith(".glb") or m.endswith(".gltf") or m.endswith(".ply")):
            continue
        parts = m.strip("/").split("/")

        if len(parts) < 5 or parts[1] != MODEL_ROOT or parts[-2] != "meshes":
            continue
        obj_name = parts[-3]
        prefix = "/".join(parts[:-2])
        if prefix in matched_object_prefixes:
            continue
        if obj_name in seen_obj_names:
            continue
        seen_obj_names.add(obj_name)
        if is_bottle_folder(obj_name):
            matched_object_prefixes[prefix] = obj_name
        else:
            rejected.append(obj_name)

    log.info(f"Scanned {len(seen_obj_names)} unique GSO objects under {MODEL_ROOT}/.")
    log.info(f"Matched {len(matched_object_prefixes)} bottle-related objects.")
    for name in sorted(matched_object_prefixes.values()):
        log.info(f"  ACCEPT  {name}")

    if dry_run:
        log.info(f"Dry-run sample of {min(40, len(rejected))} rejects (of {len(rejected)} total):")
        for name in sorted(rejected)[:40]:
            log.info(f"  reject  {name}")
        zf.close()
        return []

    if not matched_object_prefixes:
        log.warning("No matches found. Ensure the zip contains standard GSO named folders.")
        zf.close()
        return []

    extracted_objects = {}
    to_extract = []

    for m in members:
        if m.endswith("/"):
            continue
        for prefix, obj_name in matched_object_prefixes.items():
            if not m.startswith(prefix + "/"):
                continue
            rel_path = m[len(prefix) + 1 :]
            rel_parts = rel_path.split("/")

            if len(rel_parts) >= 2 and rel_parts[0] == "meshes":
                to_extract.append((m, obj_name, rel_parts[1:]))
            break

    log.info(f"Extracting {len(to_extract)} files directly to {GSO_DIR} …")

    for m, obj_name, rel_parts in tqdm(to_extract, desc="Extracting bottles", unit="file"):
        target_path = GSO_DIR.joinpath(obj_name, *rel_parts)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with zf.open(m) as source, open(target_path, "wb") as target:
                shutil.copyfileobj(source, target)
        except Exception as e:
            log.warning(f"  Failed to extract {m}: {e}")

        if obj_name not in extracted_objects:
            extracted_objects[obj_name] = GSO_DIR / obj_name

    zf.close()

    candidates = []
    for obj_name, folder in extracted_objects.items():
        primary = find_primary_mesh(folder)
        if primary is None:
            log.warning(f"No usable mesh found for {obj_name}")
            continue

        candidates.append(
            {
                "name": obj_name,
                "folder": folder,
                "primary": primary,
                "format": primary.suffix.lstrip(".").lower(),
            }
        )

    log.info(f"Matched by keyword: {len(matched_object_prefixes)}")
    log.info(f"  with usable mesh : {len(candidates)}")
    log.info(f"  no mesh (skipped): {len(matched_object_prefixes) - len(candidates)}")

    return candidates


def write_manifest(candidates: list[dict]) -> None:
    existing: set[str] = set()
    if MANIFEST.exists():
        with open(MANIFEST, newline="") as f:
            existing = {row["uid"] for row in csv.DictReader(f)}

    write_header = not MANIFEST.exists()
    ok = skip = 0

    with open(MANIFEST, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        if write_header:
            writer.writeheader()

        for c in candidates:
            uid = f"gso_{c['name']}"
            if uid in existing:
                skip += 1
                continue

            folder_size = sum(p.stat().st_size for p in c["folder"].rglob("*") if p.is_file())
            sha = sha256_file(c["primary"])

            writer.writerow(
                {
                    "uid": uid,
                    "source": "gso",
                    "source_id": c["name"],
                    "license": "CC-BY-4.0",
                    "attribution": f"Google Scanned Objects / {c['name']} (mirror: INRIA MegaPose)",
                    "original_format": c["format"],
                    "file_size_bytes": folder_size,
                    "sha256": sha,
                    "download_url": ZIP_URL,
                    "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "local_path": str(c["primary"]),
                }
            )
            ok += 1

    log.info(f"GSO manifest — added: {ok}  already present: {skip}")


def main():
    parser = argparse.ArgumentParser(description="Stage 1 — GSO bottle extraction")
    parser.add_argument(
        "--dry-run", action="store_true", help="Scan the zip and log accepts/rejects without extracting."
    )
    args = parser.parse_args()

    log.info("=== Stage 1 — GSO download (v5 — models_orig + curated allowlist) ===")

    if args.dry_run and ZIP_DEST.exists():
        log.info("Dry-run mode: skipping preflight/download, scanning local zip only.")
    else:
        expected_size = preflight()
        if expected_size is None:
            log.error("Preflight failed; check network / URL.")
            return
        if not download_zip(expected_size):
            log.error("Download step failed — aborting.")
            return

    candidates = extract_and_filter(dry_run=args.dry_run)
    if args.dry_run:
        log.info("Dry-run done. No files extracted.")
        return
    if not candidates:
        log.warning("No bottle folders found inside the zip.")
        return

    write_manifest(candidates)

    final_count = len(list(GSO_DIR.iterdir()))
    log.info(f"Bottles successfully installed in {GSO_DIR}: {final_count}")
    log.info("Done.")


if __name__ == "__main__":
    main()
