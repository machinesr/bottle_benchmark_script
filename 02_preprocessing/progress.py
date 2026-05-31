"""
progress.py — print the per-source funnel after each preprocessing step
=======================================================================

Reads whichever step manifests exist in metadata/ and prints a per-source
counts table so we always know how many models survived each stage.

For multi-substep stages (e.g. 02a, 02b, ..., 02f), this prints ONE column
per stage and uses the latest substep manifest available. So step 2 shows
the count after the manual review (02f) if that exists, otherwise after
the auto stage (02), and so on.

Run after every preprocessing step:

    python scripts/02_preprocessing/progress.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


STEPS = [
    (
        "01 standardize",
        ["metadata/01_standardization.csv"],
    ),
    (
        "02 category",
        [
            "metadata/02_category_verification_manual.csv",
            "metadata/02_category_verification.csv",
        ],
    ),
    (
        "03 dedup",
        [
            "metadata/03_duplicates_final.csv",
            "metadata/03_duplicates.csv",
        ],
    ),
    (
        "04 components",
        [
            "metadata/04_components_applied.csv",
            "metadata/04_cleaning.csv",
        ],
    ),
    (
        "05 normalize",
        [
            "metadata/05e_redup.csv",
            "metadata/05_normalization.csv",
            "metadata/05a_normalization.csv",
        ],
    ),
    (
        "06 QC",
        [
            "metadata/06_quality_control_final.csv",
            "metadata/06_quality_control_final.csv",
            "metadata/06_quality_control.csv",
        ],
    ),
    (
        "07 classify",
        ["metadata/07_classification.csv"],
    ),
    (
        "08 render",
        ["metadata/08_rendering.csv"],
    ),
]

SOURCES = ["objaverse", "sketchfab", "shapenet", "thingiverse"]


def _kept_count(df: pd.DataFrame, source: str, step_label: str) -> int:
    """Count rows for `source` that are 'kept' (or all rows for step 7 which has no status)."""
    if "source" not in df.columns:
        return 0
    sub = df[df["source"] == source]

    if "status" not in df.columns:
        return int(len(sub))
    return int((sub["status"] == "kept").sum())


def _resolve_manifest(root: Path, candidates: list[str]) -> Path | None:
    for c in candidates:
        p = root / c
        if p.is_file():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."), help="project root (where 'metadata/' lives)")
    ap.add_argument(
        "--installed", default="3101,1498,498,7425", help="initial counts as objaverse,sketchfab,shapenet,thingiverse"
    )
    args = ap.parse_args()

    initial = dict(zip(SOURCES, [int(x) for x in args.installed.split(",")]))

    table: dict[str, dict[str, int]] = {s: {"00 installed": initial[s]} for s in SOURCES}
    used_manifest: dict[str, str] = {"00 installed": "(initial counts)"}

    last_step = "00 installed"
    for step_label, candidates in STEPS:
        path = _resolve_manifest(args.root, candidates)
        if path is None:
            continue
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[warn] could not read {path}: {e}")
            continue
        for s in SOURCES:
            table[s][step_label] = _kept_count(df, s, step_label)
        used_manifest[step_label] = str(path.relative_to(args.root))
        last_step = step_label

    all_steps = ["00 installed"] + [s for s, _ in STEPS if s in table[SOURCES[0]]]

    src_w = max(len(s) for s in SOURCES + ["TOTAL"]) + 1
    col_w = max(max(len(s) for s in all_steps), 8) + 1

    header = f"{'source':<{src_w}}"
    for s in all_steps:
        header += f"{s:>{col_w}}"
    header += f"{'lost':>8}{'% kept':>9}"
    print()
    print(header)
    print("-" * len(header))

    totals: dict[str, int] = {s: 0 for s in all_steps}
    for src in SOURCES:
        line = f"{src:<{src_w}}"
        for step in all_steps:
            v = table[src].get(step, "")
            line += f"{v:>{col_w}}" if v == "" else f"{v:>{col_w}d}"
            if isinstance(v, int):
                totals[step] += v
        installed = table[src]["00 installed"]
        latest = table[src].get(last_step, installed)
        lost = installed - latest if isinstance(latest, int) else 0
        pct = 100.0 * latest / installed if installed > 0 and isinstance(latest, int) else 0
        line += f"{lost:>8d}{pct:>8.1f}%"
        print(line)

    print("-" * len(header))
    line = f"{'TOTAL':<{src_w}}"
    for step in all_steps:
        line += f"{totals[step]:>{col_w}d}"
    installed_t = sum(table[s]["00 installed"] for s in SOURCES)
    latest_t = sum(table[s].get(last_step, table[s]["00 installed"]) for s in SOURCES)
    lost_t = installed_t - latest_t
    pct_t = 100.0 * latest_t / installed_t if installed_t > 0 else 0
    line += f"{lost_t:>8d}{pct_t:>8.1f}%"
    print(line)
    print()
    print(f"latest step: {last_step}")
    print()
    print("manifest sources:")
    for step in all_steps:
        print(f"  {step:<18s} <- {used_manifest.get(step, '(missing)')}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
