#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_splits.py -- protocol-driven train/val/test split (Nindel 2023 reproduction).

PROTOCOL (paper Sec 4 standard, as specified):
  * TEST set    = every block that HAS an oblique-cut photo (cut*_col.png).
                  The six face photos of a test block ARE valid observations;
                  the oblique-cut photo is EVAL-ONLY (never a fitting input).
  * TRAIN / VAL = all OTHER blocks, stratified BY WOOD SPECIES (材种). The
                  block-ID letter prefix is the species code (e.g. H, BW, SG),
                  so we split so every species is represented in BOTH train and
                  validation. Train = tuning / hyperparameter selection; Val =
                  held-out validation of those hyperparameters.
  * Cross-check: a block used for tuning/validation must NEVER be a test block
                  (the training sample list is checked against the test set).

Species inference: block dirs match ^[A-Z]{1,3}[0-9]{2}$ and contain all six
faces [A-F]_col.png. The leading letters = species. Non-block dirs (e.g. a stray
"New folder") are skipped and reported.

Outputs (into --out-dir, default "."):
  test_blocks.txt   oblique-cut blocks (== test_blocks.json when both exist)
  train_blocks.txt  training blocks (tuning)
  val_blocks.txt    validation blocks (species-stratified holdout)
  split_report.json counts, per-species breakdown, and overlap (leakage) checks

Usage:
  python gen_splits.py --src MokumeDataset            # run BEFORE split_obs_eval
  python gen_splits.py --src MokumeDataset --val-frac 0.25 --seed 1
"""
import argparse
import json
import os
import random
import re
import sys

BLOCK_RE = re.compile(r"^([A-Z]{1,3})(\d{2})$")
FACES = "ABCDEF"


def valid_block(src, b):
    """Return (species_code or None). None = not a usable block."""
    m = BLOCK_RE.match(b)
    if not m:
        return None
    d = os.path.join(src, b)
    if not os.path.isdir(d):
        return None
    if not all(os.path.exists(os.path.join(d, f"{f}_col.png")) for f in FACES):
        return None
    return m.group(1)


def has_oblique(src, b):
    d = os.path.join(src, b)
    return any(fn.startswith("cut") and fn.endswith("_col.png")
               for fn in os.listdir(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="MokumeDataset",
                    help="original block tree; must still contain the oblique-cut "
                         "photos (run gen_splits BEFORE split_obs_eval moves them)")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--test-blocks", default="test_blocks.json",
                    help="authoritative test list to cross-check against")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if not os.path.isdir(a.src):
        sys.exit(f"FATAL: --src {a.src} not found")

    dirs = sorted(d for d in os.listdir(a.src)
                  if os.path.isdir(os.path.join(a.src, d)))
    species = {}
    skipped = []
    for b in dirs:
        sp = valid_block(a.src, b)
        if sp is None:
            skipped.append(b)
        else:
            species[b] = sp

    # --- TEST = blocks with an oblique-cut photo (eval-only) ---
    test = sorted(b for b in species if has_oblique(a.src, b))
    if a.test_blocks and os.path.exists(a.test_blocks):
        ref = sorted(json.load(open(a.test_blocks))["test_blocks"])
        if ref != test:
            print(f"WARNING: oblique-cut test set ({len(test)}) != {a.test_blocks} "
                  f"({len(ref)}).")
            print("  only-in-data :", sorted(set(test) - set(ref)))
            print("  only-in-json :", sorted(set(ref) - set(test)))
        else:
            print(f"OK: oblique-cut test set == {a.test_blocks} ({len(test)} blocks)")

    # --- TRAIN / VAL = the rest, stratified by species ---
    testset = set(test)
    rest = [b for b in species if b not in testset]
    by_sp = {}
    for b in rest:
        by_sp.setdefault(species[b], []).append(b)
    rng = random.Random(a.seed)
    train, val, per_sp = [], [], {}
    for sp in sorted(by_sp):
        xs = sorted(by_sp[sp])
        rng.shuffle(xs)
        n_val = int(round(len(xs) * a.val_frac))
        if len(xs) >= 2:
            n_val = max(1, min(n_val, len(xs) - 1))   # keep both sides non-empty
        else:
            n_val = 0
        v, t = xs[:n_val], xs[n_val:]
        val += v
        train += t
        per_sp[sp] = {"total": len(xs), "train": len(t), "val": len(v)}
    train.sort()
    val.sort()

    # --- invariants (fail loudly on any leakage) ---
    S_train, S_val, S_test = set(train), set(val), set(test)
    assert not (S_train & S_val), "train/val overlap"
    assert not (S_train & S_test), "TRAIN/TEST overlap = LEAKAGE"
    assert not (S_val & S_test), "VAL/TEST overlap = LEAKAGE"
    assert S_train | S_val | S_test == set(species), "split does not cover all blocks"
    sp_all = set(species.values())
    miss = sp_all - {species[b] for b in train}
    assert not miss, f"species absent from train: {miss}"

    os.makedirs(a.out_dir, exist_ok=True)

    def w(name, xs):
        p = os.path.join(a.out_dir, name)
        with open(p, "w") as fh:
            fh.write("\n".join(xs) + ("\n" if xs else ""))

    w("test_blocks.txt", test)
    w("train_blocks.txt", train)
    w("val_blocks.txt", val)
    report = {
        "src": a.src,
        "species_code": "block-ID letter prefix (材种)",
        "test_rule": "block has an oblique-cut photo (cut*_col.png); eval-only",
        "n_blocks_valid": len(species),
        "skipped_non_block_dirs": skipped,
        "n_test": len(test), "n_train": len(train), "n_val": len(val),
        "val_frac": a.val_frac, "seed": a.seed,
        "per_species": per_sp,
        "leakage": {"train&test": sorted(S_train & S_test),
                    "val&test": sorted(S_val & S_test),
                    "train&val": sorted(S_train & S_val)},
    }
    with open(os.path.join(a.out_dir, "split_report.json"), "w") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)

    print(f"valid blocks={len(species)}  (skipped non-block dirs: {skipped})")
    print(f"TEST(oblique-cut)={len(test)}  TRAIN={len(train)}  VAL={len(val)}  "
          f"species={len(sp_all)}")
    print("per-species (train/val):")
    for sp in sorted(per_sp):
        d = per_sp[sp]
        print(f"  {sp:4s} total={d['total']:2d} train={d['train']:2d} val={d['val']:2d}")
    print(f"wrote test_blocks.txt / train_blocks.txt / val_blocks.txt / "
          f"split_report.json -> {a.out_dir}")
    print(f"LEAKAGE: train&test={report['leakage']['train&test'] or 'none'}  "
          f"val&test={report['leakage']['val&test'] or 'none'}")


if __name__ == "__main__":
    main()
