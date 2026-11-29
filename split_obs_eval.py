#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
split_obs_eval.py -- filesystem-level isolation of observed faces from test assets.

PROBLEM. A block directory contains both
    OBSERVABLE  : A_col.png .. F_col.png          (the six faces we may fit on)
    TEST-ONLY   : cut1_col.png / cut2_col.png    (oblique cut photo, destructive)
                  vol_ct.npz                     (CT voxel ground truth)
                  A_ann.png .. F_ann.png         (manual ring annotation, EVAL)
The oblique cut and the CT are the evaluation targets. If they sit in the same
folder as the faces, nothing structurally stops the fitting code from reading
them, and a single accidental glob is silent data contamination.

SOLUTION. Split into two trees; the fitting pipeline is only ever pointed at
obs/, and this script verifies that invariant:

    obs/<BLOCK>/   A_col.png .. F_col.png         (hardlink or symlink)
    eval/<BLOCK>/  cut*_col.png, vol_ct.npz, *_ann.png

    * eval assets are MOVED by default (or COPIED with --copy-eval, leaving the
      source dataset intact -- use this when you want to keep MokumeDataset as-is)
    * obs/ is then asserted to contain nothing but [A-F]_col.png
    * fitting entry points (1_detect_rings.py / run.py) point at obs/, never at eval/

Usage:
  python split_obs_eval.py --src MokumeDataset --dst obs_eval [--blocks H11 H18 ...]
                            [--link] [--dry]
"""
import argparse
import json
import os
import shutil
import sys

OBS_RE = __import__("re").compile(r"^[A-F]_col\.png$")
EVAL_RE = __import__("re").compile(r"^(cut\d+_col\.png|vol_ct\.npz|[A-F]_ann\.png)$")


def place(src, dst, link):
    if os.path.exists(dst):
        return "exists"
    try:
        if link:
            os.symlink(os.path.abspath(src), dst)
            return "symlink"
        shutil.copy2(src, dst)
        return "copy"
    except OSError:
        shutil.copy2(src, dst)
        return "copy-fallback"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="MokumeDataset")
    ap.add_argument("--dst", default="obs_eval")
    ap.add_argument("--blocks", nargs="*", default=None)
    ap.add_argument("--link", action="store_true",
                    help="symlink faces instead of copying (saves 100+ MB/block)")
    ap.add_argument("--copy-eval", action="store_true",
                    help="copy eval assets (cut*/vol_ct/*_ann) instead of moving "
                         "them, leaving the source dataset intact")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    blocks = sorted(d for d in os.listdir(a.src)
                    if os.path.isdir(os.path.join(a.src, d)))
    if a.blocks:
        blocks = [b for b in blocks if b in set(a.blocks)]

    obs_root = os.path.join(a.dst, "obs")
    eval_root = os.path.join(a.dst, "eval")
    report = {"obs_root": obs_root, "eval_root": eval_root, "blocks": {}}
    violations = []

    for b in blocks:
        sdir = os.path.join(a.src, b)
        odir = os.path.join(obs_root, b)
        edir = os.path.join(eval_root, b)
        moved_obs, moved_eval = [], []
        for fn in sorted(os.listdir(sdir)):
            sp = os.path.join(sdir, fn)
            if not os.path.isfile(sp):
                continue
            if OBS_RE.match(fn):
                if not a.dry:
                    os.makedirs(odir, exist_ok=True)
                    place(sp, os.path.join(odir, fn), a.link)
                moved_obs.append(fn)
            elif EVAL_RE.match(fn):
                if not a.dry:
                    os.makedirs(edir, exist_ok=True)
                    dstp = os.path.join(edir, fn)
                    if a.copy_eval:
                        shutil.copy2(sp, dstp)   # keep source dataset intact
                    else:
                        shutil.move(sp, dstp)    # eval assets leave the face dir
                moved_eval.append(fn)
            else:
                violations.append(f"{b}/{fn}: not matched by either rule")
        # --- invariant: obs/ holds nothing but the six faces ---
        if not a.dry and os.path.isdir(odir):
            extra = [f for f in os.listdir(odir) if not OBS_RE.match(f)]
            if extra:
                violations.append(f"obs/{b}: unexpected {extra}")
        report["blocks"][b] = {"obs": moved_obs, "eval": moved_eval}

    if not a.dry:
        with open(os.path.join(a.dst, "split_report.json"), "w") as fh:
            json.dump(report, fh, indent=1)

    n_obs = sum(len(v["obs"]) for v in report["blocks"].values())
    n_eval = sum(len(v["eval"]) for v in report["blocks"].values())
    print(f"blocks={len(report['blocks'])} faces->{obs_root} ({n_obs})  "
          f"eval-assets->{eval_root} ({n_eval})")
    with_cut = [b for b, v in report["blocks"].items()
                if any(f.startswith("cut") for f in v["eval"])]
    print(f"blocks with an oblique cut photo (TEST SET): {len(with_cut)}")
    print("  " + " ".join(sorted(with_cut)))
    # per-block breakdown: a block dir with 0 faces is NOT a usable block (e.g.
    # data not uploaded yet, wrong location, or different file naming) -- say so
    # loudly instead of letting it pass silently.
    for b in sorted(report["blocks"]):
        v = report["blocks"][b]
        print(f"  {b}: obs={len(v['obs'])} eval={len(v['eval'])}")
    empty = [b for b, v in report["blocks"].items() if not v["obs"]]
    if empty:
        print(f"WARNING: {len(empty)} dir(s) under {a.src} yielded NO face files "
              f"(nothing to fit on): {' '.join(sorted(empty))}")
        print("  check: data not uploaded / wrong location / files not named "
              "[A-F]_col.png")
    if violations:
        print(f"\nVIOLATIONS ({len(violations)}):")
        for v in violations[:20]:
            print("  " + v)
        sys.exit(1)
    print("\nOK: obs/ contains only [A-F]_col.png; all oblique cuts and CT "
          "were moved out of the face directories.")
    print("Point the fitting pipeline at", obs_root, "-- never", eval_root)


if __name__ == "__main__":
    main()