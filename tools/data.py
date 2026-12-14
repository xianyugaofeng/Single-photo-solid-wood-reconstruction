"""数据集准备工具：obs/eval 隔离 + 训练/验证/测试划分。

两个子命令共用一份数据布局约定，合并为一个模块以减少入口文件：
  isolate  --src <dir>  -> results/data/obs_eval/{obs,eval}
  splits   --src <dir>  -> results/data/splits/*.txt + split_report.json

注意 splits 必须在 isolate 之前运行：isolate 会把斜切面等 eval 资产移出块目录，
而 test 集的判定依据是斜切面照片是否存在。
"""
import argparse
import json
import os
import random
import re
import shutil
import sys

OBS_RE = re.compile(r"^[A-F]_col\.png$")
EVAL_RE = re.compile(r"^(cut\d+_col\.png|vol_ct\.npz|[A-F]_ann\.png)$")
BLOCK_RE = re.compile(r"^([A-Z]{1,3})(\d{2})$")
FACES = "ABCDEF"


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


def isolate(a):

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


def splits(a):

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("isolate", help="obs/eval 目录隔离")
    p.add_argument("--src", default="MokumeDataset")
    p.add_argument("--dst", default="results/data/obs_eval")
    p.add_argument("--blocks", nargs="*", default=None)
    p.add_argument("--link", action="store_true",
                   help="symlink faces instead of copying (saves 100+ MB/block)")
    p.add_argument("--copy-eval", action="store_true",
                   help="copy eval assets instead of moving them")
    p.add_argument("--dry", action="store_true")
    p.set_defaults(func=isolate)

    p = sp.add_parser("splits", help="train/val/test 划分（先于 isolate）")
    p.add_argument("--src", default="MokumeDataset",
                   help="original block tree; run splits BEFORE isolate")
    p.add_argument("--out-dir", default="results/data/splits")
    p.add_argument("--test-blocks", default="test_blocks.json")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=splits)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    main()
