"""斜切面评测命令行入口：编排 LUT -> cube_vol -> 虚拟切面 -> 对比 -> 自检。"""
import argparse
import json
import os

import numpy as np

from data_utils.fields import assert_allowed_paths

from .config import (CUBE_AXIS_ORDER, DATASET_HWD, DEFAULT_CUBE_SIZE,
                     DEFAULT_Z_CHUNK, FACES, OBS_FACE, STATUS_MISSING_FIT,
                     STATUS_NAMES, plane_spec)
from data_utils.paths import INIT_DIR, INFER_DIR, OBLIQUE_DIR
from .compare import (diff_summary, load_real_cut, write_sample_outputs,
                      _savez_deterministic)
from .discover import discover_cut_assets, find_fit
from .luts import cuboid_face_luts, cut_luts, validate_luts
from .verify import axis_order_check, depth0_closure_check, index_roundtrip_check
from .volume import build_cube_vol, load_fit, sample_cut

# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Mokume cube_vol[z,x,y] cut validation")
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--init", default=INIT_DIR, help="*_init.npz 目录")
    ap.add_argument("--color", default=INFER_DIR, help="*_color.npz 目录")
    ap.add_argument("--out", default=OBLIQUE_DIR)
    ap.add_argument("--shared-fit", default=None,
                    help="声明一个反演结果供全部样本共用（不按样本估计）")
    ap.add_argument("--face", default=OBS_FACE, choices=list(FACES))
    ap.add_argument("--scope", default="cut-assets",
                    choices=("cut-assets", "all-blocks"))
    ap.add_argument("--cuts", default="all", choices=("all", "cut1", "cut2"))
    ap.add_argument("--cube-size", type=int, default=DEFAULT_CUBE_SIZE)
    ap.add_argument("--z-chunk", type=int, default=DEFAULT_Z_CHUNK)
    ap.add_argument("--deform", default="polished", choices=("polished", "init"))
    ap.add_argument("--fill", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    ap.add_argument("--save-volume", action="store_true",
                    help="额外落盘完整 cube_vol（体积较大，默认不落盘）")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    assert_allowed_paths([("dataset-root", a.dataset_root), ("init", a.init),
                             ("color", a.color), ("out", a.out), ("cwd", os.getcwd())])
    os.makedirs(a.out, exist_ok=True)
    fill = tuple(float(x) for x in a.fill)

    spec = plane_spec()
    spec["cube_vol_contract"]["shape"] = [a.cube_size] * 3
    spec["runtime"] = {"scope": a.scope, "cuts": a.cuts, "face": a.face,
                       "cube_size": a.cube_size, "z_chunk": a.z_chunk,
                       "deform": a.deform, "fill": list(fill),
                       "shared_fit": a.shared_fit}

    faces = cuboid_face_luts(DATASET_HWD)
    cuts = cut_luts(DATASET_HWD)
    lut_rep = validate_luts(faces, cuts)
    if not lut_rep["all_pass"]:
        raise RuntimeError("[lut] validation failed: " +
                           json.dumps(lut_rep["checks"], sort_keys=True))
    _savez_deterministic(os.path.join(a.out, "coordinate_luts.npz"),
                         **{f"face_{k}": v.astype(np.float32)
                            for k, v in faces.items()},
                         **{k: v.astype(np.float32) for k, v in cuts.items()},
                         spec_json=np.str_(json.dumps(spec, sort_keys=True,
                                                      ensure_ascii=False)))

    blocks, assets = discover_cut_assets(a.dataset_root, a.scope, a.cuts)
    if not assets:
        raise RuntimeError("[dataset] no cut assets discovered")
    if not a.quiet:
        print(f"[dataset] blocks={len(blocks)} cut_assets={len(assets)} "
              f"scope={a.scope}")

    # 共享模型：只装配一次 cube_vol；逐块模型：按名字缓存，避免重复装配
    cache = {}
    fit_of = {}
    missing = []
    for asset in assets:
        if a.shared_fit:
            name = a.shared_fit
        else:
            name = asset["block"] + a.face
        got = find_fit(a.init, a.color, name)
        if got is None:
            missing.append({"block": asset["block"], "cut_type": asset["cut_type"],
                            "expected_fit": name})
            fit_of[name] = None
        else:
            fit_of[name] = got
    if a.shared_fit and fit_of.get(a.shared_fit) is None:
        raise RuntimeError(f"[fit] --shared-fit {a.shared_fit} not found in "
                           f"{a.init} / {a.color}")

    samples = []
    pixels_total = 0
    pixels_visited = 0
    for idx, asset in enumerate(assets):
        name = a.shared_fit if a.shared_fit else asset["block"] + a.face
        got = fit_of[name]
        if got is None:
            # 缺反演结果：仍遍历全部 256x256 像素，整幅 status=4，不伪造颜色
            n = DATASET_HWD
            full = np.full((n, n), STATUS_MISSING_FIT, dtype=np.uint8)
            empty = {"color": np.tile(np.asarray(fill, np.float32), (n, n, 1)),
                     "sigma": np.zeros((n, n), np.float32),
                     "late": np.zeros((n, n), np.uint8),
                     "status": full,
                     "iz": np.zeros((n, n), np.int16),
                     "ix": np.zeros((n, n), np.int16),
                     "iy": np.zeros((n, n), np.int16)}
            srep = {"pixels_total": n * n,
                    "status_counts": {STATUS_NAMES[STATUS_MISSING_FIT]: n * n},
                    "valid_fraction": 0.0, "boundary_clip_pixels": 0,
                    "clip_happened": False,
                    "note": "no Sec 3.4 inversion result; full-frame status=4"}
            real_lut, real_photo = None, None
            if asset["photo"]:
                real_lut, real_photo = load_real_cut(asset["photo"], n, n)
            diff = diff_summary(empty["color"], real_lut, full) \
                if real_lut is not None else {"valid_pixels": 0,
                                             "valid_fraction": 0.0,
                                             "mae": None}
            paths, rep = write_sample_outputs(
                a.out, asset["block"], asset["cut_type"], empty, real_lut,
                real_photo, srep, diff, name, spec)
            samples.append(rep)
            pixels_total += n * n
            pixels_visited += n * n
            if not a.quiet:
                print(f"[{idx+1}/{len(assets)}] {asset['block']} "
                      f"{asset['cut_type']} MISSING_FIT -> status=4 full frame")
            continue

        if name not in cache:
            V = load_fit(got[0], got[1], a.deform)
            cube, cmeta = build_cube_vol(V, a.cube_size, a.z_chunk, fill)
            if a.save_volume:
                _savez_deterministic(
                    os.path.join(a.out, f"{name}_cube_vol.npz"),
                    color=cube["color"], sigma_t=cube["sigma"],
                    latewood=cube["late"], status=cube["status"],
                    spec_json=np.str_(json.dumps(cmeta, sort_keys=True)))
            cache[name] = (V, cube, cmeta)
            if not a.quiet:
                print(f"[cube_vol] {name} shape={list(cube['status'].shape)} "
                      f"axis={CUBE_AXIS_ORDER} valid={cmeta['valid_voxel_fraction']:.4f}")
        V, cube, cmeta = cache[name]
        lut = cuts[asset["cut_type"]]
        virt, srep = sample_cut(cube, lut, fill)
        real_lut, real_photo = None, None
        if asset["photo"]:
            real_lut, real_photo = load_real_cut(asset["photo"],
                                                 DATASET_HWD, DATASET_HWD)
        diff = diff_summary(virt["color"], real_lut, virt["status"]) \
            if real_lut is not None else {"valid_pixels": int((virt["status"] == 0).sum()),
                                         "valid_fraction": srep["valid_fraction"],
                                         "mae": None}
        paths, rep = write_sample_outputs(
            a.out, asset["block"], asset["cut_type"], virt, real_lut,
            real_photo, srep, diff, name, spec)
        rep["cube_vol_meta"] = cmeta
        samples.append(rep)
        pixels_total += srep["pixels_total"]
        pixels_visited += srep["pixels_total"]
        if not a.quiet:
            print(f"[{idx+1}/{len(assets)}] {asset['block']} {asset['cut_type']} "
                  f"valid={srep['valid_fraction']:.4f} "
                  f"boundary={srep['boundary_clip_pixels']} "
                  f"mae={diff.get('mae')}")

    # 对齐验证：LUT 往返、轴序、depth-0 闭环
    align = {"lut_validation": lut_rep,
             "index_roundtrip": index_roundtrip_check(a.cube_size),
             "axis_order": axis_order_check(cache, a.cube_size),
             "depth0_closure": depth0_closure_check(cache, faces["A"]),
             "all_pass": True}
    for k in ("index_roundtrip", "axis_order", "depth0_closure"):
        align["all_pass"] = align["all_pass"] and bool(align[k].get("pass", False))
    align["all_pass"] = align["all_pass"] and lut_rep["all_pass"]

    coverage = {
        "blocks_total": len(blocks),
        "cut_assets_total": len(assets),
        "cut_planes_rendered": len(samples),
        "pixels_total": pixels_total,
        "pixels_visited": pixels_visited,
        "pixels_skipped": 0,
        "all_256x256_pixels_covered": pixels_visited == pixels_total,
        "missing_fit_count": len(missing),
        "missing_fit": missing,
        "cut_types": sorted({s["cut_type"] for s in samples}),
        "blocks_with_ground_truth": sorted(
            {s["block"] for s in samples if s["outputs"].get("real_png")}),
    }
    report = {"spec": spec, "coverage": coverage,
              "alignment_verification": align, "samples": samples,
              "not_reproduced": [
                  "CT/photo registration (plane pose is hardcoded, not estimated)",
                  "DISTS / VGG-SWD2 (needs extra deps and foreground masks)",
                  "Sec 4.2 heterogeneous wavelength-dependent alpha (definition only)",
                  "multiple-scattering volume rendering"],
              "ALL_PASS": bool(align["all_pass"] and
                               coverage["all_256x256_pixels_covered"])}
    rp = os.path.join(a.out, "cube_volume_align_report.json")
    with open(rp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, sort_keys=True, indent=2, ensure_ascii=False)
    if not a.quiet:
        print(f"[report] {rp}")
        print(f"[coverage] cut_planes={len(samples)} pixels={pixels_visited}/"
              f"{pixels_total} missing_fit={len(missing)} "
              f"alignment_all_pass={align['all_pass']}")
        print("RESULT:", "ALL PASS" if report["ALL_PASS"] else "FAIL")
    return 0 if report["ALL_PASS"] else 1
