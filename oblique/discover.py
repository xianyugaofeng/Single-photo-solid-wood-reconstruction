"""数据集斜切面资产枚举与反演结果定位。"""
import os

from .config import CUT_TYPES

# ------------------------------------------------------------------ discovery
def discover_cut_assets(dataset_root, scope="cut-assets", cut_filter="all"):
    """枚举数据集里全部 cut 资产；scope=all-blocks 时补齐全块两种切型。"""
    if not os.path.isdir(dataset_root):
        raise RuntimeError(f"[dataset] not a directory: {dataset_root}")
    blocks = sorted(d for d in os.listdir(dataset_root)
                    if os.path.isdir(os.path.join(dataset_root, d)))
    assets = []
    for b in blocks:
        bd = os.path.join(dataset_root, b)
        for ct in CUT_TYPES:
            if cut_filter != "all" and ct != cut_filter:
                continue
            photo = os.path.join(bd, ct + "_col.png")
            has = os.path.isfile(photo)
            if scope == "cut-assets" and not has:
                continue
            assets.append({"block": b, "cut_type": ct,
                           "photo": photo if has else None})
    return blocks, assets


def find_fit(init_dir, color_dir, name):
    ip = os.path.join(init_dir, f"{name}_init.npz")
    cp = os.path.join(color_dir, f"{name}_color.npz")
    return (ip, cp) if (os.path.isfile(ip) and os.path.isfile(cp)) else None
