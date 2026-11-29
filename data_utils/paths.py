"""项目内数据路径解析。

集中处理“面照片在哪、init/color/polished npz 叫什么”，避免 phase_c、
board_place_paper、run.py 各自硬编码目录布局。
"""
import os


def project_root():
    """返回仓库根目录（data_utils 的上一级）。"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def init_npz_path(init_dir, name):
    return os.path.join(init_dir, f"{name}_init.npz")


def polished_npz_path(out_dir, name):
    return os.path.join(out_dir, f"{name}_polished.npz")


def color_npz_path(out_dir, name):
    return os.path.join(out_dir, f"{name}_color.npz")


def infer_name(photo_path):
    """从面照片路径推断 <BLOCK><FACE> 名称（支持 <BLOCK>/<FACE>_col.png）。"""
    p = os.path.abspath(photo_path)
    stem = os.path.splitext(os.path.basename(p))[0]
    if stem.endswith("_col"):
        stem = stem[:-4]
    if len(stem) == 1 and stem in "ABCDEF":
        return os.path.basename(os.path.dirname(p)) + stem
    return stem


def resolve_face(data_dir, name):
    """在项目支持的多种目录布局下定位彩色面照片。

    用途：Eq.6 的参考图 J 必须是原始彩色照片；detect_init 只把 .convert("L")
    灰度版存进 npz 的 'J'，Stage 2 必须回到彩色源图，否则输出恒灰。
    作用：按 ./data/<NAME>.png、<F>_col.png、<BLOCK>/<F>_col.png 等候选顺序
    返回第一个存在的路径；找不到返回 None。
    论文联系：Eq.6/7 的 J 与 I 都是彩色（Fig.8 第 1 行）；检测阶段用亮度/V
    通道是 Sec 4.3 的忠实做法，但颜色重建不能停在灰度投影上。
    绝不返回 *_ann.png / *_arl.png（它们是灰度标签，不是外观照片）。
    """
    face = name[-1] if name and name[-1] in "ABCDEF" else None
    block = name[:-1] if face else None
    cands = [os.path.join(data_dir, f"{name}.png")]
    if face:
        cands += [os.path.join(data_dir, f"{face}_col.png"),
                  os.path.join(data_dir, f"{face}.png")]
    if block:
        cands += [os.path.join(data_dir, block, f"{face}_col.png"),
                  os.path.join(data_dir, block, f"{face}.png"),
                  os.path.join(data_dir, block, f"{name}.png")]
    for c in cands:
        if os.path.exists(c):
            return c
    return None
