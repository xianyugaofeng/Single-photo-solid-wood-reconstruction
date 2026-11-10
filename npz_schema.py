#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""npz_schema.py -- Nindel 2023 复现的 npz 契约（集中定义）

以 ``sec34_version`` 为标记，把 init npz 与 color npz 的规范字段集统一落在一个
地方，供 ``phase_c`` / ``volume_validate`` 路由校验，避免各脚本重复硬编码字段名。

契约依赖（论文 Sec 3.4 -> 3.5 -> 3.6 的严格顺序）：
  * ``board_place_paper`` 产出 **init npz**（Sec 3.4 板位 + Sec 3.5 初值）。
  * ``phase_c`` **必须**消费 board_place 的板位输出
    (``pith_x/pith_y/x_translation/across/sec34_version``)，不重估 —— 论文
    Sec 3.4 固定板位、Sec 3.6 只优化 d(q)。这是 3.4->3.5 顺序依赖的硬固化点。
  * ``phase_c`` 产出 **color npz**（含 ``J_phi_resolved/valid_phase/s_grid/...``）。
  * ``volume_validate`` 消费 color npz 装配 3D 实体。

任何缺字段 / 版本不符都显式报错（ContractError），不静默兜底、不兼容旧 npz。
"""
import numpy as np
import board_place_paper as bp

# 链版本：板位判据链产物的幂等守卫标记（与 board_place_paper.SEC34_VERSION 同源）。
SEC34_VERSION = bp.SEC34_VERSION

# ---- init npz 规范字段（board_place_paper 产出，Sec 3.4/3.5） -------------------
# pith_x/pith_y : 树心 z 轴在切平面上的投影（Sec 3.4 step 1/2）
# x_translation : 切平面到树轴最短距离 h（Sec 3.4 step 3）
# across        : 相位场给出的全局环法向（Sec 3.2/3.6）
# sec34_version : 判据链版本守卫
# ring_width    : 径向尺度 T（px/环，相位解缠锚定）
# ring_scale    : 中位环距（= T，Sec 3.4 判据链定出）
# d_init        : Sec 3.5 初值变形场
# valid / J     : 可观测掩码 / 灰度照片（Sec 3.2 检测 + Sec 4.3 V 通道）
INIT_REQUIRED = (
    "pith_x", "pith_y", "x_translation", "across", "sec34_version",
    "ring_width", "ring_scale", "d_init", "valid", "J",
)

# ---- color npz 规范字段（phase_c 产出，Sec 3.6） -------------------------------
# pith / ring_w : Sec 3.4 板位（pith 投影 + 环尺度 T），由 init 透传、不重估
# x_translation / s_grid : Sec 3.4 切平面径向坐标 r = sqrt(h^2 + ((q-p).n)^2)
# sec34_version : 判据链版本守卫
# J_phi_resolved / valid_phase : 消歧后的参考相位（Sec 3.6/4.3 全局消解落盘）
# d             : Sec 3.6 抛光后的形变场
# c_lut / transitions / color_render / latewood : Sec 3.6 Stage2 颜色图
COLOR_REQUIRED = (
    "pith", "ring_w", "x_translation", "s_grid", "sec34_version",
    "J_phi_resolved", "valid_phase", "d", "c_lut", "transitions",
    "color_render", "latewood",
)


class ContractError(RuntimeError):
    """npz 契约不满足：缺字段 / 版本不符。"""


def _check(npz, required, label):
    missing = [k for k in required if k not in npz.files]
    if missing:
        raise ContractError(
            f"[{label}] npz 缺少契约字段 {missing}（Sec 3.4/3.5/3.6 规范）。"
            f"需重跑 board_place_paper / phase_c 后再消费。")
    try:
        v = int(np.asarray(npz["sec34_version"]).reshape(-1)[0])
    except Exception as exc:  # noqa: BLE001
        raise ContractError(
            f"[{label}] sec34_version 不可解析：{exc}") from exc
    if v != SEC34_VERSION:
        raise ContractError(
            f"[{label}] sec34_version={v} 与当前判据链 {SEC34_VERSION} 不符；"
            f"历史 npz 需全量重跑（无兼容回退）。")


def validate_init(path):
    """加载并校验 init npz（board_place_paper 产物）。返回 np.load 结果。"""
    z = np.load(path)
    _check(z, INIT_REQUIRED, "init")
    return z


def validate_init_obj(z):
    """校验【已加载】的 init npz 对象（np.load 结果），不重新读盘。

    供 phase_c 等已在作用域内持有 ``z`` 的消费者直接调用，避免重复读盘。
    固化 3.4->3.5 顺序依赖：phase_c 必须消费 board_place 的板位输出
    (pith_x/pith_y/x_translation/across/sec34_version)，不重估。
    """
    _check(z, INIT_REQUIRED, "init")
    return z


def validate_color(path):
    """加载并校验 color npz（phase_c 产物）。返回 np.load 结果。"""
    c = np.load(path)
    _check(c, COLOR_REQUIRED, "color")
    return c
