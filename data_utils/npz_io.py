"""npz 读写：全仓库统一走这里，保证压缩格式与父目录创建一致。"""
import os

import numpy as np


def load_npz(path):
    """读取 npz（默认 allow_pickle=False，与现有数据契约一致）。"""
    return np.load(path)


def save_npz(path, **fields):
    """写 npz_compressed，并自动创建父目录；返回写出的路径。"""
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.savez_compressed(path, **fields)
    return path
