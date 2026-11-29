"""论文复现用的固定数据常量。

PAPER_W/PAPER_H 是论文 Sec 4 的目标分辨率（p=q=80 的 161x161 patch 基准）；
BORDER 是卷积 padding 伪影的排除边界。
"""

PAPER_W = 750
PAPER_H = 735
BORDER = 8

FACE_LETTERS = "ABCDEF"
