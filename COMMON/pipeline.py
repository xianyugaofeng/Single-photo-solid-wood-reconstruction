"""Nindel 2023 三阶段推理编排。"""
import os

from data_utils.paths import (color_npz_path, init_npz_path,
                              polished_npz_path)
from .board_orientation import BoardEstimator
from .color_texture import ColorReconstructor
from .data_instance import DataInstance
from .growth_field import PhasePolisher
from .params import (BoardParams, ColorParams, GaborParams, ImageParams,
                     PolishParams, WalkParams)
from .ring_detection import RingDetector


class InferencePipeline:
    def __init__(self, image=None, gabor=None, walk=None, board=None,
                 polish=None, color=None, device="auto"):
        self.image = image or ImageParams()
        self.gabor = gabor or GaborParams()
        self.walk = walk or WalkParams()
        self.board_params = board or BoardParams()
        self.polish_params = polish or PolishParams()
        self.color_params = color or ColorParams()
        self.device = device

    def detect(self, name, photo_path):
        inst = DataInstance.from_photo(name, photo_path, self.image)
        RingDetector(self.gabor, self.walk, self.image,
                     self.device).detect(inst)
        BoardEstimator(self.board_params).estimate(inst)
        return inst

    def board(self, name, init_path):
        inst = DataInstance.from_init(name, init_path)
        BoardEstimator(self.board_params).estimate(inst)
        return inst

    def infer(self, inst, data_dir=".", out_dir="results/infer"):
        PhasePolisher(self.polish_params,
                      self.device).polish(inst)
        inst.save_polished(polished_npz_path(out_dir, inst.name))
        ColorReconstructor(self.color_params,
                           self.device).reconstruct(
                               inst, data_dir=data_dir, out_dir=out_dir)
        inst.save_color(color_npz_path(out_dir, inst.name))
        return inst

    def run(self, name, photo_path=None, init_path=None, out_dir="results/infer",
            data_dir=".", detect=True):
        os.makedirs(out_dir, exist_ok=True)
        if detect:
            inst = self.detect(name, photo_path)
            inst.save_init(init_path or init_npz_path(out_dir, name))
        else:
            inst = DataInstance.from_init(name, init_path)
        return self.infer(inst, data_dir=data_dir, out_dir=out_dir)
