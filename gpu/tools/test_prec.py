# SPDX-License-Identifier: GPL-3.0-or-later
"""Precision of the reset frame in the runtime configuration (f16 activations between layers, hand hiluma kernels):
the whole network fast, or the last decoder (up + block) and the pdl head replaced by the FP32 v1 kernels on the
same f16 inputs. Frame 0 of every kit run (city performance / balanced / quality / dlaa, pan quality) against the
RTX 50. python -I test_prec.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_seq, net_fast, net_v1, layer
from job import spv
from common import nv_frame, psnr, weights

T, _ = weights("K")
orig_record = net_fast.NetFast.record


def record_prec(self, frame):
    """fast up to dec1, then dec0 (up + block) and pdl in FP32 (v1) from the f16 activations."""
    j = self.j
    V = self.v1
    sh = layer.shifts(frame)
    src, mode = self.x16, 1
    for name in net_v1.ENC:
        prefix, H, Cin, Cout, kind = layer.LAYERS[name]
        w, h = self.sz[name]
        self.block(name, *sh[name], src, mode)
        self.fc("f_%s_y" % name, name + ".wm", name + ".bm", "f_%s_pool" % name, 4 * Cin, Cout, Cout, w // 2, h // 2, w, Cin, Cout, 1, 0)
        src, mode = "f_%s_pool" % name, 0
    self.block("dec5", *sh["dec5"], src, 0)
    src = "f_dec5_y"
    for name, enc in net_v1.DEC[:-1]:
        prefix, H, Cin, Cout, kind = layer.LAYERS[name]
        w, h = self.sz[name]
        self.fc(src, name + ".wu", name + ".bu", "f_%s_u" % name, Cin, 4 * Cout, 4 * Cout, w // 2, h // 2, w // 2, Cin, Cout, 0, 1)
        self.block(name, *sh[name], "f_%s_u" % name, 2, skip="f_%s_y" % enc)
        src = "f_%s_y" % name
    w, h = self.sz["dec0"]
    for b, n in (("f_dec1_y", (w // 2) * (h // 2) * 64), ("f_enc0_y", w * h * 32)):
        j.dispatch("ref_cvt", (-(-n // 256),), "a:" + b, "a:" + b + "32", "i:%d" % n, "i:0")
    j.barrier()
    V.linear("f_dec1_y32", "dec0.wu", "dec0.bu", None, None, "dec0_u", 64, 128, w // 2, h // 2, w // 2, 0, 0, 64, 2 * (w // 2), 32, 0, 16)
    V.block("dec0", *sh["dec0"], "dec0_u", 2, skip="f_enc0_y32")
    V.linear("dec0_y", "dec0.wp", "dec0.bp", None, None, "pdlf", 32, 40, w, h, w, 0, 0, 32, w, 40, 0, 0)
    n = self.sz["dec0"][0] * self.sz["dec0"][1] * 40
    j.dispatch("ref_cvt", (-(-n // 256),), "a:pdlf", "a:" + self.pdl, "i:%d" % n, "i:1")
    j.barrier()


orig_init = net_fast.NetFast.__init__


def init_prec(self, job, T, W0, H0, x16="x16", pdl="pdl"):
    orig_init(self, job, T, W0, H0, x16, pdl)
    self.v1 = net_v1.NetV1(job, T, W0, H0)
    job.kernel("ref_cvt", spv(os.path.join(net_v1.SH, "ref_cvt.comp")), 32)
    w, h = self.sz["dec0"]
    job.buf("f_dec1_y32", (w // 2) * (h // 2) * 64 * 4)
    job.buf("f_enc0_y32", w * h * 32 * 4)
    job.buf("pdlf", w * h * 40 * 4)


if __name__ == "__main__":
    runs = [("city", m) for m in ("performance", "balanced", "quality", "dlaa")] + [("pan", "quality")]
    res = {}
    for prec in (False, True):
        if prec:
            net_fast.NetFast.__init__, net_fast.NetFast.record = init_prec, record_prec
        for scene, mode in runs:
            j, g = run_seq.build("fast", mode, 1, scene, hl="hand")
            j.run()
            out = j.read("out0", np.float16, (g["oh"], g["ow"], 4))
            nv = nv_frame(scene, mode, "K", 0)
            res[(prec, scene, mode)] = psnr(out, nv) if nv is not None else float("nan")
    for scene, mode in runs:
        a, b = res[(False, scene, mode)], res[(True, scene, mode)]
        print("%s %-11s frame 0 vs RTX 50: fast %.2f dB, dec0+pdl FP32 %.2f dB (%+.2f)" % (scene, mode, a, b, b - a))
