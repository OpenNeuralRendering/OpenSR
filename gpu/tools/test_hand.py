# SPDX-License-Identifier: GPL-3.0-or-later
"""Hand-written hiluma kernels against the translated PTX on the GPU, frame by frame over a sequence: the PTX path
drives the temporal state and the hand kernels run beside it on the same inputs (run_seq.build(hl="cmp")).
python -I test_hand.py [mode] [n_frames] [scene]"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_seq


def ulps(a, b):
    ia = a.view(np.int16).astype(np.int32)
    ib = b.view(np.int16).astype(np.int32)
    ia = np.where(ia < 0, -32768 - ia, ia)
    ib = np.where(ib < 0, -32768 - ib, ib)
    return np.abs(ia - ib)


def report(name, a, b):
    same = np.mean(a.view(np.uint16) == b.view(np.uint16))
    u = ulps(a, b)
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    d = d[np.isfinite(d)]
    print("  %-8s identical %.6f, max %d ulp, ulp>1 %.2e, max abs %.3g" % (name, same, u.max(), np.mean(u > 1),
                                                                         d.max() if d.size else 0), flush=True)
    return same


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "quality"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    scene = sys.argv[3] if len(sys.argv) > 3 else "city"
    j, g = run_seq.build("fast", mode, n, scene, hl="cmp")
    j.run()
    for f in range(n):
        print("frame %d" % f)
        a = j.read("x16_f%d" % f, np.float16, (g["nh"], g["nw"], 16))
        b = j.read("x16h_f%d" % f, np.float16, (g["nh"], g["nw"], 16))
        report("input", a, b)
        for c in range(4):
            report(" ch%d" % c, a[..., c::4], b[..., c::4])
        if "outh_f%d" % f in j.dumps:
            for k in ("out", "chroma", "luma", "hidden"):
                report(k, j.read("%s_f%d" % (k, f), np.float16), j.read("%sh_f%d" % (k, f), np.float16))
