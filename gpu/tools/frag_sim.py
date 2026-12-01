# SPDX-License-Identifier: GPL-3.0-or-later
"""RX 7000 port check: shaders/frag_sim.comp runs include/osr_frag.glsl's OSR_GFX11 moves on arrays laid out as RDNA3 lays
out its 16x16 wave32 fragments (OpenRR's rr_probe layout on two RX 7900 XTX: accumulator element j = row 2 j + h, A
element i = (l % 16, i), B element i = (i, l % 16)), and as controls RDNA4's moves on RDNA3's map (must fail) and on
RDNA4's own map (must pass). python -I gpu/tools/frag_sim.py   (needs out/gpu/build/Release/osr_run.exe)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from job import Job, spv, GPU

SRC = os.path.join(GPU, "shaders", "frag_sim.comp")


def lane_map(rdna3):
    m = np.zeros((3, 32, 16), np.uint32)
    for l in range(32):
        h, c = l >> 4, l & 15
        for i in range(16):
            if rdna3:
                m[0, l, i], m[1, l, i] = 16 * c + i, 16 * i + c
                m[2, l, i] = 16 * (2 * i + h) + c if i < 8 else 0
            elif i < 8:
                m[0, l, i], m[1, l, i], m[2, l, i] = 16 * c + 8 * h + i, 16 * (8 * h + i) + c, 16 * (8 * h + i) + c
    return m.reshape(-1)


def check(name, defines, rdna3):
    j = Job("fragsim")
    j.kernel("k", spv(SRC, defines, "frag_sim"))
    j.buf("o", 1792 * 4)
    j.buf("map", data=lane_map(rdna3))
    j.begin()
    j.dispatch("k", (1, 1, 1), "a:o", "a:map")
    j.submit()
    j.dump("o")
    j.run()
    o = j.read("o", np.float32)
    idx = np.arange(256, dtype=np.float32)
    rows = np.array([16 * (8 * (l >> 4) + i) + (l & 15) for l in range(32) for i in range(8)], np.float32)
    tests = {"CPB": (o[0:256], idx), "CPA": (o[256:512], (idx % 16) * 16 + idx // 16), "ROWS8": (o[512:768], rows),
             "ROWS8F": (o[768:1024], rows + 0.5), "PUTB": (o[1024:1280], idx),
             "PUTCF": (o[1280:1536], idx + 0.5), "BTOA": (o[1536:1792], (idx % 16) * 16 + idx // 16)}
    bad = [k for k, (got, want) in tests.items() if not np.array_equal(got, want)]
    print("%-28s %s" % (name, "right" if not bad else "WRONG: " + " ".join(bad)))
    return not bad


if __name__ == "__main__":
    ok = check("OSR_GFX11 on RDNA3's map", {"OSR_GFX11": 1, "NAB": 16}, True)
    ok &= check("OSR_GFX11 h8 on RDNA3's map", {"OSR_GFX11": 1, "NAB": 16, "RRL_H8": 1}, True)
    ok &= not check("RDNA4 moves on RDNA3's map", {"NAB": 16}, True)
    ok &= check("RDNA4 moves on RDNA4's map", {"NAB": 8}, False)
    print("FRAGSIM OK" if ok else "FRAGSIM FAILED")
