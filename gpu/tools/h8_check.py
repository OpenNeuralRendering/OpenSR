# SPDX-License-Identifier: GPL-3.0-or-later
"""RX 7000 port check: include/rrl_h8.glsl (E4M3 held as f16 / f32, codes by integer ops) against RDNA4's native E4M3
conversions (shaders/h8_check.comp, needs VK_EXT_shader_float8): f32 -> code and -> value on every sign and exponent with
random mantissas, all round-to-nearest ties and their neighbours; code word -> f16 on random words and every code in every
byte. python -I gpu/tools/h8_check.py   (needs out/gpu/build/Release/osr_run.exe)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from job import Job, spv, GPU

rng = np.random.default_rng(7)
bits = [rng.integers(0, 1 << 23, 4096, dtype=np.uint32) | (np.uint32(e) << 23) for e in range(1, 255)]
x = np.concatenate(bits).view(np.float32)
grid = np.array([s * m * 2.0 ** e for s in (1, -1) for e in range(-9, 9) for m in range(0, 16)], np.float64)
ties = np.concatenate([grid, grid + 2.0 ** -10, (grid[:-1] + grid[1:]) / 2])   # values, ties (most exact in f32)
tf = ties.astype(np.float32)
near = np.concatenate([np.nextafter(tf, np.float32(np.inf)), np.nextafter(tf, np.float32(-np.inf))])
words = np.concatenate([rng.integers(0, 1 << 32, 1 << 20, dtype=np.uint64).astype(np.uint32),
                        np.array([c << (8 * k) for c in range(256) for k in range(4)], np.uint32)])
x = np.concatenate([x, tf, near, np.array([0.0, -0.0, 448.0, 464.0, 1e30, -1e30], np.float32), words.view(np.float32)])
n = x.size
j = Job("h8check")
j.kernel("k", spv(os.path.join(GPU, "shaders", "h8_check.comp"), {}, "h8_check"))
j.buf("x", data=x)
j.buf("o", 24 * n)
j.begin()
j.dispatch("k", ((n + 63) // 64, 1, 1), "a:x", "a:o", "u:%d" % n)
j.submit()
j.dump("o")
j.run()
o = j.read("o", np.uint32).reshape(n, 6)
fin = np.isfinite(x)
w = x.view(np.uint32)
nan_code = np.zeros(n, bool)
for k in range(4):
    nan_code |= ((w >> (8 * k)) & 0x7F) == 0x7F
ok = True
for name, a, b, m in (("code", o[:, 0], o[:, 1], fin), ("value", o[:, 2], o[:, 3], fin), ("widen", o[:, 4], o[:, 5], ~nan_code)):
    bad = int(np.count_nonzero(a[m] != b[m]))
    ok &= bad == 0
    print("%-6s %d inputs, %d differ" % (name, int(m.sum()), bad))
print("H8 OK" if ok else "H8 FAILED")
