# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame 1 on the GPU vs the PTX interpreter fed with the GPU's own state (isolates the translated kernels from
the network and from the state). python -I diag_f1.py [mode] [rows]"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_seq
from hiluma_gpu import hiluma
from common import load_inputs, psnr, OUT as ROUT

mode = sys.argv[1] if len(sys.argv) > 1 else "quality"
j, g = run_seq.build("v1", mode, 2, dumps=True)
j.run()
rd = lambda k, sh: j.read(k, np.float16, sh)
st = dict(chroma=rd("chroma_f0", (g["oh16"], g["ow16"], 4)), luma=rd("luma_f0", (2 * g["oh16"], 2 * g["ow16"], 1)),
          hidden=rd("hidden_f0", (g["nh"], g["nw"], 4)))
inp = load_inputs("city", mode, 1)
x16 = hiluma.run_input_state(inp, g, inp["jitter"], False, st)
gx = rd("x16_f1", (g["nh"], g["nw"], 16))
d = np.abs(gx.astype(np.float32) - x16.astype(np.float32))
print("input f1: identical %.6f, max %.3g, n>1e-3 %d" % (np.mean(gx == x16), d.max(), (d > 1e-3).sum()), flush=True)
yy, xx, cc = np.nonzero(d > 1e-3)
print(list(zip(yy[:10], xx[:10], cc[:10])))
pdl = rd("pdl_f1", (g["nh"], g["nw"], 40))
lut = np.load(os.path.join(ROUT, "pwin", "lut.npy"))
r0, r1 = 10, 14
out, new = hiluma.run_output_state(inp, g, inp["jitter"], False, pdl, lut, st, rows=(r0, r1))
go = rd("out1", (g["oh"], g["ow"], 4))
a, b = go[16 * r0:16 * r1], out[16 * r0:16 * r1]
d = np.abs(a.astype(np.float32) - b.astype(np.float32))
print("output f1 rows %d..%d: PSNR %.2f, identical %.4f, max %.3g" % (r0, r1, psnr(a, b), np.mean(np.all(a == b, -1)), d.max()))
import pickle
pickle.dump((a, b, st, pdl, gx, x16), open(os.path.join(ROUT, "gpu", "diag_f1b.pkl"), "wb"))
dd = d.max(-1)
idx = np.argsort(dd.ravel())[::-1][:25]
for i in idx:
    y, x = np.unravel_index(i, dd.shape)
    print(y + 16 * r0, x, dd[y, x], a[y, x], b[y, x])
