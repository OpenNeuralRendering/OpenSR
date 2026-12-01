import os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_seq
from hiluma_gpu import hiluma
from common import load_inputs, psnr, OUT as ROUT
mode = "quality"
j, g = run_seq.build("v1", mode, 2, dumps=True)
j.run()
rd = lambda k, sh: j.read(k, np.float16, sh)
st = dict(chroma=rd("chroma_f0", (g["oh16"], g["ow16"], 4)), luma=rd("luma_f0", (2 * g["oh16"], 2 * g["ow16"], 1)),
          hidden=rd("hidden_f0", (g["nh"], g["nw"], 4)))
inp = load_inputs("city", mode, 1)
pdl = rd("pdl_f1", (g["nh"], g["nw"], 40))
lut = np.load(os.path.join(ROUT, "pwin", "lut.npy"))
r0, r1 = 10, 12
out, new = hiluma.run_output_state(inp, g, inp["jitter"], False, pdl, lut, st, rows=(r0, r1))
G = dict(out=rd("out1", (g["oh"], g["ow"], 4)), chroma=rd("chroma_f1", (g["oh16"], g["ow16"], 4)),
         luma=rd("luma_f1", (2 * g["oh16"], 2 * g["ow16"], 1)), hidden=rd("hidden_f1", (g["nh"], g["nw"], 4)))
R = dict(out=out, **new)
sl = dict(out=slice(16*r0,16*r1), chroma=slice(16*r0,16*r1), luma=slice(32*r0,32*r1), hidden=slice(4*r0,4*r1))
for k in G:
    a, b = G[k][sl[k]].astype(np.float32), R[k][sl[k]].astype(np.float32)
    d = np.abs(a - b)
    ys, xs, cs = np.nonzero(d > 1e-3)
    print(k, "max %.3g n>1e-3 %d" % (d.max(), len(ys)), list(zip(ys[:6] + sl[k].start, xs[:6], cs[:6])))
pickle.dump((G, R, st, pdl), open(os.path.join(ROUT, "gpu", "diag_f1.pkl"), "wb"))
