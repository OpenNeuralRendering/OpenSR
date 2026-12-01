# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame 0 (reset) of the two hiluma kernels on the GPU against the reference: input kernel vs hiluma.input_frame0
(checked equal to the PTX in the interpreter), output kernel fed with the NumPy pdl vs the interpreter's frame.
python -I test_hiluma.py [mode]"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hiluma_gpu as hg
from hiluma_gpu import hiluma
from job import Job
sys.path.insert(0, os.path.join(hg.ROOT, "ref-impl"))
from common import load_inputs, psnr, nv_frame, OUT as ROUT

mode = sys.argv[1] if len(sys.argv) > 1 else "quality"
inp = load_inputs("city", mode, 0)
rw, rh = inp["render"]
g = hiluma.geometry(rw, rh, 1920, 1080)
lut = np.load(os.path.join(ROUT, "pwin", "lut.npy"))
pdl = np.load(os.path.join(ROUT, "pwin", "pdl_city_%s_f0.npy" % mode)) if mode == "quality" else None

j = Job("th")
hg.kernels(j)
hg.state_buffers(j, g)
hg.frame_buffers(j, g, inp)
j.buf("x16", g["nh"] * g["nw"] * 16 * 2)
j.buf("pdl", data=np.ascontiguousarray(pdl, np.float16))
j.buf("lut", data=np.ascontiguousarray(lut, np.float16))
j.buf("out", g["oh"] * g["ow"] * 4 * 2)
hg.params(j, g, inp["jitter"], True, "f0")
hg.tables(j, g, 0, "rt0")
gin, gout = hg.grids(g)
j.begin()
j.dispatch("k_input", gin, "a:f0_pin", "a:rt0")
j.barrier()
j.dispatch("k_output", gout, "a:f0_pout", "a:rt0")
j.submit()
j.dump("x16")
j.dump("out")
j.run(verbose=True)
x16 = j.read("x16", np.float16, (g["nh"], g["nw"], 16))
ref = hiluma.input_frame0(inp, g, inp["jitter"])
d = np.abs(x16.astype(np.float32) - ref.astype(np.float32))
print("input: identical %.6f, max diff %.3g" % (np.mean(x16 == ref), d.max()))
out = j.read("out", np.float16, (g["oh"], g["ow"], 4))
ref = np.load(os.path.join(ROUT, "pwin", "k_city_%s_f0.npy" % mode))
d = np.abs(out[..., :3].astype(np.float32) - ref[..., :3].astype(np.float32))
print("output vs interpreter: PSNR %.2f dB, identical %.4f, max diff %.3g" % (psnr(out, ref), np.mean(np.all(out == ref, -1)), d.max()))
nv = nv_frame("city", mode, "K", 0)
print("output vs RTX 50: %.2f dB (interpreter %.2f dB)" % (psnr(out, nv), psnr(ref, nv)))
