# SPDX-License-Identifier: GPL-3.0-or-later
"""Network on the GPU vs ref-impl/pwin/layer.py (float64) on the frame-0 input of city <mode>.
python -I test_net.py [v1|fast] [mode] [frame]   (frame > 0: random-ish input from frame 0 with shifts of that frame)"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hiluma_gpu as hg
from hiluma_gpu import hiluma
import layer
from job import Job
from common import load_inputs, weights, OUT as ROUT

impl = sys.argv[1] if len(sys.argv) > 1 else "v1"
mode = sys.argv[2] if len(sys.argv) > 2 else "quality"
frame = int(sys.argv[3]) if len(sys.argv) > 3 else 0
inp = load_inputs("city", mode, 0)
rw, rh = inp["render"]
g = hiluma.geometry(rw, rh, 1920, 1080)
x16 = hiluma.input_frame0(inp, g, inp["jitter"])
T, _ = weights("K")
cache = os.path.join(ROUT, "gpu", "pdl_ref_%s_s%d.npy" % (mode, frame & 7))
if os.path.exists(cache):
    ref = np.load(cache)
else:
    t = time.time()
    ref = layer.network(T, x16.astype(np.float64), frame)
    np.save(cache, ref)
    print("numpy network %.1f s" % (time.time() - t))

j = Job("tn")
if impl == "v1":
    import net_v1
    net = net_v1.NetV1(j, T, g["nw"], g["nh"], x16="x16f", pdl="pdlf")
    j.buf("x16f", data=x16.astype(np.float32))
    j.buf("pdlf", g["nw"] * g["nh"] * 40 * 4)
else:
    import net_fast
    net = net_fast.NetFast(j, T, g["nw"], g["nh"], x16="x16", pdl="pdl")
    j.buf("x16", data=x16)
    j.buf("pdl", g["nw"] * g["nh"] * 40 * 2)
j.begin()
net.record(frame)
j.submit()
if impl == "v1":
    j.dump("pdlf", "pdl")
    j.run(verbose=True)
    out = j.read("pdl", np.float32, ref.shape)
else:
    j.dump("pdl", "pdl")
    j.run(verbose=True)
    out = j.read("pdl", np.float16, ref.shape).astype(np.float32)
d = np.abs(out - ref)
print("%s pdl vs numpy (frame %d shifts): max abs %.3g, max rel %.3g, rms %.3g, ref rms %.3g" % (
    impl, frame, d.max(), (d / (np.abs(ref) + 1e-2)).max(), np.sqrt(np.mean(d ** 2)), np.sqrt(np.mean(ref ** 2))))
f16 = np.abs(ref.astype(np.float16).astype(np.float32) - ref)
print("fp16 rounding of the reference itself: max abs %.3g, rms %.3g" % (f16.max(), np.sqrt(np.mean(f16 ** 2))))
