# SPDX-License-Identifier: GPL-3.0-or-later
"""Precision study: frame 0 of city <mode> with some layers run by the FP32 v1 kernels and the rest by the fast
ones (activations f32 between layers, OSR_ACT32), PSNR against NumPy and the RTX 50.
python -I test_hybrid.py <mode> <layer,layer,...|none>"""
import os, sys
os.environ["OSR_ACT32"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hiluma_gpu as hg
from hiluma_gpu import hiluma
import layer, net_v1, net_fast
from job import Job, spv
from common import load_inputs, weights, nv_frame, psnr, OUT as ROUT

mode = sys.argv[1]
v1set = set() if sys.argv[2] == "none" else set(sys.argv[2].split(","))
T, _ = weights("K")
inp = load_inputs("city", mode, 0)
rw, rh = inp["render"]
g = hiluma.geometry(rw, rh, 1920, 1080)
lut = np.load(os.path.join(ROUT, "pwin", "lut.npy"))
j = Job("hy")
hg.kernels(j)
hg.state_buffers(j, g)
hg.frame_buffers(j, g, inp)
j.buf("x16", g["nh"] * g["nw"] * 16 * 2)
j.buf("x16f", g["nh"] * g["nw"] * 16 * 4)
j.buf("pdl", g["nh"] * g["nw"] * 40 * 2)
j.buf("pdlf", g["nh"] * g["nw"] * 40 * 4)
j.buf("lut", data=np.ascontiguousarray(lut, np.float16))
j.buf("out", g["oh"] * g["ow"] * 4 * 2)
F = net_fast.NetFast(j, T, g["nw"], g["nh"])
V = net_v1.NetV1(j, T, g["nw"], g["nh"], x16="x16f", pdl="pdlf")
j.kernel("ref_cvt", spv(os.path.join(net_v1.SH, "ref_cvt.comp")), 32)
hg.params(j, g, inp["jitter"], True, "p0")
hg.tables(j, g, 0, "rt0")
gin, gout = hg.grids(g)
j.begin()
j.dispatch("k_input", gin, "a:p0_pin", "a:rt0")
j.barrier()
nx = g["nh"] * g["nw"] * 16
j.dispatch("ref_cvt", (-(-nx // 256),), "a:x16", "a:x16f", "i:%d" % nx, "i:0")
j.barrier()
sh = layer.shifts(0)
sz = F.sz
src = None
for name in net_v1.ENC:
    prefix, H, Cin, Cout, kind = layer.LAYERS[name]
    w, h = sz[name]
    if name in v1set:
        V.block(name, *sh[name], src or "x16f", 1 if name == "enc0" else 0)
        j.copy("f_%s_y" % name, name + "_y")
        V.linear(name + "_y", name + ".wm", name + ".bm", None, None, "f_%s_pool" % name, 4 * Cin, Cout,
                 w // 2, h // 2, w, 0, 0, Cin, w // 2, Cout, 0, 8)
    else:
        F.block(name, *sh[name], src or "x16", 1 if name == "enc0" else 0)
        F.fc("f_%s_y" % name, name + ".wm", name + ".bm", "f_%s_pool" % name, 4 * Cin, Cout, Cout,
             w // 2, h // 2, w, Cin, Cout, 1, 0)
    src = "f_%s_pool" % name
if "dec5" in v1set:
    V.block("dec5", *sh["dec5"], src, 0)
    j.copy("f_dec5_y", "dec5_y")
else:
    F.block("dec5", *sh["dec5"], src, 0)
src = "f_dec5_y"
for name, enc in net_v1.DEC:
    prefix, H, Cin, Cout, kind = layer.LAYERS[name]
    w, h = sz[name]
    if name in v1set:
        V.linear(src, name + ".wu", name + ".bu", None, None, "f_%s_u" % name, Cin, 4 * Cout, w // 2, h // 2,
                 w // 2, 0, 0, Cin, 2 * (w // 2), Cout, 0, 16)
        V.block(name, *sh[name], "f_%s_u" % name, 2, skip="f_%s_y" % enc)
        j.copy("f_%s_y" % name, name + "_y")
    else:
        F.fc(src, name + ".wu", name + ".bu", "f_%s_u" % name, Cin, 4 * Cout, 4 * Cout, w // 2, h // 2,
             w // 2, Cin, Cout, 0, 1)
        F.block(name, *sh[name], "f_%s_u" % name, 2, skip="f_%s_y" % enc)
    src = "f_%s_y" % name
w, h = sz["dec0"]
if "pdl" in v1set:
    V.linear("f_dec0_y", "dec0.wp", "dec0.bp", None, None, "pdlf", 32, 40, w, h, w, 0, 0, 32, w, 40, 0, 0)
    npd = g["nh"] * g["nw"] * 40
    j.dispatch("ref_cvt", (-(-npd // 256),), "a:pdlf", "a:pdl", "i:%d" % npd, "i:1")
    j.barrier()
else:
    F.fc("f_dec0_y", "dec0.wp", "dec0.bp", "pdl", 32, 48, 40, w, h, w, 32, 40, 0, 0)
j.dispatch("k_output", gout, "a:p0_pout", "a:rt0")
j.submit()
j.dump("out")
j.dump("pdl")
j.run()
out = j.read("out", np.float16, (g["oh"], g["ow"], 4))
pdl = j.read("pdl", np.float16, (g["nh"], g["nw"], 40)).astype(np.float32)
ref = np.load(os.path.join(ROUT, "gpu", "pdl_ref_%s_s0.npy" % mode)) if mode == "quality" else None
nv = nv_frame("city", mode, "K", 0)
msg = "%s v1=%s: vs RTX %.2f dB" % (mode, sorted(v1set) or "-", psnr(out, nv))
if ref is not None:
    msg += ", pdl rms err %.3g" % np.sqrt(np.mean((pdl - ref) ** 2))
print(msg)
