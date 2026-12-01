# SPDX-License-Identifier: GPL-3.0-or-later
"""Registers of one thread of hiluma output (frame 1) on the GPU vs the interpreter, same inputs and state.
OSR_DBG=x,y python -I diag_regs.py"""
import os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_seq, ptx2glsl, hiluma_gpu as hg
from hiluma_gpu import hiluma
import emu
from common import load_inputs, OUT as ROUT
X, Y = map(int, os.environ["OSR_DBG"].split(","))
j, g = run_seq.build("v1", "quality", 2, dumps=True)
j.dump("dbg")
j.run()
names = ptx2glsl.translate.debug_names if hasattr(ptx2glsl.translate, "debug_names") else None
if names is None:
    src = [f for f in os.listdir(hg.PTX) if f.startswith(hg.KOUT + ".0x")][0]
    ptx2glsl.translate(open(os.path.join(hg.PTX, src)).read())
    names = ptx2glsl.translate.debug_names
gv = j.read("dbg", np.uint32)
rd = lambda k, sh: j.read(k, np.float16, sh)
st = dict(chroma=rd("chroma_f0", (g["oh16"], g["ow16"], 4)), luma=rd("luma_f0", (2 * g["oh16"], 2 * g["ow16"], 1)),
          hidden=rd("hidden_f0", (g["nh"], g["nw"], 4)))
inp = load_inputs("city", "quality", 1)
pdl = rd("pdl_f1", (g["nh"], g["nw"], 40))
lut = np.load(os.path.join(ROUT, "pwin", "lut.npy"))
cy = Y // 16
_, new = hiluma.run_output_state(inp, g, inp["jitter"], False, pdl, lut, st, rows=(cy, cy + 1))
# rerun just that CTA to read its registers
k = emu.load_kernel(emu.ptx_path(hg.KOUT))
import hiluma as H
from ptxemu import Texture, Surface
rw, rh, ow, oh = g["rw"], g["rh"], g["ow"], g["oh"]
P, L = 0x30000000, 0x38000000
params = H.output_params(g, inp["jitter"], False, P, L)
c = inp["color"].astype(np.float32)
mv = np.concatenate([inp["mv"].astype(np.float32), np.zeros((rh, rw, 2), np.float32)], -1)
d = inp["depth"].astype(np.float32)[..., None]
one = np.ones((1, 1, 4), np.float32)
tex = {H.H_COLOR: Texture(c), H.H_MV: Texture(mv), H.H_DEPTH: Texture(d),
       H.H_OHIST: Texture(st["chroma"].astype(np.float32), filt="linear", normalized=True),
       H.H_OHIST2: Texture(st["luma"].astype(np.float32), filt="linear", normalized=True),
       H.H_OEXP0: Texture(one, normalized=True), H.H_OEXP1: Texture(one, normalized=True)}
z = lambda a: np.zeros_like(a)
surf = {H.S_OUT0: Surface(z(st["chroma"]), "f16"), H.S_OUT1: Surface(z(st["luma"]), "f16"),
        H.S_OUT2: Surface(st["hidden"].copy(), "f16"), H.S_OUT: Surface(np.zeros((oh, ow, 4), np.float16), "f16")}
pdl_b = np.ascontiguousarray(pdl, np.float16).view(np.uint8).ravel().copy()
lut_b = np.ascontiguousarray(lut, np.float16).view(np.uint8).ravel().copy()
M = emu.Machine(k, params, (16, 16, 1), [(X // 16, Y // 16, 0)], gmem=[(P, pdl_b), (L, lut_b)], tex=tex, surf=surf)
M.run()
t = (Y % 16) * 16 + X % 16
nd = 0
for i, n in enumerate(names):
    pn = n.replace('r_', '%', 1).replace('_S_', '$')
    if pn not in M.R:
        continue
    iv = int(M.R[pn][t]) & 0xFFFFFFFF
    if pn.startswith('%p'):
        iv = int(bool(iv))
    if iv != int(gv[i]):
        fl = lambda v: np.uint32(v).view(np.float32)
        print(pn, "gpu %08x (%g) interp %08x (%g)" % (gv[i], fl(gv[i]), iv, fl(iv)))
        nd += 1
        if nd > 400:
            break
print("differing registers:", nd)
