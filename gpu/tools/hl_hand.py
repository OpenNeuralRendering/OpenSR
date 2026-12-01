# SPDX-License-Identifier: GPL-3.0-or-later
"""Parameter blocks of the hand-written hiluma kernels (gpu/shaders/hl_input.comp, hl_output.comp).

The values come from the same builders as the PTX path (ref-impl/pwin/hiluma.py: the structs the host fills), so
both paths see the same f32 constants; only the layout is ours. Buffer addresses are patched in by the job."""
import os, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hiluma_gpu as hg
from hiluma_gpu import hiluma
from job import spv

SH = os.path.join(os.path.dirname(HERE), "shaders")
IN_ADDR = dict(color=160, depth=168, mv=176, expo=184, chroma=192, hidden=200, x16=208)
IN_SIZE = 216
DINV = True         # reversed Z (the kit); tests of the depthreg variant set False


def kernels(job):
    job.kernel("hl_input", spv(os.path.join(SH, "hl_input.comp")))
    if os.path.exists(os.path.join(SH, "hl_output.comp")):
        job.kernel("hl_output", spv(os.path.join(SH, "hl_output.comp")))


def input_block(g, jitter, reset, dinv=None):
    dinv = DINV if dinv is None else dinv
    p = hiluma.input_params(g, jitter, reset, 0)
    f2 = lambda o: struct.unpack_from("<2f", p, o)
    i2 = lambda o: struct.unpack_from("<2i", p, o)
    rect = lambda o0, o1: (i2(o0)[0], i2(o0)[1], i2(o0)[0] + i2(o1)[0], i2(o0)[1] + i2(o1)[1])
    b = bytearray(IN_SIZE)
    struct.pack_into("<18f", b, 0, *f2(40), *f2(24), *f2(8), *f2(16), *f2(120), *f2(136), *f2(128), *f2(144), *f2(152))
    struct.pack_into("<f", b, 72, struct.unpack_from("<f", p, 160)[0])
    struct.pack_into("<i", b, 76, p[32])
    struct.pack_into("<12i", b, 80, *rect(72, 80), *rect(88, 96), *rect(104, 112))
    struct.pack_into("<8i", b, 128, g["nw"], g["rw"], g["ow16"], g["oh16"], g["nh"], int(dinv), 0, 0)
    return bytes(b)


def input_params(job, g, jitter, reset, tag, color="color", depth="depth", mv="mv32", expo="expo3", chroma="chroma0",
                 hidden="hidden", x16="x16"):
    job.buf(tag, data=input_block(g, jitter, reset))
    for k, v in dict(color=color, depth=depth, mv=mv, expo=expo, chroma=chroma, hidden=hidden, x16=x16).items():
        job.patch(tag, IN_ADDR[k], v)


def grid_input(g):
    return hg.grids(g)[0]


OUT_ADDR = dict(color=224, depth=232, mv=240, expo=248, chroma=256, luma=264, pdl=272, lut=280, chroma_o=288,
                luma_o=296, hidden_o=304, out=312)
OUT_SIZE = 320


def output_block(g, jitter, reset, dinv=None):
    dinv = DINV if dinv is None else dinv
    p = hiluma.output_params(g, jitter, reset, 0, 0)
    f2 = lambda o: struct.unpack_from("<2f", p, o)
    i2 = lambda o: struct.unpack_from("<2i", p, o)
    h = lambda o: float(np.frombuffer(p[o:o + 2], np.float16)[0])
    b = bytearray(OUT_SIZE)
    struct.pack_into("<18f", b, 0, *f2(0), *f2(8), *f2(16), *f2(40), *f2(48), *f2(64), *f2(144), *f2(152), *f2(160))
    struct.pack_into("<4f", b, 72, *struct.unpack_from("<4f", p, 168))
    struct.pack_into("<2i", b, 88, p[32], int(dinv))
    assert p[88:92] == b"\0\0\0\0"      # debug colour / no-inverse-tonemap variants are not written
    struct.pack_into("<12i", b, 96, *i2(96), *i2(104), *i2(112), *i2(120), *i2(208), *i2(216))
    struct.pack_into("<4i", b, 144, *i2(128), *i2(136))
    struct.pack_into("<8i", b, 160, *i2(80), g["rw"], g["ow"], g["ow16"], g["oh16"], 0, 0)
    struct.pack_into("<8f", b, 192, h(184), h(186), h(188), h(190), h(192), 0, 0, 0)
    return bytes(b)


def output_params(job, g, jitter, reset, tag, cur, color="color", depth="depth", mv="mv32", expo="expo3", pdl="pdl",
                  lut="lut", out="out", sfx=""):
    """cur: state index read (chroma<cur>, luma<cur>); writes chroma/luma<1-cur>, hidden (with suffix sfx)."""
    job.buf(tag, data=output_block(g, jitter, reset))
    row = hiluma.lut_row(g)
    d = dict(color=color, depth=depth, mv=mv, expo=expo, chroma="chroma%d" % cur, luma="luma%d" % cur, pdl=pdl,
             chroma_o="chroma%d%s" % (1 - cur, sfx), luma_o="luma%d%s" % (1 - cur, sfx), hidden_o="hidden" + sfx,
             out=out)
    for k, v in d.items():
        job.patch(tag, OUT_ADDR[k], v)
    job.patch(tag, OUT_ADDR["lut"], lut, (row << 11) * 16)


def grid_output(g):
    return hg.grids(g)[1]


def tile_ok(g, jitter):
    """The hand output kernel needs the render footprint of a 16x16 tile (+4 each side) <= 24 texels: render <= output."""
    sx, sy = g["rw"] / g["ow"], g["rh"] / g["oh"]
    return max(sx, sy) <= 1.0
