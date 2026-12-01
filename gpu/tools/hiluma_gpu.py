# SPDX-License-Identifier: GPL-3.0-or-later
"""The two hiluma kernels of preset K on the GPU (GLSL translated from the PTX by ptx2glsl.py, generated into
out/gpu/gen), with the same parameter structs and resources as ref-impl/pwin/hiluma.py."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ref-impl"))
sys.path.insert(0, os.path.join(ROOT, "ref-impl", "pwin"))
import hiluma
from job import spv, ResTable, F16, F32, OUT
import ptx2glsl

PTX = os.path.join(ROOT, "out", "map-310.9.16", "ptx")
GEN = os.path.join(OUT, "gen")
KIN = "hiluma_engine_input_depthinv_mvlo_hdr_v2_rel"
KOUT = "hiluma_engine_output_depthinv_mvlo_hdr_max_v2_rel"


def gen(name, short):
    os.makedirs(GEN, exist_ok=True)
    src = [f for f in os.listdir(PTX) if f.startswith(name + ".0x")][0]
    dst = os.path.join(GEN, short + ".comp")
    if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(ptx2glsl.__file__):
        open(dst, "w").write(ptx2glsl.translate(open(os.path.join(PTX, src)).read()))
    d = {}
    if os.environ.get("OSR_PTX_EXACT"):
        d["PTX_EXACT"] = 1
    if os.environ.get("OSR_DBG") and short == "k_output":
        d["PTX_DEBUG"] = 1
    return spv(dst, d, name=short)


def kernels(job):
    job.kernel("k_input", gen(KIN, "k_input"))
    job.kernel("k_output", gen(KOUT, "k_output"))


def grids(g):
    return (-(-4 * g["nw"] // 16), -(-2 * g["nh"] // 32)), (g["ow16"] // 16, g["oh16"] // 16)


def state_buffers(job, g):
    """Temporal state: chroma and luma ping-pong (index 0/1), hidden (single), all f16."""
    for i in (0, 1):
        job.buf("chroma%d" % i, g["oh16"] * g["ow16"] * 4 * 2)
        job.buf("luma%d" % i, 4 * g["oh16"] * g["ow16"] * 2)
    job.buf("hidden", g["nh"] * g["nw"] * 4 * 2)
    job.buf("dbg", 1 << 16)


def frame_buffers(job, g, inp, suffix=""):
    rw, rh = g["rw"], g["rh"]
    job.buf("color" + suffix, data=np.ascontiguousarray(inp["color"], np.float16))
    job.buf("mv" + suffix, data=np.ascontiguousarray(inp["mv"], np.float16))
    job.buf("depth" + suffix, data=np.ascontiguousarray(inp["depth"], np.float32))
    job.buf("expo" + suffix, data=np.array([inp.get("exposure", 1.0)] * 4, np.float32))
    job.buf("one", data=np.ones(4, np.float32))


def tables(job, g, cur, tag, suffix=""):
    """Resource tables of both kernels for a frame reading state index cur (writing 1 - cur)."""
    rw, rh, ow, oh = g["rw"], g["rh"], g["ow"], g["oh"]
    t = ResTable()
    t.set(hiluma.H_COLOR, "color" + suffix, rw, rh, F16, 4)
    t.set(hiluma.H_HIST, "chroma%d" % cur, g["ow16"], g["oh16"], F16, 4, True, True)
    t.set(hiluma.H_MV, "mv" + suffix, rw, rh, F16, 2)
    t.set(hiluma.H_DEPTH, "depth" + suffix, rw, rh, F32, 1)
    for h in (hiluma.H_EXP0, hiluma.H_EXP1, hiluma.H_EXP2):
        t.set(h, "expo" + suffix, 1, 1, F32, 4, False, True)
    t.set(hiluma.H_FEED, "hidden", g["nw"], g["nh"], F16, 4, True, True)
    # output kernel
    t.set(hiluma.H_OHIST, "chroma%d" % cur, g["ow16"], g["oh16"], F16, 4, True, True)
    t.set(hiluma.H_OHIST2, "luma%d" % cur, 2 * g["ow16"], 2 * g["oh16"], F16, 1, True, True)
    t.set(hiluma.H_OEXP0, "one", 1, 1, F32, 4, False, True)
    t.set(hiluma.H_OEXP1, "one", 1, 1, F32, 4, False, True)
    t.set(hiluma.S_OUT0, "chroma%d" % (1 - cur), g["ow16"], g["oh16"], F16, 4)
    t.set(hiluma.S_OUT1, "luma%d" % (1 - cur), 2 * g["ow16"], 2 * g["oh16"], F16, 1)
    t.set(hiluma.S_OUT2, "hidden", g["nw"], g["nh"], F16, 4)
    t.set(hiluma.S_OUT, "out", ow, oh, F16, 4)
    if os.environ.get("OSR_DBG"):       # "x,y": global thread whose registers k_output dumps (PTX_DEBUG)
        x, y = map(int, os.environ["OSR_DBG"].split(","))
        t.set(31, "dbg", x, y, F32, 1)
    t.emit(job, tag)


def params(job, g, jitter, reset, tag):
    pin = hiluma.input_params(g, jitter, reset, 0)
    job.buf(tag + "_pin", data=pin)
    job.patch(tag + "_pin", 240, "x16")
    row = hiluma.lut_row(g)
    pout = hiluma.output_params(g, jitter, reset, 0, 0)
    job.buf(tag + "_pout", data=pout)
    job.patch(tag + "_pout", 272, "pdl")
    job.patch(tag + "_pout", 280, "lut", (row << 11) * 16)
