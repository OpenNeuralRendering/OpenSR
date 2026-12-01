# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU helpers for the RRLite kernels on the Vulkan harness (osr_run): shader variants as the runtime builds them
(runtime/CMakeLists.txt), dispatch geometry, dump access. Dumps: OPENSR_RTXDUMP (never in git)."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "rtxdump"))
import job as J
import rrl_blob

SH = os.path.join(ROOT, "gpu", "shaders")
SCR = os.environ.get("OPENSR_RTXDUMP", "")
os.environ.setdefault("OPENSR_RTXDUMP", SCR)

WIDTH = dict(enc0=32, enc1=64, enc2=96, dec2=96, dec1=64, dec0=32, **{"tube%d" % k: 128 for k in range(6)})


FP8 = bool(os.environ.get("RRL_FP8"))   # the FP8 twins of the C >= 64 blocks (runtime: VkCompiler::fp8)


def wb8(bl):
    """E4M3 code of every blob half (the "wb8" buffer of the FP8 blocks; runtime/src/model_rrl.cpp e4m3_code)."""
    h = np.frombuffer(bl.bytes(), np.uint16).astype(np.uint32)
    a = h & 0x7FFF
    v = np.abs(h.astype(np.uint16).view(np.float16).astype(np.float64))
    sub = np.rint(v * 512).astype(np.uint32)
    nrm = (np.minimum((a + 0x3F + ((a >> 7) & 1)) & 0xFF80, 0x5F00) >> 7) - 64
    code = np.where(a > 0x7C00, 0x7F, np.where(a < 0x2400, sub, nrm) | ((h >> 8) & 128))
    out = np.zeros((code.size + 255) & ~255, np.uint8)
    out[:code.size] = code
    return out


def wpg_of(C):
    """windows per group of the block variant (runtime/CMakeLists.txt): C64/C96 1, C128 2, C32 (L) 4"""
    return {64: 1, 96: 1, 128: 4 if FP8 else 2}.get(C, 4)


def spv_block(C, mode=0, outf16=False):
    d = dict(C=C, MODE=mode, RRL_WPG=wpg_of(C))
    if FP8 and C >= 64:
        d["FP8"] = 1
    for kv in filter(None, os.environ.get("RRL_XDEFS", "").split(",")):   # experiments: extra defines
        k, _, v = kv.partition("=")
        d[k] = v or 1
    if outf16:
        d["OUTF16"] = 1
    src = "rrl_block_c32.comp" if C == 32 else "rrl_block.comp"   # C = 32: the L's own copy (COORD-KLM.md)
    return J.spv(os.path.join(SH, src), d, name="rrl_blk%d_%d%s" % (C, mode, "h" if outf16 else ""))


def spv_fc(fc, kin, nout):
    d = dict(FC=fc, KIN=kin, NOUT=nout)
    if FP8 and kin != 32:
        d["FP8"] = 1
    return J.spv(os.path.join(SH, "rrl_fc.comp"), d, name="rrl_fc%d_%d_%d" % (fc, kin, nout))


def shifts(parity):
    enc, dec = ((2, 2), (0, 0)) if parity == 0 else ((0, 2), (2, 0))
    sh = {k: enc for k in ("enc0", "enc1", "enc2")}
    sh.update({k: dec for k in ("dec2", "dec1", "dec0")})
    sh.update({"tube%d" % i: (enc if i % 2 == 0 else dec) for i in range(6)})
    return sh


def block_grid(w, h, sx, sy, wpg=4):
    nwx, nwy = -(-(w + sx) // 4), -(-(h + sy) // 4)
    return (-(-nwx // 2), -(-nwy // 2)) if wpg == 4 else (-(-nwx // wpg), nwy)


def block(j, kern, src, dst, w, h, sx, sy, o_st, skip=None, o_emb=0, fstride=0):
    j.barrier()
    import re
    m = re.search(r"(128|96|64|32)", kern)
    j.dispatch(kern, block_grid(w, h, sx, sy, wpg_of(int(m.group(1))) if m else 4), "a:" + src, ("a:" + skip) if skip else "n:", "a:" + dst, "a:wb",
               "i:%d" % w, "i:%d" % h, "i:%d" % sx, "i:%d" % sy, "i:%d" % o_st, "i:%d" % o_emb, "i:%d" % fstride,
               "a:wb8" if FP8 else "n:")


def fc(j, kern, kind, src, dst, iw, ih, ow, oh, o_w, o_b, fstride=0):
    j.barrier()
    nx, ny = (iw, ih) if kind == 3 else (ow, oh)
    j.dispatch(kern, (-(-nx // 16), -(-ny // 2)), "a:" + src, "a:" + dst, "a:wb", "i:%d" % iw, "i:%d" % ih,
               "i:%d" % ow, "i:%d" % oh, "i:%d" % o_w, "i:%d" % o_b, "i:%d" % fstride, "a:wb8" if FP8 else "n:")


def eq_codes(a, b):
    a = np.asarray(a, np.uint8); b = np.asarray(b, np.uint8)
    return float(np.mean(a == b))


# ---- per-frame parameter block (gpu/shaders/include/rrl_frame.glsl)
import struct
FRAME_ADDRS = ["color", "depth", "mv", "noise", "expo_cur", "expo_prev", "lum", "mvd_cur", "mvd_prev", "mve", "mvn", "dsh",
               "hid_cur", "hid_prev", "feat", "hidp", "dec0", "aniso", "ajab", "mvec", "ih_cur", "ih_prev", "ohr", "out_"]
GAIN = {"L": (5.137703895568848, 0.08225890249013901), "M": (9.045065879821777, 0.22356849908828735)}


def sizes(render, out):
    w, h = render
    ow, oh = out
    Wi, Hi = (3 * ow + 1) // 2, (3 * oh + 1) // 2
    return dict(render=(w, h), net=(-(-w // 32) * 32, -(-h // 32) * 32), internal=(Wi, Hi), down=((Wi + 1) // 2, (Hi + 1) // 2),
                outsz=(ow, oh))


def frame_block(j, name, preset, render, out, jitter, prev_jitter, reset, frame_index, bufs, scal, mv_scale=(1.0, 1.0),
                depth_inverted=1, opitch=None, prev_render=None, mv_hi=0):
    """Writes the RrlFrame block into buffer `name` and patches the addresses of the named buffers (bufs: field ->
    harness buffer name; missing fields stay 0). prev_render: last frame's render size (dynamic resolution; default
    the render size), mv_hi: 1 for output-size motion vectors."""
    s = sizes(render, out)
    raw = bytearray(316)   # ofmt / opitch_b at 308 stay 0 (f16 output)
    o = 0
    for k in ("render", "net", "internal", "down", "outsz"):
        struct.pack_into("<ii", raw, o, *s[k]); o += 8
    struct.pack_into("<ffffff", raw, 40, *jitter, *prev_jitter, *mv_scale)
    struct.pack_into("<iiii", raw, 64, int(reset), int(frame_index), int(depth_inverted), 1 if preset == "L" else 2)
    struct.pack_into("<fffffi", raw, 80, *GAIN[preset], scal["gate"], scal["k_scale"], scal["k_tanh"], int(opitch or out[0]))
    struct.pack_into("<iii", raw, 296, *(prev_render or s["render"]), int(mv_hi))
    j.buf(name, data=bytes(raw))
    for i, f in enumerate(FRAME_ADDRS):
        if f in bufs:
            j.patch(name, 104 + 8 * i, bufs[f])
    return s


def frame_dispatch(j, kern, grid, block_name):
    j.barrier()
    j.dispatch(kern, grid, "a:" + block_name)


def xdefs():
    """RRL_XDEFS="A=1,B=2": extra defines for experiments."""
    d = {}
    for kv in filter(None, os.environ.get("RRL_XDEFS", "").split(",")):
        k, _, v = kv.partition("=")
        d[k] = v or 1
    return d
