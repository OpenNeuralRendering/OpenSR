# SPDX-License-Identifier: GPL-3.0-or-later
"""v1 of the PaddedWindow network on the GPU (FP32, gather / linear / windowed attention, intermediates in memory).
Same semantics as ref-impl/pwin/layer.py network(); it pins the semantics before the fast kernels.
The weight blob is built from out/weights/K at run time and only lives in out/gpu/tmp."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ref-impl"))
sys.path.insert(0, os.path.join(ROOT, "ref-impl", "pwin"))
import layer
from pack import pos_weights_linear
from job import spv, GPU

SH = os.path.join(GPU, "shaders")
ENC = ("enc0", "enc1", "enc2", "enc3", "enc4")
DEC = (("dec4", "enc4"), ("dec3", "enc3"), ("dec2", "enc2"), ("dec1", "enc1"), ("dec0", "enc0"))


def pos_table(pe, linear):
    """[H][64 q][64 k]: natural-unit bias pe[h, 9 + ky - qy, 9 + kx - qx] (softcap) or normalised weights (linear)."""
    if linear:
        return pos_weights_linear(pe).astype(np.float32)
    H = pe.shape[0]
    q = np.arange(64)
    dy = (q // 8)[None, :] - (q // 8)[:, None]
    dx = (q % 8)[None, :] - (q % 8)[:, None]
    return pe.reshape(H, 19, 19).astype(np.float32)[:, 9 + dy, 9 + dx]


class Blob:
    def __init__(self):
        self.parts, self.off, self.n = [], {}, 0

    def add(self, key, a):
        a = np.ascontiguousarray(a, np.float32).ravel()
        self.off[key] = self.n * 4
        self.parts.append(a)
        self.n += a.size
        pad = (-self.n) % 64
        if pad:
            self.parts.append(np.zeros(pad, np.float32))
            self.n += pad

    def bytes(self):
        return np.concatenate(self.parts).tobytes()


def build_blob(T):
    b = Blob()
    for name, (prefix, H, Cin, Cout, kind) in layer.LAYERS.items():
        B = layer.block_weights(T, prefix)
        C = Cin if kind != "dec" else Cout
        b.add(name + ".g1", B["g1"])
        b.add(name + ".qkv", B["qkv"].reshape(-1, C))
        b.add(name + ".tab", pos_table(B["pe"], layer.ATTN[name] == "linear"))
        b.add(name + ".wo", B["wo"].reshape(C, -1))
        b.add(name + ".bo", B["bo"])
        b.add(name + ".g2", B["g2"])
        b.add(name + ".w1", B["w1"].reshape(4 * C, C))
        b.add(name + ".b1", B["b1"])
        b.add(name + ".w2", B["w2"].reshape(C, 4 * C))
        b.add(name + ".b2", B["b2"])
        if kind == "enc":
            i = layer.POOL[name]
            b.add(name + ".wm", layer.pool_w(T, i, Cout))
            b.add(name + ".bm", T["pool_%d_1_linear_bias" % i])
        if kind == "dec":
            Wu, bu = layer.up_wb(T, layer.UP[name], Cout, Cin)
            b.add(name + ".wu", Wu)
            b.add(name + ".bu", bu)
    b.add("enc0.we", T["embedding_enc_0_weight"].reshape(32, 16))
    b.add("enc0.be", T["embedding_enc_0_bias"])
    b.add("dec0.wp", T["pdl_1_weight"].reshape(40, 32))
    b.add("dec0.bp", T["pdl_1_bias"])
    return b


def sizes(W0, H0):
    """Image size of every layer's block (encoders and their decoders share it)."""
    s, w, h = {}, W0, H0
    for name in ENC:
        s[name] = (w, h)
        w, h = w // 2, h // 2
    s["dec5"] = (w, h)
    for d, e in DEC:
        s[d] = s[e]
    return s


class NetV1:
    def __init__(self, job, T, W0, H0, x16="x16", pdl="pdl"):
        self.j, self.W0, self.H0, self.x16, self.pdl = job, W0, H0, x16, pdl
        self.blob = build_blob(T)
        self.sz = sizes(W0, H0)
        job.buf("wblob", data=self.blob.bytes())
        job.kernel("ref_linear", spv(os.path.join(SH, "ref_linear.comp")), 32)
        job.kernel("ref_gather", spv(os.path.join(SH, "ref_gather.comp")), 32)
        job.kernel("ref_attn", spv(os.path.join(SH, "ref_attn.comp")), 32)
        for name, (prefix, H, Cin, Cout, kind) in layer.LAYERS.items():
            w, h = self.sz[name]
            C = Cin if kind != "dec" else Cout
            X = 32 * H
            pw, ph = (w + 7) // 8 * 8 + 8, (h + 7) // 8 * 8 + 8
            job.buf(name + "_xw", pw * ph * C * 4)
            job.buf(name + "_qkv", pw * ph * 3 * X * 4)
            job.buf(name + "_o", pw * ph * X * 4)
            job.buf(name + "_x1", w * h * C * 4)
            job.buf(name + "_hd", w * h * 4 * C * 4)
            job.buf(name + "_y", w * h * C * 4)
            if kind == "enc":
                job.buf(name + "_pool", (w // 2) * (h // 2) * Cout * 4)
            if kind == "dec":
                job.buf(name + "_u", w * h * Cout * 4)

    def W(self, key):
        return "a:wblob+%d" % self.blob.off[key]

    def linear(self, inp, w, b, gain, res, out, K, N, gw, gh, in_w, ox, oy, in_cs, out_w, out_cs, res_cs, flags):
        self.j.dispatch("ref_linear", (-(-gw * gh // 16),), "a:" + inp, self.W(w), self.W(b) if b else "n:0",
                        self.W(gain) if gain else "n:0", ("a:" + res) if res else "n:0", "a:" + out,
                        *["i:%d" % v for v in (K, N, gw, gh, in_w, ox, oy, in_cs, out_w, out_cs, res_cs, flags)])
        self.j.barrier()

    def block(self, name, sx, sy, src, mode, skip=None):
        prefix, H, Cin, Cout, kind = layer.LAYERS[name]
        w, h = self.sz[name]
        C = Cin if kind != "dec" else Cout
        X = 32 * H
        nwx, nwy = -(-(w + sx) // 8), -(-(h + sy) // 8)
        pw, ph = 8 * nwx, 8 * nwy
        j = self.j
        in_cs = 16 if mode == 1 else C
        j.dispatch("ref_gather", (-(-pw * ph * C // 256),), "a:" + src, ("a:" + skip) if skip else "n:0",
                   self.W("enc0.we"), self.W("enc0.be"), "a:%s_xw" % name,
                   *["i:%d" % v for v in (w, h, C, in_cs, pw, ph, sx, sy, mode, C)])
        j.barrier()
        self.linear(name + "_xw", name + ".qkv", None, name + ".g1", None, name + "_qkv", C, 3 * X, pw, ph,
                    pw, 0, 0, C, pw, 3 * X, 0, 1)
        j.dispatch("ref_attn", (nwx, nwy, H), "a:%s_qkv" % name, self.W(name + ".tab"), "a:%s_o" % name,
                   "i:%d" % pw, "i:%d" % X, "i:%d" % (layer.ATTN[name] == "linear"), "i:0")
        j.barrier()
        self.linear(name + "_o", name + ".wo", name + ".bo", None, name + "_xw", name + "_x1", X, C, w, h,
                    pw, sx, sy, X, w, C, C, 0)
        self.linear(name + "_x1", name + ".w1", name + ".b1", name + ".g2", None, name + "_hd", C, 4 * C, w, h,
                    w, 0, 0, C, w, 4 * C, 0, 2)
        self.linear(name + "_hd", name + ".w2", name + ".b2", None, name + "_x1", name + "_y", 4 * C, C, w, h,
                    w, 0, 0, 4 * C, w, C, C, 0)

    def record(self, frame):
        sh = layer.shifts(frame)
        src, mode = self.x16, 1
        for name in ENC:
            prefix, H, Cin, Cout, kind = layer.LAYERS[name]
            w, h = self.sz[name]
            self.block(name, *sh[name], src, mode)
            self.linear(name + "_y", name + ".wm", name + ".bm", None, None, name + "_pool", 4 * Cin, Cout,
                        w // 2, h // 2, w, 0, 0, Cin, w // 2, Cout, 0, 8)
            src, mode = name + "_pool", 0
        self.block("dec5", *sh["dec5"], src, 0)
        src = "dec5_y"
        for name, enc in DEC:
            prefix, H, Cin, Cout, kind = layer.LAYERS[name]
            w, h = self.sz[name]
            wl, hl = w // 2, h // 2
            self.linear(src, name + ".wu", name + ".bu", None, None, name + "_u", Cin, 4 * Cout, wl, hl,
                        wl, 0, 0, Cin, 2 * wl, Cout, 0, 16)
            self.block(name, *sh[name], name + "_u", 2, skip=enc + "_y")
            src = name + "_y"
        w, h = self.sz["dec0"]
        self.linear("dec0_y", "dec0.wp", "dec0.bp", None, None, self.pdl, 32, 40, w, h, w, 0, 0, 32, w, 40, 0, 0)
