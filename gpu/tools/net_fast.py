# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast PaddedWindow network (preset K): one fused window kernel per layer (gpu/shaders/pwin_block.comp) plus
cooperative-matrix linears for merge / up / pdl (gpu/shaders/fc.comp). Activations f16, accumulation f32.
The weight blob (f16 matrices with the foldings listed in pwin_block.comp, f32 biases and tables) is built from
out/weights/K at run time and only lives in out/gpu/tmp."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ref-impl"))
sys.path.insert(0, os.path.join(ROOT, "ref-impl", "pwin"))
import layer
from net_v1 import pos_table, sizes, ENC, DEC
from job import spv, GPU
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pwin_poslin_ref as poslin

SH = os.path.join(GPU, "shaders")
LN2 = np.log(2.0)


class Blob:
    def __init__(self):
        self.buf = bytearray()
        self.off = {}

    def add(self, key, a, dtype):
        while len(self.buf) % 256:
            self.buf.append(0)
        self.off[key] = len(self.buf)
        self.buf += np.ascontiguousarray(np.asarray(a, np.float64).astype(dtype)).tobytes()


def build_blob(T):
    b = Blob()
    f16, f32 = np.float16, np.float32
    for name, (prefix, H, Cin, Cout, kind) in layer.LAYERS.items():
        B = layer.block_weights(T, prefix)
        C = Cin if kind != "dec" else Cout
        X = 32 * H
        g1 = B["g1"].astype(np.float64)
        b.add(name + ".g1", g1, f32)
        b.add(name + ".g2", B["g2"], f32)
        nofold = bool(os.environ.get("OSR_NOFOLD"))
        qkv = B["qkv"].reshape(3 * X, C).astype(np.float64) * (1.0 if nofold else g1[None, :])
        qkv[:X] /= np.sqrt(32.0) * LN2
        b.add(name + ".qkv", qkv, f16)
        lin = layer.ATTN[name] == "linear"
        # positional-only layers: the f16 weights exactly as the host packer builds them (tools/pwin_poslin_ref.py)
        tab = (poslin.table(B["pe"]) if lin else pos_table(B["pe"], lin)).astype(np.float64)
        b.add(name + ".tab", tab if lin else tab / LN2, f16 if lin else f32)
        b.add(name + ".wo", B["wo"].reshape(C, X), f16)
        b.add(name + ".bo", B["bo"], f32)
        b.add(name + ".w1", B["w1"].reshape(4 * C, C).astype(np.float64) *
              (1.0 if nofold else B["g2"].astype(np.float64)[None, :]), f16)
        b.add(name + ".b1", B["b1"], f32)
        b.add(name + ".w2", B["w2"].reshape(C, 4 * C), f16)
        b.add(name + ".b2", B["b2"], f32)
        if kind == "enc":
            i = layer.POOL[name]
            b.add(name + ".wm", layer.pool_w(T, i, Cout), f16)
            b.add(name + ".bm", T["pool_%d_1_linear_bias" % i], f32)
        if kind == "dec":
            Wu, bu = layer.up_wb(T, layer.UP[name], Cout, Cin)
            b.add(name + ".wu", Wu, f16)
            b.add(name + ".bu", bu, f32)
    b.add("enc0.we", T["embedding_enc_0_weight"].reshape(32, 16), f32)
    b.add("enc0.be", T["embedding_enc_0_bias"], f32)
    wp = np.zeros((48, 32))
    wp[:40] = T["pdl_1_weight"].reshape(40, 32)
    bp = np.zeros(48)
    bp[:40] = T["pdl_1_bias"]
    b.add("dec0.wp", wp, f16)
    b.add("dec0.bp", bp, f32)
    return b


class NetFast:
    def __init__(self, job, T, W0, H0, x16="x16", pdl="pdl"):
        self.j, self.x16, self.pdl = job, x16, pdl
        self.blob = build_blob(T)
        self.sz = sizes(W0, H0)
        job.buf("wfast", data=bytes(self.blob.buf))
        self.kern = set()
        self.act32 = bool(os.environ.get("OSR_ACT32"))
        # last decoder on f32 tensors (U in, y out) and the pdl head with f16 hi/lo operands (docs/FASE4-K-RUNTIME.md)
        self.prec = os.environ.get("OSR_PREC", "1") != "0" and not self.act32
        ab = 4 if self.act32 else 2
        for name, (prefix, H, Cin, Cout, kind) in layer.LAYERS.items():
            w, h = self.sz[name]
            C = Cin if kind != "dec" else Cout
            b32 = 4 if (self.prec and name == "dec0") else ab
            job.buf("f_" + name + "_y", w * h * C * b32)
            if kind == "enc":
                job.buf("f_" + name + "_pool", (w // 2) * (h // 2) * Cout * ab)
            if kind == "dec":
                job.buf("f_" + name + "_u", w * h * Cout * b32)

    def _k(self, src, defs):
        name = os.path.splitext(src)[0] + "_" + "_".join("%s%s" % kv for kv in sorted(defs.items()))
        if name not in self.kern:
            self.j.kernel(name, spv(os.path.join(SH, src), defs, name=name), 32)
            self.kern.add(name)
        return name

    def split(self, name, nwin):
        v = os.environ.get("OSR_SPLIT", "auto")
        if v != "auto":
            return int(v)
        return 2      # two subgroups per token block: faster on every layer (docs/FASE3-K-GPU.md)

    def W(self, key):
        return self.blob.off[key]

    def fc(self, src, w, b, out, K, N, n_out, gw, gh, in_w, in_cs, out_cs, mode, omode, extra=None):
        sg = 4 if K <= 256 else 2
        d = dict(K=K, N=N, SG=sg, MODE=mode, OMODE=omode, **(extra or {}))
        if out == self.pdl:
            d["OUT16"] = 1
        if self.act32:
            d["ACT32"] = 1
        k = self._k("fc.comp", d)
        self.j.dispatch(k, (-(-gw * gh // (16 * sg)),), "a:" + src, "a:wfast+%d" % self.W(w), "a:wfast+%d" % self.W(b),
                        "a:" + out, *["i:%d" % v for v in (gw, gh, in_w, in_cs, n_out, out_cs, 0, 0)])
        self.j.barrier()
        if os.environ.get("OSR_LAYER_STAMPS"):
            self.j.stamp("fc_" + w.split(".")[0] + "." + w.split(".")[1])

    def block(self, name, sx, sy, src, mode, skip=None):
        prefix, H, Cin, Cout, kind = layer.LAYERS[name]
        w, h = self.sz[name]
        C = Cin if kind != "dec" else Cout
        lin = int(layer.ATTN[name] == "linear")
        nwx, nwy = -(-(w + sx) // 8), -(-(h + sy) // 8)
        split = self.split(name, nwx * nwy)
        d = dict(C=C, H=H, LIN=lin, MODE=mode, SPLIT=split)
        if self.prec and name == "dec0":
            d.update(IN32=1, OUT32=1)
            hv = os.environ.get("OSR_HILO", "")      # hi/lo inside the block: A, M (MLP: +0.2 dB more on resets, +0.25 ms), M1, M2, AM
            if hv:
                d["HILO" if hv == "AM" else "HILO_" + hv] = 1
        if os.environ.get("OSR_NOFOLD"):
            d["NOFOLD"] = 1
        if self.act32:
            d["ACT32"] = 1
        if os.environ.get("OSR_BIGLDS"):
            d["BIGLDS"] = 1
        k = self._k("pwin_block.comp", d)
        offs = [self.W(name + s) for s in (".qkv", ".wo", ".w1", ".w2", ".tab", ".bo", ".b1", ".b2")]
        offs += [self.W("enc0.we"), self.W("enc0.be"), self.W(name + ".g1"), self.W(name + ".g2")]
        self.j.dispatch(k, (nwx, nwy), "a:" + src, ("a:" + skip) if skip else "n:0", "a:f_%s_y" % name, "a:wfast",
                        *["i:%d" % v for v in [w, h, sx, sy] + offs])
        self.j.barrier()
        if os.environ.get("OSR_LAYER_STAMPS"):
            self.j.stamp("blk_" + name)

    def record(self, frame):
        sh = layer.shifts(frame)
        src, mode = self.x16, 1
        for name in ENC:
            prefix, H, Cin, Cout, kind = layer.LAYERS[name]
            w, h = self.sz[name]
            self.block(name, *sh[name], src, mode)
            self.fc("f_%s_y" % name, name + ".wm", name + ".bm", "f_%s_pool" % name, 4 * Cin, Cout, Cout,
                    w // 2, h // 2, w, Cin, Cout, 1, 0)
            src, mode = "f_%s_pool" % name, 0
        self.block("dec5", *sh["dec5"], src, 0)
        src = "f_dec5_y"
        for name, enc in DEC:
            prefix, H, Cin, Cout, kind = layer.LAYERS[name]
            w, h = self.sz[name]
            self.fc(src, name + ".wu", name + ".bu", "f_%s_u" % name, Cin, 4 * Cout, 4 * Cout, w // 2, h // 2,
                    w // 2, Cin, Cout, 0, 1, dict(OUT32=1) if (self.prec and name == "dec0") else None)
            self.block(name, *sh[name], "f_%s_u" % name, 2, skip="f_%s_y" % enc)
            src = "f_%s_y" % name
        w, h = self.sz["dec0"]
        self.fc("f_dec0_y", "dec0.wp", "dec0.bp", self.pdl, 32, 48, 40, w, h, w, 32, 40, 0, 0,
                dict(IN32=1, HILO=1) if self.prec else None)
