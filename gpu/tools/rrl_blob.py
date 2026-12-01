# SPDX-License-Identifier: GPL-3.0-or-later
"""Weight blob of the RRLite kernels (presets L, M): the layout the GPU kernels read (gpu/shaders/rrl_*.comp),
built from the table tensors (out/weights/<P>/tensors.npz, slots 's%04x'). The runtime builds the same bytes in C++
(runtime/src/weights_rrl.cpp) from the player's DLL; OSR_DEBUG_DUMP lets tools compare them.

Everything is f16. Matrices are E4M3 values (RN of the table f16, as the NGX upload), RMSNorm gains x sqrt(C), position
bias x sqrt(32)/2 (f32 product, RN to f16), vectors copied. Each array starts on a 64-half boundary.
Block stage (C, X = 64 for C <= 64 else 128, H = X / 32, HID = 4C):
  g1[C] wqv[2X][C] wo[C][X] bo[C] pb[H][16][16] g2[C] w1[HID][C] b1[HID] w2[C][HID] b2[C]
Merge (2x2 stride 2): wm[Co][4C] with K in chunk order (ky, kx, plane) and, inside a chunk, the arena stored order;
bm[Co]. M enc0 (folded features): wm[64][128], chunk = tap (ky, kx) with the 20 features then 12 zeros.
Up (Linear + PixelShuffle): wu[4C][Cp] with K in arena stored order per plane; bu[4C].
L embed: we1[32][32] (K = 20 features + 12 zeros), be1[32], we2[32][32], be2[32]."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ref-impl"))
sys.path.insert(0, os.path.join(ROOT, "ref-impl", "rrlite"))
F16, F32 = np.float16, np.float32

BASE = dict(enc0=0x120, enc1=0x270, enc2=0x3c0, dec2=0xba0, dec1=0xcf0, dec0=0xe40)
TUBE = [0xf90 + 0x150 * k for k in range(6)]
WIDTH = dict(enc0=32, enc1=64, enc2=96, dec2=96, dec1=64, dec0=32)
ARENA32 = np.array([(p // 4) * 2 + p % 2 + 16 * ((p // 2) % 2) for p in range(32)])


def q8(x):
    from block import q8 as _q8
    return _q8(np.asarray(x, F32))


def X_of(C):
    return 64 if C <= 64 else 128


def block_layout(C, hid=None):
    """[(name, n halves)] in blob order; offsets aligned to 64 halves."""
    X = X_of(C)
    H = X // 32
    hid = hid or 4 * C
    return [("g1", C), ("wqv", 2 * X * C), ("wo", C * X), ("bo", C), ("pb", H * 256), ("g2", C), ("w1", hid * C),
            ("b1", hid), ("w2", C * hid), ("b2", C)]


def stage_arrays(T, base, C):
    g = lambda rel: T["s%04x" % (base + rel)].astype(F32)
    X = X_of(C)
    k = F32(np.sqrt(F32(32)) * F32(0.5))
    return dict(g1=(g(0x40) * F32(np.sqrt(C))).astype(F16), wqv=q8(g(0x50)), wo=q8(g(0x60)), bo=g(0x70).astype(F16),
                pb=(g(0x80) * k).astype(F16), g2=(g(0x90) * F32(np.sqrt(C))).astype(F16), w1=q8(g(0xa0)),
                b1=g(0xb0).astype(F16), w2=q8(g(0xc0)), b2=g(0xd0).astype(F16))


def arena_perm(Cp):
    """K index in stored order -> logical channel."""
    return np.concatenate([32 * b + ARENA32 for b in range(Cp // 32)])


def merge_arrays(T, base, C):
    Wm = T["s%04x" % (base + 0xe0)].astype(F32)
    bm = T["s%04x" % (base + 0xf0)].astype(F32)
    Co = len(bm)
    Wk = q8(Wm).reshape(Co, 2, 2, C)
    cols = []
    for ky in range(2):
        for kx in range(2):
            for p in range(C // 32):
                cols.append(Wk[:, ky, kx, 32 * p + ARENA32])
    return dict(wm=np.concatenate(cols, -1).astype(F16), bm=bm.astype(F16))


def merge_folded_arrays(T):
    Wm = T["s%04x" % (BASE["enc0"] + 0xe0)].astype(F32)
    bm = T["s%04x" % (BASE["enc0"] + 0xf0)].astype(F32)
    Wk = q8(Wm).reshape(64, 2, 2, 20)
    wm = np.zeros((64, 4, 32), F32)
    for ky in range(2):
        for kx in range(2):
            wm[:, 2 * ky + kx, :20] = Wk[:, ky, kx]
    return dict(wm=wm.reshape(64, 128).astype(F16), bm=bm.astype(F16))


def up_arrays(T, base, C, Cp):
    Wu = q8(T["s%04x" % (base + 0x100)].astype(F32)).reshape(4 * C, Cp)
    bu = T["s%04x" % (base + 0x110)].astype(F32)
    return dict(wu=Wu[:, arena_perm(Cp)].astype(F16), bu=bu.astype(F16))


def embed_arrays(T):
    b = BASE["enc0"]
    g = lambda s: T["s%04x" % s].astype(F32)
    we1 = np.zeros((32, 32), F32)
    we1[:, :20] = q8(g(b).reshape(32, 20))
    return dict(we1=we1.astype(F16), be1=g(b + 0x10).astype(F16), we2=q8(g(b + 0x20).reshape(32, 32)).astype(F16),
                be2=g(b + 0x30).astype(F16))


class Blob:
    def __init__(self):
        self.parts = []
        self.n = 0
        self.off = {}      # name -> byte offset

    def add(self, name, a):
        a = np.ascontiguousarray(np.asarray(a, F16).ravel())
        pad = (-self.n) % 64
        if pad:
            self.parts.append(np.zeros(pad, F16)); self.n += pad
        self.off[name] = 2 * self.n
        self.parts.append(a); self.n += a.size

    def bytes(self):
        return np.concatenate(self.parts).tobytes()


def build(preset, T=None):
    if T is None:
        sys.path.insert(0, os.path.join(ROOT, "ref-impl"))
        from common import weights
        T, _ = weights(preset)
    bl = Blob()
    stages = [("enc1", BASE["enc1"], 64), ("enc2", BASE["enc2"], 96)] + [("tube%d" % k, TUBE[k], 128) for k in range(6)] + \
             [("dec2", BASE["dec2"], 96), ("dec1", BASE["dec1"], 64)]
    if preset == "L":
        stages = [("enc0", BASE["enc0"], 32)] + stages + [("dec0", BASE["dec0"], 32)]
    for name, base, C in stages:
        arr = stage_arrays(T, base, C)
        for k, n in block_layout(C):
            assert arr[k].size == n, (name, k, arr[k].size, n)
            bl.add("%s.%s" % (name, k), arr[k])
    if preset == "L":
        for k, v in embed_arrays(T).items():
            bl.add("enc0." + k, v)
        for k, v in merge_arrays(T, BASE["enc0"], 32).items():
            bl.add("enc0." + k, v)
    else:
        for k, v in merge_folded_arrays(T).items():
            bl.add("enc0." + k, v)
    for name, C in (("enc1", 64), ("enc2", 96)):
        for k, v in merge_arrays(T, BASE[name], C).items():
            bl.add(name + "." + k, v)
    for name, C, Cp in (("dec2", 96, 128), ("dec1", 64, 96), ("dec0", 32, 64)):
        for k, v in up_arrays(T, BASE[name], C, Cp).items():
            bl.add(name + "." + k, v)
    s = lambda k: float(T[k][0])
    ex = lambda k: float(F32(np.exp(np.float64(s(k)))))       # f64 exp of the f16 value, rounded to f32 (as the C++ blob)
    scal = dict(k_scale=min(ex("s0f60"), 8.0), k_tanh=ex("s0f70"), gate=ex("s0f80"))
    return bl, scal


if __name__ == "__main__":
    for p in "LM":
        bl, sc = build(p)
        print(p, len(bl.bytes()), "bytes", sc)
