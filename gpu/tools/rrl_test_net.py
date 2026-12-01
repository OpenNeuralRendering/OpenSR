# SPDX-License-Identifier: GPL-3.0-or-later
"""Network stages of the RRLite GPU kernels (rrl_block / rrl_fc) fed with the RTX 5060 Ti dump of each launch's
input, output compared byte for byte with the RTX buffer after the launch (enc1, enc2, tube 0-5, dec2, dec1, merges).
    python -I gpu/tools/rrl_test_net.py RUN FRAME          (RUN = dump_L_f0-1 / dump_M_f0-1 / dump_L_f7-8)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rrl_gpu as G
import job as J
import rrl_blob
import rtx

run, frame = sys.argv[1], int(sys.argv[2])
P = run.split("_")[1]
AL = 44 if P == "L" else 45
DIM = {0: (736, 1280, 32), 1: (368, 640, 64), 2: (184, 320, 96), 3: (92, 160, 128)}
OFF = dict(e0=0, p0=0x1cc0000, e1=0x2b20000, p1=0x3980000, e2=0x1cc0000, p2=0x2224000, tA=0x23f0000, tB=0x25bc000,
           d2=0x3980000, d1=0x1cc0000)
bl, _ = rrl_blob.build(P)
sh = G.shifts(frame % 2)


def raw(st, key, lvl):
    H, W, C = DIM[lvl]
    a = rtx.buf(st, "alloc", AL)
    return a[OFF[key]:OFF[key] + H * W * C].copy()


def known(st, key, lvl):
    H, W, C = DIM[lvl]
    k = rtx.known(st, "alloc", AL)
    return None if k is None else k[OFF[key]:OFF[key] + H * W * C]


# launches of this frame: enc1 = first rrlite_enc1 etc.
from ev import events
L = [e for e in events(run) if e.get("ev") == "launch" and e["frame"] == frame]
idx = {}
tube = 0
for e in L:
    n = e["fn"].split("_")[1] if e["fn"].startswith("rrlite_") else None
    if n == "enc3":
        idx["tube%d" % tube] = e["idx"]; tube += 1
    elif n:
        idx.setdefault(n, e["idx"])

tests = []   # (name, kernel spv, kind, inputs, ref)
j = J.Job("rrlnet")
j.buf("wb", data=bl.bytes())
if G.FP8:
    j.buf("wb8", data=G.wb8(bl))
kern = {}
for C in (64, 96, 128):
    for mode in (0, 2):
        k = "b%d_%d" % (C, mode)
        j.kernel(k, G.spv_block(C, mode)); kern[k] = 1
for kin, nout in ((64, 96), (96, 128)):
    j.kernel("m%d" % kin, G.spv_fc(1, kin, nout))
for kin, nout in ((128, 96), (96, 64)):
    j.kernel("u%d" % kin, G.spv_fc(3, kin, nout))

checks = []
pending = []


def add(name, li, inputs, outbuf, outkey, lvl, fn):
    """inputs: {bufname: (key, lvl)} taken from the state before launch li; output compared with outkey after it."""
    sb, sa = rtx.state(run, frame, li - 1), rtx.state(run, frame, li)
    for b, (key, l) in inputs.items():
        j.buf(b, data=raw(sb, key, l))
    H, W, C = DIM[lvl]
    j.buf(outbuf, size=H * W * C)
    checks.append((name, outbuf, raw(sa, outkey, lvl), known(sa, outkey, lvl)))
    pending.append(fn)


for name, lvl in (("enc1", 1), ("enc2", 2)):
    li = idx[name]
    kin = {"enc1": ("p0", 1), "enc2": ("p1", 2)}[name]
    o_st = bl.off[name + ".g1"]
    H, W, C = DIM[lvl]
    sx, sy = sh[name]
    add(name, li, {name + "_in": kin}, name + "_out", {"enc1": "e1", "enc2": "e2"}[name], lvl,
        lambda name=name, H=H, W=W, C=C, sx=sx, sy=sy, o_st=o_st: G.block(j, "b%d_0" % C, name + "_in", name + "_out", W, H, sx, sy, o_st))
    # merge from the RTX block output
    sa = rtx.state(run, frame, li)
    ek = {"enc1": "e1", "enc2": "e2"}[name]; pk = {"enc1": "p1", "enc2": "p2"}[name]
    j.buf(name + "_e", data=raw(sa, ek, lvl))
    H2, W2, C2 = DIM[lvl + 1]
    j.buf(name + "_p", size=H2 * W2 * C2)
    checks.append((name + " merge", name + "_p", raw(sa, pk, lvl + 1), known(sa, pk, lvl + 1)))
    pending.append(lambda name=name, C=C, W=W, H=H, W2=W2, H2=H2: G.fc(j, "m%d" % C, 1, name + "_e", name + "_p", W, H, W2, H2, bl.off[name + ".wm"], bl.off[name + ".bm"]))
ins = ["p2", "tA", "tB", "tA", "tB", "tA"]
outs = ["tA", "tB", "tA", "tB", "tA", "tB"]
for k in range(6):
    n = "tube%d" % k
    H, W, C = DIM[3]
    sx, sy = sh[n]
    add(n, idx[n], {n + "_in": (ins[k], 3 if k else 3)}, n + "_out", outs[k], 3,
        lambda n=n, H=H, W=W, sx=sx, sy=sy: G.block(j, "b128_0", n + "_in", n + "_out", W, H, sx, sy, bl.off[n + ".g1"]))
for name, lvl, kin, ksk, kout, cp in (("dec2", 2, "tB", "e2", "d2", 128), ("dec1", 1, "d2", "e1", "d1", 96)):
    H, W, C = DIM[lvl]
    Hl, Wl, _ = DIM[lvl + 1]
    sx, sy = sh[name]
    sb = rtx.state(run, frame, idx[name] - 1)
    j.buf(name + "_low", data=raw(sb, kin, lvl + 1))
    j.buf(name + "_u", size=H * W * C)

    def fn(name=name, H=H, W=W, C=C, Hl=Hl, Wl=Wl, sx=sx, sy=sy, cp=cp):
        G.fc(j, "u%d" % cp, 3, name + "_low", name + "_u", Wl, Hl, W, H, bl.off[name + ".wu"], bl.off[name + ".bu"])
        G.block(j, "b%d_2" % C, name + "_u", name + "_out", W, H, sx, sy, bl.off[name + ".g1"], skip=name + "_skip")
    add(name, idx[name], {name + "_skip": (ksk, lvl)}, name + "_out", kout, lvl, fn)

j.begin()
for fn in pending:
    fn()
j.submit()
for name, b, _, _ in checks + [("u", "dec2_u", None, None)]:
    j.dump(b)
j.run()
for name, b, ref, kn in checks:
    out = j.read(b, np.uint8)
    m = np.ones(out.shape, bool) if kn is None else kn.astype(bool)
    print("%-14s codes equal %.4f%%  (%d differ)" % (name, 100 * np.mean(out[m] == ref[m]), int(np.sum(out[m] != ref[m]))), flush=True)
if os.environ.get("RRL_SAVE"):
    for name, b, ref, kn in checks:
        np.savez(os.path.join(J.TMP, "rrlnet_%s.npz" % name.replace(" ", "_")), out=j.read(b, np.uint8), ref=ref)
if os.environ.get("RRL_SAVE"):
    np.save(os.path.join(J.TMP, "rrlnet_dec2_u.npy"), j.read("dec2_u", np.uint8))
