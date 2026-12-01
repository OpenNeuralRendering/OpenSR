# SPDX-License-Identifier: GPL-3.0-or-later
"""RRLite front kernels (rrl_expo, rrl_feat) on the GPU with the RTX 5060 Ti dump state before the frame, compared
with the RTX: exposure value, the three MV surfaces (bit exact), and the enc0 outputs through the network kernels
(L: rrl_block MODE 1 -> TensorOutput, rrl_fc FC=1 -> pooled; M: rrl_fc FC=2 -> pooled), as % equal E4M3 codes.
    python -I gpu/tools/rrl_test_feat.py RUN FRAME [scene mode]      (env RRL_BL_FRAC=n: filter fraction bits)"""
import os, sys, json, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rrl_gpu as G
import job as J
import rrl_blob
import rtx
from ev import events
sys.path.insert(0, os.path.join(G.ROOT, "ref-impl"))
import common

run, frame = sys.argv[1], int(sys.argv[2])
scene, mode = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("city", "quality")
P = run.split("_")[1]
AL = 44 if P == "L" else 45
bl, scal = rrl_blob.build(P)
inp = common.load_inputs(scene, mode, frame)
w, h = inp["render"]
OUT = (1920, 1080)
S = G.sizes((w, h), OUT)
Wn, Hn = S["net"]
man = common.manifest(scene, mode)["frames"]
jit = tuple(man[frame]["jitter"])
pjit = tuple(man[frame - 1]["jitter"]) if frame > 0 else (0.0, 0.0)
reset = frame == 0

L = [e for e in events(run) if e.get("ev") == "launch" and e["frame"] == frame]
e5 = [e for e in L if e["fn"].startswith("rrlite_enc0")][0]
obj = {o["off"]: o.get("array") for o in e5["objects"]}
sb = rtx.state(run, frame, e5["idx"] - 1)    # after the exposure chain
s0 = rtx.state(run, frame, -1)               # before the frame
sa = rtx.state(run, frame, e5["idx"])


def arr(st, i):
    return rtx.buf(st, "array", i)


frac = os.environ.get("RRL_BL_FRAC")
defs = {} if frac is None else {"RRL_BL_FRAC": frac}
defs.update(G.xdefs())
j = J.Job("rrlfeat")
j.kernel("expo", J.spv(os.path.join(G.SH, "rrl_expo.comp"), {}, name="rrl_expo"))
j.kernel("feat", J.spv(os.path.join(G.SH, "rrl_feat.comp"), defs, name="rrl_feat"))
j.buf("wb", data=bl.bytes())
j.buf("color", data=inp["color"].astype(np.float16))
j.buf("depth", data=inp["depth"].astype(np.float32))
j.buf("mv", data=inp["mv"].astype(np.float32))
with open(os.path.join(G.ROOT, "out", "dll", "nvngx_dlss_310.9.16.dll"), "rb") as f:
    f.seek(0x134290)
    j.buf("noise", data=f.read(4096))
ecur = float(np.frombuffer(arr(sb, obj[112]).tobytes(), np.float16)[0])
eprev = arr(s0, obj[120])
eprev = float(np.frombuffer(eprev.tobytes(), np.float16)[0]) if eprev is not None else 1.0
j.buf("expo_rtx", data=np.array([ecur], np.float32))
j.buf("expo_prev", data=np.array([eprev], np.float32))
j.buf("expo_mine", size=256)
j.buf("lum", size=4 * 65536)
n4 = w * h * 4
for b in ("mvd_cur", "mve", "mvn"):
    j.buf(b, size=n4)
j.buf("hidp", size=w * h * 8)
pm = arr(s0, obj[128]); j.buf("mvd_prev", data=pm if pm is not None else np.zeros(n4, np.uint8))
ds = arr(s0, obj[152]); j.buf("dsh", data=ds if ds is not None else np.zeros(S["down"][0] * S["down"][1] * 4, np.uint8))
hd = arr(s0, obj[160]); j.buf("hid_prev", data=hd if hd is not None else np.zeros(n4, np.uint8))
j.buf("feat", size=(Wn + 2) * (Hn + 2) * 40)
bufs = {k: k for k in ("color", "depth", "mv", "noise", "expo_prev", "lum", "mvd_cur", "mvd_prev", "mve", "mvn", "dsh",
                       "hid_prev", "feat", "hidp")}
G.frame_block(j, "fb_expo", P, (w, h), OUT, jit, pjit, reset, frame, dict(bufs, expo_cur="expo_mine"), scal)
G.frame_block(j, "fb", P, (w, h), OUT, jit, pjit, reset, frame, dict(bufs, expo_cur="expo_rtx"), scal)
nlum = 960 * 540
gl = -(-nlum // 512)
sx, sy = G.shifts(frame % 2)["enc0"]
if P == "L":
    j.kernel("b0", G.spv_block(32, 1))
    j.kernel("m0", G.spv_fc(1, 32, 64))
    j.buf("e0", size=Wn * Hn * 32)
j.buf("p0", size=(Wn // 2) * (Hn // 2) * 64)
if P == "M":
    j.kernel("mf", G.spv_fc(2, 0, 64))
j.begin()
G.frame_dispatch(j, "expo", (gl, 1), "fb_expo")
G.frame_dispatch(j, "expo", (1, 2), "fb_expo")
G.frame_dispatch(j, "feat", (-(-(Wn + 2) // 16), -(-(Hn + 2) // 16)), "fb")
if P == "L":
    G.block(j, "b0", "feat", "e0", Wn, Hn, sx, sy, bl.off["enc0.g1"], o_emb=bl.off["enc0.we1"], fstride=20)
    G.fc(j, "m0", 1, "e0", "p0", Wn, Hn, Wn // 2, Hn // 2, bl.off["enc0.wm"], bl.off["enc0.bm"])
else:
    G.fc(j, "mf", 2, "feat", "p0", Wn + 2, Hn + 2, Wn // 2, Hn // 2, bl.off["enc0.wm"], bl.off["enc0.bm"], fstride=20)
j.submit()
for b in ("expo_mine", "mvd_cur", "mve", "mvn", "p0", "feat", "hidp") + (("e0",) if P == "L" else ()):
    j.dump(b)
j.run()

me = float(j.read("expo_mine", np.float32)[0])
print("%s frame %d: exposure GPU %.6f RTX %.6f %s" % (P, frame, me, ecur, "identical" if me == ecur else "DIFFERENT"))
for name, off in (("dilated", 280), ("eroded", 288), ("nondilated", 296)):
    ref = arr(sa, obj[off]).view(np.uint16)
    out = j.read({"dilated": "mvd_cur", "eroded": "mve", "nondilated": "mvn"}[name], np.uint16)
    print("  MV %-10s equal %.4f%%" % (name, 100 * np.mean(out == ref)))


def tens(key_off, H, W, C):
    a = rtx.buf(sa, "alloc", AL)[key_off:key_off + H * W * C]
    k = rtx.known(sa, "alloc", AL)
    return a, (None if k is None else k[key_off:key_off + H * W * C].astype(bool))


def report(name, out, ref, kn):
    m = np.ones(out.shape, bool) if kn is None else kn
    print("  %-14s codes equal %.4f%% (%d differ)" % (name, 100 * np.mean(out[m] == ref[m]), int(np.sum(out[m] != ref[m]))))


if P == "L":
    ref, kn = tens(0, Hn, Wn, 32)
    report("TensorOutput", j.read("e0", np.uint8), ref, kn)
ref, kn = tens(0x1cc0000, Hn // 2, Wn // 2, 64)
report("pooled", j.read("p0", np.uint8), ref, kn)
if os.environ.get("RRL_SAVE"):
    np.savez(os.path.join(J.TMP, "rrlfeat_%s_f%d.npz" % (P, frame)), feat=j.read("feat", np.float16), p0=j.read("p0", np.uint8),
             ref=ref, hidp=j.read("hidp", np.float16))
if os.environ.get("RRL_MVDIFF"):
    ref = arr(sa, obj[280]).view(np.uint16).reshape(h, w, 2)
    out = j.read("mvd_cur", np.uint16).reshape(h, w, 2)
    for p in np.argwhere(out != ref)[:6]:
        print("   diff at", p, out[tuple(p)], ref[tuple(p)], "known", rtx.known(sa, "array", obj[280]).view(np.uint16).reshape(h, w, 2)[tuple(p)] if rtx.known(sa, "array", obj[280]) is not None else None)
