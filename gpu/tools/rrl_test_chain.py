# SPDX-License-Identifier: GPL-3.0-or-later
"""A whole RRLite frame on the Vulkan harness, chained (each kernel reads what ours wrote, as the runtime does), from
the kit inputs and the RTX state before the frame; every stage output compared with the RTX buffer after its launch.
Shows where the chain drifts from the RTX (the per-stage tests feed the RTX input to every stage).
    python -I gpu/tools/rrl_test_chain.py RUN FRAME"""
import os, sys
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
P = run.split("_")[1]
AL = 44 if P == "L" else 45
bl, scal = rrl_blob.build(P)
inp = common.load_inputs("city", "quality", frame)
w, h = inp["render"]
OUT = (1920, 1080)
S = G.sizes((w, h), OUT)
Wn, Hn = S["net"]
Wi, Hi = S["internal"]
Wd, Hd = S["down"]
man = common.manifest("city", "quality")["frames"]
jit = tuple(man[frame]["jitter"])
pjit = tuple(man[frame - 1]["jitter"]) if frame > 0 else jit
reset = frame == 0
Ls = [e for e in events(run) if e.get("ev") == "launch" and e["frame"] == frame]
byname = {}
for e in Ls:
    byname.setdefault(e["fn"].split("_")[1] if e["fn"].startswith("rrlite_") else e["fn"], []).append(e)
e5 = byname["enc0"][0]
obj5 = {o["off"]: o.get("array") for o in e5["objects"]}
s0 = rtx.state(run, frame, -1)
arr = lambda st, i: rtx.buf(st, "array", i)

j = J.Job("rrlchain")
K = dict(expo=J.spv(os.path.join(G.SH, "rrl_expo.comp"), {}, name="rrl_expo"),
         feat=J.spv(os.path.join(G.SH, "rrl_feat.comp"), {}, name="rrl_feat"),
         head=J.spv(os.path.join(G.SH, "rrl_head.comp"), dict(FOLDED=int(P == "M")), name="rrl_head%d" % int(P == "M")),
         post=J.spv(os.path.join(G.SH, "rrl_post.comp"), dict(TAPS=4 if P == "L" else 3), name="rrl_post%d" % (4 if P == "L" else 3)),
         down=J.spv(os.path.join(G.SH, "rrl_down.comp"), {}, name="rrl_down"),
         b64=G.spv_block(64, 0), b96=G.spv_block(96, 0), b128=G.spv_block(128, 0), d96=G.spv_block(96, 2), d64=G.spv_block(64, 2),
         m64=G.spv_fc(1, 64, 96), m96=G.spv_fc(1, 96, 128), u128=G.spv_fc(3, 128, 96), u96=G.spv_fc(3, 96, 64), u64=G.spv_fc(3, 64, 32))
if P == "L":
    K.update(b32=G.spv_block(32, 1), d32=G.spv_block(32, 2, outf16=True), m32=G.spv_fc(1, 32, 64))
else:
    K.update(mf=G.spv_fc(2, 0, 64))
for k, v in K.items():
    j.kernel(k, v)
N = Wn * Hn
j.buf("wb", data=bl.bytes())
if G.FP8:
    j.buf("wb8", data=G.wb8(bl))
j.buf("color", data=inp["color"].astype(np.float16))
j.buf("depth", data=inp["depth"].astype(np.float32))
j.buf("mv", data=inp["mv"].astype(np.float32))
with open(os.path.join(G.ROOT, "out", "dll", "nvngx_dlss_310.9.16.dll"), "rb") as f:
    f.seek(0x134290)
    j.buf("noise", data=f.read(4096))
ep = arr(s0, obj5[120])
j.buf("expo_prev", data=np.array([float(np.frombuffer(ep.tobytes(), np.float16)[0]) if ep is not None else 1.0], np.float32))
j.buf("expo_cur", size=256)
j.buf("lum", size=4 * 65536)
n4 = w * h * 4
for b in ("mvd_cur", "mve", "mvn", "hid_cur", "ajab", "mvec"):
    j.buf(b, size=n4)
for b in ("hidp", "aniso"):
    j.buf(b, size=w * h * 8)
z = lambda n: np.zeros(n, np.uint8)
pm = arr(s0, obj5[128]); j.buf("mvd_prev", data=pm if pm is not None else z(n4))
ds = arr(s0, obj5[152]); j.buf("dsh", data=ds if ds is not None else z(Wd * Hd * 4))
hd = arr(s0, obj5[160]); j.buf("hid_prev", data=hd if hd is not None else z(n4))
pp = [e for e in Ls if e["fn"].startswith("rrlite_post")][0]
objp = {o["off"]: o.get("array") for o in pp["objects"]}
ihp = arr(s0, objp[56]); j.buf("ih_prev", data=ihp if ihp is not None else z(Wi * Hi * 8))
j.buf("ih_cur", size=Wi * Hi * 8); j.buf("ohr", size=Wi * Hi * 4); j.buf("out_", size=OUT[0] * OUT[1] * 8)
j.buf("feat", size=(Wn + 2) * (Hn + 2) * 40)
for n, sz in (("e0", N * 32), ("p0", N // 4 * 64), ("e1", N // 4 * 64), ("p1", N // 16 * 96), ("e2", N // 16 * 96), ("p2", N // 64 * 128),
              ("tA", N // 64 * 128), ("tB", N // 64 * 128), ("u2", N // 16 * 96), ("d2", N // 16 * 96), ("u1", N // 4 * 64),
              ("d1", N // 4 * 64), ("u0", N * 32), ("dec0h", N * 64)):
    j.buf(n, size=sz)
bufs = {k: k for k in ("color", "depth", "mv", "noise", "expo_cur", "expo_prev", "lum", "mvd_cur", "mvd_prev", "mve", "mvn", "dsh",
                       "hid_cur", "hid_prev", "feat", "hidp", "aniso", "ajab", "mvec", "ih_cur", "ih_prev", "ohr", "out_")}
bufs["dec0"] = "dec0h" if P == "L" else "u0"
G.frame_block(j, "fb", P, (w, h), OUT, jit, pjit, reset, frame, bufs, scal)
sh = G.shifts(frame % 2)
o = bl.off
j.begin()
if os.environ.get("RRL_STAMPS"):           # per-kernel GPU time (hold gpu-timing.lock)
    _d = j.dispatch
    def _ds(k, *a):
        _d(k, *a); j.stamp(k)
    j.stamp("start")
    j.dispatch = _ds
REPS = int(os.environ.get("RRL_REPS", "1"))   # with RRL_STAMPS: repeat the frame (warm clocks), time per frame


def chain():
    G.frame_dispatch(j, "expo", (-(-(960 * 540) // 512), 1), "fb")
    G.frame_dispatch(j, "expo", (1, 2), "fb")
    G.frame_dispatch(j, "feat", (-(-(Wn + 2) // 16), -(-(Hn + 2) // 16)), "fb")
    if P == "L":
        G.block(j, "b32", "feat", "e0", Wn, Hn, *sh["enc0"], o["enc0.g1"], o_emb=o["enc0.we1"], fstride=20)
        G.fc(j, "m32", 1, "e0", "p0", Wn, Hn, Wn // 2, Hn // 2, o["enc0.wm"], o["enc0.bm"])
    else:
        G.fc(j, "mf", 2, "feat", "p0", Wn + 2, Hn + 2, Wn // 2, Hn // 2, o["enc0.wm"], o["enc0.bm"], fstride=20)
    G.block(j, "b64", "p0", "e1", Wn // 2, Hn // 2, *sh["enc1"], o["enc1.g1"])
    G.fc(j, "m64", 1, "e1", "p1", Wn // 2, Hn // 2, Wn // 4, Hn // 4, o["enc1.wm"], o["enc1.bm"])
    G.block(j, "b96", "p1", "e2", Wn // 4, Hn // 4, *sh["enc2"], o["enc2.g1"])
    G.fc(j, "m96", 1, "e2", "p2", Wn // 4, Hn // 4, Wn // 8, Hn // 8, o["enc2.wm"], o["enc2.bm"])
    src = ["p2", "tA", "tB", "tA", "tB", "tA"]
    dst = ["tA", "tB", "tA", "tB", "tA", "tB"]
    for k in range(6):
        G.block(j, "b128", src[k], dst[k], Wn // 8, Hn // 8, *sh["tube%d" % k], o["tube%d.g1" % k])
    G.fc(j, "u128", 3, "tB", "u2", Wn // 8, Hn // 8, Wn // 4, Hn // 4, o["dec2.wu"], o["dec2.bu"])
    G.block(j, "d96", "u2", "d2", Wn // 4, Hn // 4, *sh["dec2"], o["dec2.g1"], skip="e2")
    G.fc(j, "u96", 3, "d2", "u1", Wn // 4, Hn // 4, Wn // 2, Hn // 2, o["dec1.wu"], o["dec1.bu"])
    G.block(j, "d64", "u1", "d1", Wn // 2, Hn // 2, *sh["dec1"], o["dec1.g1"], skip="e1")
    G.fc(j, "u64", 3, "d1", "u0", Wn // 2, Hn // 2, Wn, Hn, o["dec0.wu"], o["dec0.bu"])
    if P == "L":
        G.block(j, "d32", "u0", "dec0h", Wn, Hn, *sh["dec0"], o["dec0.g1"], skip="e0")
    G.frame_dispatch(j, "head", (-(-w // 16), -(-h // 16)), "fb")
    G.frame_dispatch(j, "post", (-(-Wi // 16), -(-Hi // 32)), "fb")
    G.frame_dispatch(j, "down", (-(-OUT[0] // 16), -(-OUT[1] // 16)), "fb")


for _ in range(REPS):
    chain()
j.submit()
names = ["e0", "p0", "e1", "p1", "e2", "p2", "tB", "d2", "d1", "aniso", "ajab", "mvec", "hid_cur", "ih_cur", "ohr", "dsh", "out_"]
for n in names:
    j.dump(n)
st_ = j.run()
if os.environ.get("RRL_STAMPS"):
    tot = {}
    for (a_, ta), (b_, tb) in zip(st_, st_[1:]):
        tot[b_] = tot.get(b_, 0) + tb - ta
    for k_, v_ in sorted(tot.items(), key=lambda t: -t[1]):
        print("  %-8s %.3f ms" % (k_, v_ / REPS))
    print("  total %.3f ms" % ((st_[-1][1] - st_[0][1]) / REPS))


def after(fn, k=0):
    return rtx.state(run, frame, byname[fn][k]["idx"])


def cmpb(name, out, ref, kn=None):
    if ref is None:
        print("  %-10s (no RTX data)" % name); return
    out = out[:ref.size]
    m = np.ones(ref.shape, bool) if kn is None else kn.astype(bool)
    print("  %-10s equal %.4f%%" % (name, 100 * np.mean(out[m] == ref[m])), flush=True)


def tens(st, off, n):
    a = rtx.buf(st, "alloc", AL)
    k = rtx.known(st, "alloc", AL)
    return a[off:off + n], (None if k is None else k[off:off + n])


T = [("e0", "enc0", 0, 0, N * 32), ("p0", "enc0", 0, 0x1cc0000, N // 4 * 64), ("e1", "enc1", 0, 0x2b20000, N // 4 * 64),
     ("p1", "enc1", 0, 0x3980000, N // 16 * 96), ("e2", "enc2", 0, 0x1cc0000, N // 16 * 96), ("p2", "enc2", 0, 0x2224000, N // 64 * 128),
     ("tB", "enc3", 5, 0x25bc000, N // 64 * 128), ("d2", "dec2", 0, 0x3980000, N // 16 * 96), ("d1", "dec1", 0, 0x1cc0000, N // 4 * 64)]
print("%s frame %d, chained:" % (P, frame))
for n, fn, k, off, sz in T:
    if n == "e0" and P == "M":
        continue
    cmpb(n, j.read(n, np.uint8), *tens(after(fn, k), off, sz))
d0 = byname["dec0"][0]
od = {x["off"]: x.get("array") for x in d0["objects"]}
sd = rtx.state(run, frame, d0["idx"])
for n, off in (("aniso", 152), ("ajab", 136), ("mvec", 144), ("hid_cur", 128)):
    cmpb(n, j.read(n, np.uint8), arr(sd, od[off]))
spo = rtx.state(run, frame, pp["idx"])
cmpb("ih_cur", j.read("ih_cur", np.uint8), arr(spo, objp[96]))
cmpb("dsh", j.read("dsh", np.uint8), arr(spo, objp[112]))
out = j.read("out_", np.float16).reshape(OUT[1], OUT[0], 4)
ref = common.nv_frame("city", "quality", P, frame)
if ref is not None:
    print("  output    equal %.4f%%  PSNR %.2f dB" % (100 * np.mean(out == ref), common.psnr(out, ref)))
