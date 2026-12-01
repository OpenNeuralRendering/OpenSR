# SPDX-License-Identifier: GPL-3.0-or-later
"""rrl_post / rrl_down (RRLite post and 3:2 output) fed with the RTX 5060 Ti dump state before each launch, outputs
compared with the RTX buffers after it (InternalHistory, OutputHistRes, DownsampledHistory, output) and the final
frame with the RTX 50 reference frame.
    python -I gpu/tools/rrl_test_post.py RUN FRAME [--frac N]     (RUN = dump_L_f0-1 / dump_M_f0-1 / dump_L_f7-8)
--frac N compiles the kernels with RRL_BL_FRAC=N (bilinear weight fraction bits, 0 = exact float weights)."""
import os, sys, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rrl_gpu as G
import job as J
import rtx
from ev import events
from common import load_inputs, nv_frame, psnr

run, frame = sys.argv[1], int(sys.argv[2])
frac = int(sys.argv[sys.argv.index("--frac") + 1]) if "--frac" in sys.argv else None
P = run.split("_")[1]
RUNS = rtx.RUNS


def launch(fn_prefix):
    for e in events(run):
        if e.get("ev") == "launch" and e["frame"] == frame and e["fn"].startswith(fn_prefix):
            p = open(os.path.join(RUNS, run, "trace", e["param_file"]), "rb").read()
            return e, p, {o["off"]: o.get("array") for o in e["objects"]}
    raise KeyError(fn_prefix)


ep_, pp, po = launch("rrlite_post")
ed_, dp, do = launch("rrlite_downsample")
sb, sa = rtx.state(run, frame, ep_["idx"] - 1), rtx.state(run, frame, ep_["idx"])
sd = rtx.state(run, frame, ed_["idx"])
f32 = lambda o: struct.unpack_from("<f", pp, o)[0]
gate, jx, jy = f32(120), f32(132), f32(136)
Wi, Hi, w, h = struct.unpack_from("<4i", pp, 140)
reset = pp[168]
inp = load_inputs("city", "quality", frame)
assert inp["render"] == (w, h)

defs = {} if frac is None else {"RRL_BL_FRAC": frac}
defs.update(G.xdefs())
for k_ in ("EX2_POS", "EX2_NEG"):
    if os.environ.get(k_):
        defs[k_] = os.environ[k_]
taps = 4 if P == "L" else 3
j = J.Job("rrlpost")
j.kernel("post", J.spv(os.path.join(G.SH, "rrl_post.comp"), dict(TAPS=taps, **defs), name="rrl_post%d_%s_%s" % (taps, frac, "_".join("%s%s" % kv for kv in sorted(defs.items())))))
j.kernel("down", J.spv(os.path.join(G.SH, "rrl_down.comp"), defs, name="rrl_down_%s_%s" % (frac, "_".join("%s%s" % kv for kv in sorted(defs.items())))))


def arr(st, i):
    return rtx.buf(st, "array", i)


def expo(st, i):
    if arr(st, i) is None:
        return np.zeros(1, np.float32)
    return np.array([float(np.frombuffer(arr(st, i)[:2].tobytes(), np.float16)[0])], np.float32)


bufs = dict(color="color", expo_cur="ec", expo_prev="ep", ajab="ajab", mvec="mvec", aniso="aniso", ih_prev="ihp",
            mvd_cur="mvd", mve="mve", mvn="mvn", ih_cur="ihc", ohr="ohr", dsh="dsh", out_="out")
j.buf("color", data=inp["color"].astype(np.float16))
j.buf("ec", data=expo(sb, po[16]))
j.buf("ep", data=expo(sb, po[24]))
for k, off, bpp in (("ajab", 32, 4), ("mvec", 40, 4), ("aniso", 48, 8), ("ihp", 56, 8), ("mvd", 64, 4), ("mve", 72, 4), ("mvn", 80, 4)):
    a = arr(sb, po[off])
    if a is None:
        print("note: array %d (%s) not in the dump before the post: zeros" % (po[off], k))
        a = np.zeros((Wi * Hi if k == "ihp" else w * h) * bpp, np.uint8)
    j.buf(k, data=a)
j.buf("ihc", size=Wi * Hi * 8)
j.buf("ohr", size=Wi * Hi * 4)
Wd, Hd = (Wi + 1) // 2, (Hi + 1) // 2
j.buf("dsh", size=Wd * Hd * 4)
j.buf("ohr_rtx", data=rtx.buf(sd, "alloc", 8)[:Wi * Hi * 4])
j.buf("out", size=1920 * 1080 * 8)
j.buf("out_r", size=1920 * 1080 * 8)
scal = dict(gate=gate, k_scale=8.0, k_tanh=0.0)
G.frame_block(j, "fb", P, (w, h), (1920, 1080), (jx, jy), (0.0, 0.0), reset, frame, bufs, scal)
G.frame_block(j, "fbr", P, (w, h), (1920, 1080), (jx, jy), (0.0, 0.0), reset, frame, dict(bufs, ohr="ohr_rtx", out_="out_r"), scal)
j.begin()
G.frame_dispatch(j, "post", (-(-Wi // 16), -(-Hi // 32)), "fb")
G.frame_dispatch(j, "down", (1920 // 16, 1080 // 16 + 1), "fb")
G.frame_dispatch(j, "down", (1920 // 16, 1080 // 16 + 1), "fbr")
j.submit()
for b in ("ihc", "ohr", "dsh", "out", "out_r"):
    j.dump(b)
j.run()


def cmp(name, ours, ref, kn=None):
    ours = np.asarray(ours); ref = np.asarray(ref)
    m = np.ones(ref.shape, bool) if kn is None else kn
    eq = np.mean(ours[m] == ref[m]) * 100
    extra = ""
    if ours.dtype == np.uint32:     # also per byte, as the interpreter reports (tools/rtxdump/emu_launch.py)
        ob, rb = ours[m].view(np.uint8), ref[m].view(np.uint8)
        extra = ", bytes %.4f%%" % (100 * np.mean(ob == rb))
    print("%-34s equal %.4f%%  (%d differ)%s" % (name, eq, int(np.sum(ours[m] != ref[m])), extra), flush=True)


def kn32(st, kind, i, n):
    k = rtx.known(st, kind, i)
    return None if k is None else k[:4 * n].reshape(n, 4).all(1)


ih_ref = arr(sa, po[96]).view(np.uint16)
ih = j.read("ihc", np.uint16)
kih = rtx.known(sa, "array", po[96])
cmp("InternalHistory (f16 values)", ih, ih_ref, None if kih is None else kih.reshape(-1, 2).all(1))
ihf, ihr = ih.view(np.float16).astype(np.float32), ih_ref.view(np.float16).astype(np.float32)
d = np.abs(ihf - ihr)
print("    max |diff| %.4g, 1-ulp-or-less share %.4f%%" % (d.max(), 100 * np.mean(np.abs(ih.astype(np.int32) - ih_ref.astype(np.int32)) <= 1)))
cmp("OutputHistRes (u32)", j.read("ohr", np.uint32), rtx.buf(sa, "alloc", 8)[:Wi * Hi * 4].view(np.uint32), kn32(sa, "alloc", 8, Wi * Hi))
cmp("DownsampledHistory (u32)", j.read("dsh", np.uint32), arr(sa, po[112])[:Wd * Hd * 4].view(np.uint32), kn32(sa, "array", po[112], Wd * Hd))
out_id = do[32]
oref = arr(sd, out_id).view(np.float16).reshape(1080, 1920, 4)
for name, b in (("output (our post)", "out"), ("output (RTX OutputHistRes)", "out_r")):
    o = j.read(b, np.float16, (1080, 1920, 4))
    cmp(name + " f16", o.view(np.uint16), oref.view(np.uint16))
    print("    PSNR vs RTX buffer %.2f dB" % psnr(o, oref), end="")
    nv = nv_frame("city", "quality", P, frame)
    print(("   vs RTX 50 frame %.2f dB" % psnr(o, nv)) if nv is not None else "", flush=True)
if os.environ.get("RRL_DIAG"):
    o = j.read("out_r", np.uint16).reshape(1080, 1920, 4).astype(np.int32)
    r = oref.view(np.uint16).astype(np.int32)
    d = o - r
    for c in range(4):
        u, n = np.unique(d[..., c], return_counts=True)
        print("ch%d ulp diffs" % c, dict(zip(u.tolist(), n.tolist())))
if os.environ.get("RRL_MAP"):
    o = j.read("ohr", np.uint32).reshape(Hi, Wi); r = rtx.buf(sa, "alloc", 8)[:Wi * Hi * 4].view(np.uint32).reshape(Hi, Wi)
    dd = o != r
    print("rows even/odd", dd[0::2].mean(), dd[1::2].mean(), " cols even/odd", dd[:, 0::2].mean(), dd[:, 1::2].mean())
    for y in range(0, Hi, 90):
        print("".join("#" if dd[y:y + 90, x:x + 90].mean() > .2 else ("+" if dd[y:y + 90, x:x + 90].mean() > .05 else ".") for x in range(0, Wi, 90)))
    def ch(v, s, m): return (v >> s) & m
    for s, m in ((0, 2047), (11, 2047), (22, 1023)):
        dv = ch(o, s, m).astype(np.int64) - ch(r, s, m).astype(np.int64)
        u, c = np.unique(np.clip(dv, -5, 5), return_counts=True); print("chan diff", dict(zip(u.tolist(), c.tolist())))
if os.environ.get("RRL_SAVE"):
    np.save(os.path.join(J.TMP, "post_ohr_%s_%d.npy" % (run, frame)), j.read("ohr", np.uint32).reshape(Hi, Wi))
    np.save(os.path.join(J.TMP, "post_ih_%s_%d.npy" % (run, frame)), j.read("ihc", np.uint16).reshape(Hi, Wi, 4))
