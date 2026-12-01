# SPDX-License-Identifier: GPL-3.0-or-later
"""Development: intermediates of one window of rrl_block (-DRRL_DEBUG) against block_x (the bit-exact NumPy block),
on the RTX input of a dumped launch. python -I gpu/tools/rrl_dbg_block.py RUN FRAME STAGE WX WY  (STAGE enc1/enc2/tubeK)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rrl_gpu as G
import job as J
import rrl_blob
import rtx
from ev import events
import block_x as BX
import tc_model as TC
from block import stage_weights, q8, windows
from common import weights

run, frame, stage, WX, WY = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
P = run.split("_")[1]
AL = 44 if P == "L" else 45
INFO = dict(enc1=(5, 0x1cc0000, 368, 640, 64, 0x270), enc2=(6, 0x3980000, 184, 320, 96, 0x3c0))
li, off, H, W, C, base = INFO[stage]
bl, _ = rrl_blob.build(P)
T, _ = weights(P)
sb = rtx.state(run, frame, li)
raw = rtx.buf(sb, "alloc", AL)[off:off + H * W * C].copy()
x = rtx.tensor(sb, off, H, W, C, AL)
sx, sy = G.shifts(frame % 2)[stage]
j = J.Job("rrldbg")
j.kernel("b", J.spv(os.path.join(G.SH, "rrl_block.comp"), dict(C=C, MODE=0, RRL_DEBUG=1, DBG_WX=WX, DBG_WY=WY), name="rrl_dbg"))
j.buf("wb", data=bl.bytes()); j.buf("in", data=raw); j.buf("out", size=H * W * C); j.buf("dbg", size=65536)
j.begin()
G.block(j, "b", "in", "out", W, H, sx, sy, bl.off[stage + ".g1"], skip="dbg")
j.submit(); j.dump("dbg"); j.run()
d = j.read("dbg", np.float16).astype(np.float64)
X = 64 if C <= 64 else 128
AN = max(C, 32)
tok = windows(x, sx, sy)[WY, WX]
L = stage_weights(T, base, C)
x16 = tok.astype(np.float16)
g1 = (L["norm1"].astype(np.float32) * np.float32(np.sqrt(C))).astype(np.float16)
n1 = q8(BX.rmsnorm(x16, g1, first=True))
wqv = q8(L["wqv"])
q = q8(BX.mma8(n1, wqv[:X])); v = BX.mma8(n1, wqv[X:])
qh = q[:, :32]
Bm = (L["bias"][0].astype(np.float32) * np.float32(np.sqrt(np.float32(32)) * np.float32(0.5))).astype(np.float16)
S = (Bm.astype(np.float64) + np.asarray(qh, np.float64) @ np.asarray(qh, np.float64).T).astype(np.float16)


def show(name, gpu, ref):
    gpu = np.asarray(gpu, np.float64); ref = np.asarray(ref, np.float64)
    dd = np.argwhere(gpu != ref)
    print("%-6s equal %.4f%%" % (name, 100 * np.mean(gpu == ref)), "first diffs", [(tuple(p), gpu[tuple(p)], ref[tuple(p)]) for p in dd[:3]])


show("n1", d[:16 * AN].reshape(16, AN)[:, :C], n1)
show("Q h0", d[4608:4608 + 512].reshape(16, 32), qh)
show("V h0", d[5120:5120 + 512].reshape(16, 32), v[:, :32])
show("S h0", d[4096:4096 + 256].reshape(16, 16), S)
F32, F16, F64 = np.float32, np.float16, np.float64
heads = []
for hh in range(X // 32):
    qq = q[:, 32 * hh:32 * hh + 32]
    Bh = (L["bias"][hh].astype(F32) * F32(np.sqrt(F32(32)) * F32(0.5))).astype(F16)
    acc = (Bh.astype(F64) + np.asarray(qq, F64) @ np.asarray(qq, F64).T).astype(F16)
    num = BX.exp_num(acc)
    nf = num.astype(F32); a = lambda u, w: (u + w).astype(F16).astype(F32)
    Ss = []
    for hf in (0, 1):
        ln = [a(nf[..., 2 * k + hf], nf[..., 8 + 2 * k + hf]) for k in range(4)]
        Ss.append(a(a(ln[0], ln[1]), a(ln[2], ln[3])))
    rs = a(Ss[0], Ss[1]).astype(F16)
    r = TC.rcp(rs.astype(F32)).astype(F16)
    pp = (num.astype(F32) * r[..., None].astype(F32)).astype(F16)
    heads.append((pp.astype(F64) @ v[:, 32 * hh:32 * hh + 32].astype(F64)).astype(F16))
o = q8(np.concatenate(heads, -1).astype(F32))
show("O h0", d[12288:12288 + 16 * X].reshape(16, X)[:, :32], o[:, :32])
xb = (x16.astype(F32) + L["out_b"].astype(F16).astype(F32)).astype(F16)
x1 = BX.mma8(o, q8(L["wout"]), xb)
show("x1", d[6144:6144 + 16 * C].reshape(16, C), x1)
g2 = (L["norm2"].astype(F32) * F32(np.sqrt(C))).astype(F16)
show("n2", d[8192:8192 + 16 * AN].reshape(16, AN)[:, :C], q8(BX.rmsnorm(np.asarray(d[6144:6144 + 16 * C].reshape(16, C), F16), g2, first=True)))
if os.environ.get("DBG_PV"):
    hh = 0
    qq = q[:, :32]
    Bh = (L["bias"][0].astype(F32) * F32(np.sqrt(F32(32)) * F32(0.5))).astype(F16)
    acc = (Bh.astype(F64) + np.asarray(qq, F64) @ np.asarray(qq, F64).T).astype(F16)
    num = BX.exp_num(acc); nf = num.astype(F32); a = lambda u, w: (u + w).astype(F16).astype(F32)
    Ss = [a(a(a(nf[..., hf], nf[..., 8 + hf]), a(nf[..., 2 + hf], nf[..., 10 + hf])), a(a(nf[..., 4 + hf], nf[..., 12 + hf]), a(nf[..., 6 + hf], nf[..., 14 + hf]))) for hf in (0, 1)]
    rs = a(Ss[0], Ss[1]).astype(F16)
    pp = (num.astype(F32) * TC.rcp(rs.astype(F32)).astype(F16)[..., None].astype(F32)).astype(F16)
    vh = v[:, :32].astype(F64)
    prod = pp.astype(F64)[:, :, None] * vh[None]          # 16 q x 16 k x 32
    seq = np.zeros((16, 32), F32)
    for k in range(16):
        seq = (seq + prod[:, k].astype(F32)).astype(F32)
    print("token 12 col 2: exact", (prod[12, :, 2].sum()), "f16", F16(prod[12, :, 2].sum()), "f32 seq", F16(seq[12, 2]), "gpu", d[12288 + 12 * X + 2])
    o32 = q8(seq.astype(F16).astype(F32)); oe = q8((prod.sum(1)).astype(F16).astype(F32))
    gg = d[12288:12288 + 16 * X].reshape(16, X)[:, :32]
    print("f32-seq model == gpu %.4f, exact == gpu %.4f" % (np.mean(o32 == gg), np.mean(oe == gg)))
if os.environ.get("DBG_PV"):
    gp = d[4352:4352 + 256].reshape(16, 16)
    show("P h0", gp, pp)
    i = np.argwhere(gp != pp)[:1]
    if len(i):
        r_ = i[0][0]
        print("row", r_, "num", num[r_], "rs", rs[r_], "rcp f16", TC.rcp(rs[r_:r_+1].astype(F32)).astype(F16), "gpu P", gp[r_], "ref P", pp[r_])
if os.environ.get("DBG_OUT"):
    from block import from_arena
    from fp8 import from_e4m3
    z = np.load(os.path.join(J.TMP, "rrlnet_%s.npz" % stage))
    dec = lambda a_: from_arena(from_e4m3(a_.reshape(C // 32, H, W, 32).transpose(1, 2, 0, 3).reshape(H, W, C)))
    g, rr = dec(z["out"]), dec(z["ref"])
    ys = np.arange(16) // 4 + 4 * WY - sy; xs = np.arange(16) % 4 + 4 * WX - sx
    ok = (ys >= 0) & (xs >= 0) & (ys < H) & (xs < W)
    for opt in os.environ.get("DBG_OPTS", ",nofma,acc32").split(","):
        BX.OPT = opt
        y = q8(BX.block(tok[None], L)[0].astype(np.float32))
        print(repr(opt), "np==rtx %.4f np==gpu %.4f" % (np.mean(y[ok] == rr[ys[ok], xs[ok]]), np.mean(y[ok] == g[ys[ok], xs[ok]])))
    BX.OPT = ""
    # MLP slices: which slice first differs? GPU x1 -> python MLP slice by slice with exact model
    x1g = np.asarray(d[6144:6144 + 16 * C].reshape(16, C), F16)
    n2 = q8(BX.rmsnorm(x1g, g2, first=True))
    fc1 = q8(L["fc1"]); fc2 = q8(L["fc2"])
    acc = (x1g.astype(F32) + L["fc2_b"].astype(F16).astype(F32)).astype(F16)
    for j0 in range(0, fc1.shape[0], 32):
        hs = BX.mma8(n2, fc1[j0:j0 + 32], L["fc1_b"][j0:j0 + 32])
        hq = q8(BX.gelu16(hs).astype(F32))
        acc = (acc.astype(F64) + hq.astype(F64) @ fc2[:, j0:j0 + 32].T.astype(F64)).astype(F16)
    yy = q8(acc.astype(F32))
    gi = g[ys[ok], xs[ok]]
    print("python MLP from gpu x1 == gpu out %.4f" % np.mean(yy[ok] == gi))
if os.environ.get("DBG_MLP"):
    ri = rr[ys[ok], xs[ok]]
    bad = np.where((yy[ok] != ri).any(-1))[0]
    print("tokens differing (window index among ok):", bad)
    for variant in ("tc", "exact", "f32"):
        acc = (x1g.astype(F32) + L["fc2_b"].astype(F16).astype(F32)).astype(F16)
        for j0 in range(0, fc1.shape[0], 32):
            if variant == "tc":
                hs = BX.mma8(n2, fc1[j0:j0 + 32], L["fc1_b"][j0:j0 + 32])
            else:
                hacc = np.broadcast_to(np.asarray(L["fc1_b"][j0:j0 + 32], F16).astype(F64), (16, 32)).copy()
                for k0 in range(0, C, 32):
                    t = hacc + n2[:, k0:k0 + 32].astype(F64) @ fc1[j0:j0 + 32, k0:k0 + 32].T.astype(F64)
                    hacc = (t.astype(F32) if variant == "f32" else t).astype(F16).astype(F64)
                hs = hacc.astype(F16)
            hq = q8(BX.gelu16(hs).astype(F32))
            t = acc.astype(F64) + hq.astype(F64) @ fc2[:, j0:j0 + 32].T.astype(F64)
            acc = (t.astype(F32) if variant == "f32" else t).astype(F16)
        y2 = q8(acc.astype(F32))
        print(variant, "== rtx %.4f" % np.mean(y2[ok] == ri), "bad tokens", np.where((y2[ok] != ri).any(-1))[0])
if os.environ.get("DBG_TOK"):
    t_ = int(os.environ["DBG_TOK"])
    print("x in  max |.|", np.abs(tok[t_]).max(), "x1 max", np.abs(x1g[t_].astype(F32)).max())
    sq = (x1g[t_].astype(F32) ** 2).astype(F16)
    print("ss lane_tree", BX.lane_tree(sq[None])[0], "exact", (x1g[t_].astype(F64) ** 2).sum())
    sq0 = (x16[t_].astype(F32) ** 2).astype(F16)
    print("ss1 lane_tree", BX.lane_tree(sq0[None])[0], "exact", (x16[t_].astype(F64) ** 2).sum())
    print("rtx out", rr[ys[t_], xs[t_]][:12]); print("gpu out", g[ys[t_], xs[t_]][:12])
if os.environ.get("DBG_ORD"):
    from block import arena_idx
    t_ = 12
    def lt(sqv, comb):
        st = sqv[arena_idx(C)].astype(F32); a_ = lambda u, w: np.float32(np.float16(u + w))
        halves = []
        for hf in (0, 1):
            lanes = []
            for q_ in range(4):
                def grp(o_):
                    Pp = [a_(st[32 * k + o_ + 4 * q_ + hf], st[32 * k + o_ + 4 * q_ + 2 + hf]) for k in range(3)]
                    return comb(Pp, a_)
                lanes.append(a_(grp(0), grp(16)))
            halves.append(a_(a_(lanes[0], lanes[1]), a_(lanes[2], lanes[3])))
        return np.float16(a_(halves[0], halves[1]))
    combs = {"(01)2": lambda P, a: a(a(P[0], P[1]), P[2]), "0(12)": lambda P, a: a(P[0], a(P[1], P[2])), "(02)1": lambda P, a: a(a(P[0], P[2]), P[1])}
    sq = (x1g[t_].astype(F32) ** 2).astype(F16)
    for nm, cb in combs.items():
        ss = lt(sq, cb)
        s_ = np.float16(np.float32(ss) + np.float32(np.float16(2 ** -13)))
        r_ = np.float16(1 / np.sqrt(np.float64(s_)))
        rg = (np.float32(r_) * g2.astype(F32)).astype(F16)
        n2t = q8((x1g[t_].astype(F32) * rg.astype(F32)).astype(F16).astype(F32))
        acc = (x1g[t_].astype(F32) + L["fc2_b"].astype(F16).astype(F32)).astype(F16)
        for j0 in range(0, fc1.shape[0], 32):
            hs = BX.mma8(n2t[None], fc1[j0:j0 + 32], L["fc1_b"][j0:j0 + 32])[0]
            hq = q8(BX.gelu16(hs).astype(F32))
            acc = (acc.astype(F64) + hq.astype(F64) @ fc2[:, j0:j0 + 32].T.astype(F64)).astype(F16)
        print(nm, "ss", ss, "out==rtx %.3f" % np.mean(q8(acc.astype(F32)) == rr[ys[t_], xs[t_]]))
