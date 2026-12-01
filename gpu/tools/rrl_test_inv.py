# SPDX-License-Identifier: GPL-3.0-or-later
"""Kernel tests of the RRLite frame kernels on the Vulkan harness (osr_run) against NumPy models of what the kernels
are written to compute (the PTX semantics in their headers), on synthetic inputs: no dumps, no weights, a few seconds.
    python -I gpu/tools/rrl_test_inv.py [--only NAME,...]
  feat-mvlo  rrl_feat MV surfaces (dilated / eroded / non-dilated, f16) from random depth and motion: 3 x 3 clamped
             dilation (largest / smallest inverted depth, first in scan order), scale internal / render x mv_scale.
  feat-mvhi  the same with output-size vectors (mv_hi): the texel floor((p + 0.5 - jitter) output / render), clamped,
             scale internal / output x mv_scale, for all three; random field, so a wrong texel shows.
  feat-drs   rrl_feat hidden state at the reprojection (hidp) when last frame's render size differs (prev_render): a
             +1 / -1 quadrant pattern in the last frame's HiddenHistory and a different value past its size; away from
             the quadrant edges every pixel must read exactly +1 or -1 (filter weights sum to 1), so a wrong size,
             stride or scale shows. Needs no filter model (rrl_filter.glsl stays free to change).
  down-ldr / down-hdr  rrl_down (3:2 output) from random OutputHistRes codes: separable 5-tap f16 fma chain from 0,
             clamped to the taps, mirrored weights by parity, texels clamped; LDR: the filtered value bit exact; HDR:
             log -> linear with exp2, <= 1 f16 ulp (the GPU's exp2); alpha from the render colour under the pixel.
Prints OK|FALHA <case> <measure> per case and exits 1 on any failure."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rrl_gpu as G
import job as J

F32, F16 = np.float32, np.float16
SCAL = dict(gate=1.0, k_scale=8.0, k_tanh=1.0)
fails = []


def report(ok, case, msg):
    print("%s %s %s" % ("OK   " if ok else "FALHA", case, msg), flush=True)
    if not ok:
        fails.append(case)


def feat_job(tag, w, h, out, mv, depth, jit=(0.0, 0.0), pjit=(0.0, 0.0), mv_scale=(1.0, 1.0), mv_hi=0, reset=1,
             prev_render=None, hid_prev=None, mvd_prev=None, defs=None, color=None, frame_index=0):
    """runs rrl_feat once; returns the dumped mvd_cur / mve / mvn (h, w, 2) f16 and hidp (h, w, 4) f16"""
    S = G.sizes((w, h), out)
    Wn, Hn = S["net"]
    j = J.Job(tag)
    j.kernel("feat", J.spv(os.path.join(G.SH, "rrl_feat.comp"), defs or {}, name="rrl_feat" + "".join(sorted(defs or {}))))
    rng = np.random.default_rng(1)
    j.buf("color", data=color if color is not None else rng.uniform(0, 2, (h, w, 4)).astype(F16))
    j.buf("depth", data=np.ascontiguousarray(depth, F32))
    j.buf("mv", data=np.ascontiguousarray(mv, F32))
    noise = rng.integers(0, 65536, 2048).astype(np.uint16)
    j.buf("noise", data=noise)
    j.buf("expo_cur", data=np.array([1.0], F32))
    j.buf("expo_prev", data=np.array([1.0], F32))
    n4 = w * h * 4
    for b in ("mvd_cur", "mve", "mvn"):
        j.buf(b, size=n4)
    j.buf("hidp", size=w * h * 8)
    PR = prev_render or (w, h)
    if mvd_prev is None:
        j.buf("mvd_prev", size=max(PR[0] * PR[1], w * h) * 4)
    else:
        j.buf("mvd_prev", data=mvd_prev)
    j.buf("dsh", data=rng.integers(0, 1 << 30, S["down"][0] * S["down"][1]).astype(np.uint32))
    j.buf("hid_prev", data=hid_prev if hid_prev is not None else np.zeros(max(PR[0] * PR[1], w * h), np.uint32))
    j.buf("feat", size=(Wn + 2) * (Hn + 2) * 40)
    bufs = {k: k for k in ("color", "depth", "mv", "noise", "expo_cur", "expo_prev", "mvd_cur", "mvd_prev", "mve", "mvn", "dsh",
                           "hid_prev", "feat", "hidp")}
    G.frame_block(j, "fb", "M", (w, h), out, jit, pjit, reset, frame_index, bufs, SCAL, mv_scale=mv_scale, prev_render=prev_render, mv_hi=mv_hi)
    j.begin()
    G.frame_dispatch(j, "feat", (-(-(Wn + 2) // 16), -(-(Hn + 2) // 16)), "fb")
    j.submit()
    for b in ("mvd_cur", "mve", "mvn", "hidp", "feat"):
        j.dump(b)
    j.run()
    r = {b: j.read(b, F16).reshape(h, w, 2) for b in ("mvd_cur", "mve", "mvn")}
    r["feat"] = j.read("feat", F16)
    r["noise"] = noise
    r["hidp"] = j.read("hidp", F16).reshape(h, w, 4)
    return r


def pz(v):
    v = np.asarray(v, F32).copy()
    v[v == 0] = 0.0      # -0 -> +0
    return v


def same16(a, b):
    return int((np.asarray(a, F16).view(np.uint16) != np.asarray(b, F16).view(np.uint16)).sum())


def t_feat_mvlo():
    rng = np.random.default_rng(7)
    for (w, h), out in (((1280, 720), (1920, 1080)), ((1001, 563), (1920, 1080)), ((37, 21), (61, 33))):
        Wi, Hi = G.sizes((w, h), out)["internal"]
        depth = rng.uniform(0, 1, (h, w)).astype(F32)
        depth[rng.uniform(size=(h, w)) < 0.2] = 0.5                      # ties: the first in scan order stays
        mv = (rng.normal(0, 8, (h, w, 2))).astype(F32)
        mv[rng.uniform(size=(h, w)) < 0.05] = -0.0
        ms = (F32(0.75), F32(-1.25))
        r = feat_job("inv_mvlo", w, h, out, mv, depth, jit=(0.3, -0.2), mv_scale=ms)
        # model
        pad = np.pad(depth, 1, mode="edge")
        best = depth.copy(); worst = depth.copy()
        yy, xx = np.mgrid[0:h, 0:w]
        pb = np.stack([yy, xx], -1); pw = pb.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                v = pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                qy, qx = np.clip(yy + dy, 0, h - 1), np.clip(xx + dx, 0, w - 1)
                m = v > best; best = np.where(m, v, best); pb[m] = np.stack([qy, qx], -1)[m]
                m = v < worst; worst = np.where(m, v, worst); pw[m] = np.stack([qy, qx], -1)[m]
        sc = np.array([F32(F32(Wi) / F32(w)) * ms[0], F32(F32(Hi) / F32(h)) * ms[1]], F32)
        a = (sc * pz(mv[pb[..., 0], pb[..., 1]])).astype(F32).astype(F16)
        b = (sc * pz(mv[pw[..., 0], pw[..., 1]])).astype(F32).astype(F16)
        c = (sc * pz(mv)).astype(F32).astype(F16)
        nd = [same16(r["mvd_cur"], a), same16(r["mve"], b), same16(r["mvn"], c)]
        report(not any(nd), "feat-mvlo", "%dx%d -> %dx%d: valores diferentes (dilatado, erodido, do pixel) %s (limite 0)" % (w, h, out[0], out[1], nd))


def t_feat_mvhi():
    rng = np.random.default_rng(8)
    for (w, h), out, jit in (((1280, 720), (1920, 1080), (0.3, -0.45)), ((1114, 626), (1920, 1080), (-0.49, 0.2)),
                             ((960, 540), (3840, 2160), (0.1, 0.4)), ((37, 21), (61, 33), (-0.3, -0.3))):
        Wi, Hi = G.sizes((w, h), out)["internal"]
        O = out
        mv = rng.normal(0, 8, (O[1], O[0], 2)).astype(F32)
        mv[rng.uniform(size=(O[1], O[0])) < 0.05] = -0.0
        ms = (F32(1.0), F32(-0.5))
        r = feat_job("inv_mvhi", w, h, out, mv, np.zeros((h, w), F32), jit=jit, mv_scale=ms, mv_hi=1)
        yy, xx = np.mgrid[0:h, 0:w]
        qx = ((xx.astype(F32) + F32(0.5)) - F32(jit[0])).astype(F32) * (F32(O[0]) / F32(w))
        qy = ((yy.astype(F32) + F32(0.5)) - F32(jit[1])).astype(F32) * (F32(O[1]) / F32(h))
        ix = np.clip(np.floor(qx.astype(F32)).astype(int), 0, O[0] - 1)
        iy = np.clip(np.floor(qy.astype(F32)).astype(int), 0, O[1] - 1)
        sc = np.array([F32(F32(Wi) / F32(O[0])) * ms[0], F32(F32(Hi) / F32(O[1])) * ms[1]], F32)
        a = (sc * pz(mv[iy, ix])).astype(F32).astype(F16)
        nd = [same16(r[k], a) for k in ("mvd_cur", "mve", "mvn")]
        report(not any(nd), "feat-mvhi", "%dx%d, MV %dx%d, jitter %s: valores diferentes %s (limite 0)" % (w, h, O[0], O[1], jit, nd))


def t_feat_drs():
    for (w, h), PR in (((1280, 720), (960, 540)), ((1001, 563), (1280, 720)), ((1280, 720), (1280, 720)), ((640, 360), (1279, 719))):
        out = (1920, 1080)
        hx, hy = PR[0] // 2, PR[1] // 2
        YY, XX = np.mgrid[0:PR[1], 0:PR[0]]
        neg = (XX >= hx) ^ (YY >= hy)
        code = np.where(neg, np.uint32(0x81818181), np.uint32(0x7F7F7F7F))      # -127 / +127 in the four channels
        n = max(PR[0] * PR[1], w * h) + 4096
        hid = np.full(n, 0x40404040, np.uint32)                                  # past the last frame's size: 64 / 127
        hid[:PR[0] * PR[1]] = code.ravel()
        r = feat_job("inv_drs", w, h, out, np.zeros((h, w, 2), F32), np.zeros((h, w), F32), reset=0, prev_render=PR, hid_prev=hid)
        hp = r["hidp"].astype(np.float32)

        def cls(n_out, n_prev, half):
            s = (np.arange(n_out) + 0.5) / n_out * n_prev - 0.5                   # texel space in the last frame's image
            lo, hi = np.floor(s) - 1, np.floor(s) + 2                             # a texel of margin for the rounding
            return np.where(hi < half, 0, np.where(lo >= half, 1, -1))
        cx, cy = cls(w, PR[0], hx), cls(h, PR[1], hy)
        CX, CY = np.meshgrid(cx, cy)
        pure = (CX >= 0) & (CY >= 0)
        want = np.where((CX == 1) ^ (CY == 1), -1.0, 1.0)
        bad = int((np.abs(hp - want[..., None]) > 0)[pure].sum())
        rng_ = int((np.abs(hp) > 1).sum())
        report(bad == 0 and rng_ == 0, "feat-drs", "render %dx%d, quadro anterior %dx%d: %d pixels conferidos, %d valores errados, %d fora de [-1, 1] (limite 0)" %
               (w, h, PR[0], PR[1], int(pure.sum()), bad, rng_))


def t_feat_hilo():
    """uniform motion, flat depth: rrl_feat with render-size vectors v (mvlo) and output-size vectors v out / render
    (mvhi, exact ratio) must give the same bits in every output (features, MV surfaces, hidp), history included"""
    rng = np.random.default_rng(11)
    for (w, h), out, v in (((1280, 720), (1920, 1080), (-2.125, 0.0)), ((960, 540), (1920, 1080), (1.5, -3.25))):
        rx, ry = out[0] / w, out[1] / h
        hid = rng.integers(0, 1 << 32, w * h, dtype=np.uint64).astype(np.uint32)
        pmv = rng.normal(0, 4, (h, w, 2)).astype(F16)
        kw = dict(jit=(0.0, 0.0), pjit=(0.0, 0.0), reset=0, hid_prev=hid, mvd_prev=pmv)
        a = feat_job("inv_lo", w, h, out, np.tile(np.array(v, F32), (h, w, 1)), np.full((h, w), 0.25, F32), **kw)
        b = feat_job("inv_hi", w, h, out, np.tile(np.array((v[0] * rx, v[1] * ry), F32), (out[1], out[0], 1)), np.zeros((h, w), F32), mv_hi=1, **kw)
        nd = {k: same16(a[k], b[k]) for k in ("feat", "mvd_cur", "mve", "mvn", "hidp")}
        report(not any(nd.values()), "feat-hilo", "%dx%d MV %s: mvlo x mvhi, valores diferentes %s (limite 0)" % (w, h, v, nd))


def t_feat_ldr():
    """rrl_feat _ldr on a reset frame: colour features 0-2 = the colour clamped (32752, NaN -> 0), the four history taps
    (3-14) fall back to the colour, motion 15 and hidden 16-19 are 0; every feature dithered with the noise LUT (row
    frame % 8, unmirrored grid coordinate), on the whole (Wn + 2) x (Hn + 2) grid with the mirrored render pixel"""
    for (w, h), fi in (((1280, 720), 3), ((37, 21), 6)):
        S = G.sizes((w, h), (1920, 1080) if w > 100 else (61, 33))
        Wn, Hn = S["net"]
        rng = np.random.default_rng(12)
        col = rng.uniform(0, 1, (h, w, 4)).astype(F16)
        col[0, 0, 0] = np.nan; col[0, 1, 1] = 65504; col[1, 0, 2] = -0.5
        r = feat_job("inv_ldr", w, h, S["outsz"], np.zeros((h, w, 2), F32), np.zeros((h, w), F32), defs=dict(RRL_LDR=1), color=col,
                     frame_index=fi, reset=1)
        Y, X = np.mgrid[0:Hn + 2, 0:Wn + 2]
        ref = lambda i, n: np.maximum(np.minimum(np.minimum(np.abs(i), 2 * n - 2 - np.abs(i)), n - 1), 0)
        c = col[ref(Y, h), ref(X, w), :3].astype(np.float64)
        c = np.where(np.isnan(c), 0.0, np.minimum(c, 32752.0))
        f = np.concatenate([np.tile(c, (1, 1, 5)), np.zeros((Hn + 2, Wn + 2, 5))], -1)
        f = np.where(f > 1024, 1024.0, f)
        xh = f.astype(F16)
        m = xh.view(np.uint16) & 0xFC00
        nz = (r["noise"][(fi & 7) * 256 + (Y & 15) * 16 + (X & 15)] >> 9).astype(np.uint16)[..., None]
        t = (xh.astype(np.float64) + (m | nz).view(F16).astype(np.float64)).astype(F16)
        rr = (t.astype(np.float64) - m.view(F16).astype(np.float64)).astype(F16)
        want = rr.view(np.uint16) & 0xFF80
        got = r["feat"].view(np.uint16).reshape(Hn + 2, Wn + 2, 20)
        nd = int((got != want).sum())
        report(nd == 0, "feat-ldr", "%dx%d quadro %d: %d de %d valores diferentes do modelo (limite 0)" % (w, h, fi, nd, want.size))


W_ODD = np.array([0xBD1CD094, 0x3EBE87A5, 0x3F1EC65F, 0x3DB2C4CB, 0xBD295C21], np.uint32).view(F32).astype(F16)


def filt5(v, parity):
    """v (..., 5) f16 taps -> f16: fma chain from 0 with the mirrored weights, clamped to the taps"""
    acc = np.zeros(v.shape[:-1], F16)
    for k in range(5):
        wk = W_ODD[k if parity == 1 else 4 - k]
        acc = (np.float64(wk) * v[..., k].astype(np.float64) + acc.astype(np.float64)).astype(F16)
    return np.minimum(np.maximum(acc, v.min(-1)), v.max(-1))


def h_rz(x):
    x = np.asarray(x, F32)
    h = x.astype(F16)
    b = (np.abs(h.astype(F32)) > np.abs(x)) & np.isfinite(x)
    return np.where(b, (h.view(np.uint16) - 1).view(F16), h)


def t_down(ldr):
    rng = np.random.default_rng(9 + ldr)
    name = "down-ldr" if ldr else "down-hdr"
    for (w, h), out in (((1280, 720), (1920, 1080)), ((911, 512), (1365, 767)), ((11, 6), (17, 9)), ((1707, 960), (2560, 1440))):
        S = G.sizes((w, h), out)
        Wi, Hi = S["internal"]
        ow, oh = out
        u = rng.integers(0, 1 << 32, Wi * Hi, dtype=np.uint64).astype(np.uint32)
        jit = (float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5)))
        col = rng.uniform(0, 1, (h, w, 4)).astype(F16)
        e = F32(0.731)
        j = J.Job("inv_down")
        j.kernel("down", J.spv(os.path.join(G.SH, "rrl_down.comp"), dict(RRL_LDR=1) if ldr else {}, name="rrl_down_ldr" if ldr else "rrl_down"))
        j.buf("ohr", data=u)
        j.buf("color", data=col)
        j.buf("ec", data=np.array([e], F32))
        j.buf("out", size=ow * oh * 8)
        G.frame_block(j, "fb", "M", (w, h), out, jit, (0.0, 0.0), 0, 0, dict(ohr="ohr", color="color", expo_cur="ec", out_="out"), SCAL)
        j.begin()
        G.frame_dispatch(j, "down", (-(-ow // 16), -(-oh // 16)), "fb")
        j.submit()
        j.dump("out")
        j.run()
        o = j.read("out", F16).reshape(oh, ow, 4)
        # model
        crg = np.uint32(0x3A001002 if ldr else 0x3A9CE069).view(F32)
        cb = np.uint32(0x3A802008 if ldr else 0x3B1CF40A).view(F32)
        uu = u.reshape(Hi, Wi)
        tex = np.stack([((uu & 2047).astype(F32) * crg).astype(F32), (((uu >> 11) & 2047).astype(F32) * crg).astype(F32),
                        ((uu >> 22).astype(F32) * cb).astype(F32)], -1).astype(F16)
        ox, oy = np.arange(ow), np.arange(oh)
        cx = np.floor((ox + 0.5) * 1.5).astype(int)
        cy = np.floor((oy + 0.5) * 1.5).astype(int)
        hz = np.empty((Hi, ow, 3), F16)
        for par in (0, 1):
            sel = ox[(ox & 1) == par]
            taps = np.stack([tex[:, np.clip(cx[sel] + k - 2, 0, Wi - 1)] for k in range(5)], -1)
            hz[:, sel] = filt5(taps, par)
        c = np.empty((oh, ow, 3), F16)
        for par in (0, 1):
            sel = oy[(oy & 1) == par]
            taps = np.stack([hz[np.clip(cy[sel] + k - 2, 0, Hi - 1)] for k in range(5)], -1)
            c[sel] = filt5(taps, par)
        if ldr:
            lin = c.astype(F32)
        else:
            x = np.clip(c.astype(F32), F32(1e-4), F32(3.0))
            y = ((x * F32(2.7777776718139648)).astype(F32) * F32(3.3219280242919922)).astype(F32)
            x2 = np.exp2(y.astype(np.float64)).astype(F32)
            x2 = (x2.view(np.uint32) + 1).view(F32)                               # EX2_POS
            lin = (((x2 - F32(1)).astype(F32) * F32(0.0099999997764825821)).astype(F32) * F32(F32(1) / e)).astype(F32)
        ax = np.floor((np.float64(F32(F32(w) / F32(ow))) * (ox + 0.5) + np.float64(F32(jit[0]))).astype(F32)).astype(int)
        ay = np.floor((np.float64(F32(F32(h) / F32(oh))) * (oy + 0.5) + np.float64(F32(jit[1]))).astype(F32)).astype(int)
        alpha = col[np.clip(ay, 0, h - 1)][:, np.clip(ax, 0, w - 1), 3]
        want = np.concatenate([h_rz(lin), alpha[..., None]], -1)
        d = np.abs(o.view(np.uint16).astype(np.int32) - want.view(np.uint16).astype(np.int32))
        lim = 0 if ldr else 1
        bad = int((d[..., :3] > lim).sum()) + int((d[..., 3] > 0).sum())
        report(bad == 0, name, "%dx%d -> %dx%d: %d valores fora (rgb > %d ulp f16 ou alfa != modelo), iguais %.4f%%" %
               (w, h, ow, oh, bad, lim, 100 * np.mean(d == 0)))


TESTS = [("feat-hilo", t_feat_hilo), ("feat-mvlo", t_feat_mvlo), ("feat-mvhi", t_feat_mvhi), ("feat-drs", t_feat_drs), ("feat-ldr", t_feat_ldr), ("down-ldr", lambda: t_down(True)),
         ("down-hdr", lambda: t_down(False))]
if __name__ == "__main__":
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else set()
    for n, f in TESTS:
        if only and n not in only:
            continue
        try:
            f()
        except Exception as ex:
            report(False, n, "erro: %s" % ex)
    print("%d falha(s)" % len(fails) + ("" if not fails else ": " + " ".join(fails)))
    sys.exit(1 if fails else 0)
