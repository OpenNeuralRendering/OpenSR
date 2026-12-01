# SPDX-License-Identifier: GPL-3.0-or-later
"""Preset K over a sequence, all on the GPU: hiluma input -> network -> hiluma output, with the temporal state
(chroma/luma ping-pong, hidden) kept on the GPU between frames. Each frame is compared with the NumPy/interpreter
sequence (out/pwin/k_city_<mode>_seq_fN.npy, when present) and with the RTX 50 frames that were kept.
python -I run_seq.py [v1|fast] [mode] [n_frames] [scene] [ptx|hand|cmp]"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hiluma_gpu as hg
from hiluma_gpu import hiluma
from job import Job, OUT
from common import load_inputs, weights, nv_frame, psnr, same_as_nv, OUT as ROUT


def build(impl, mode, n, scene="city", stamps=False, dumps=False, repeat=0, hl="ptx"):
    """hl: hiluma kernels "ptx" (translated, out/gpu/gen), "hand" (gpu/shaders/hl_*.comp) or "cmp" (the PTX path
    drives the state, the hand kernels run beside it into shadow buffers *h that are dumped per frame)."""
    T, _ = weights("K")
    inp0 = load_inputs(scene, mode, 0)
    rw, rh = inp0["render"]
    g = hiluma.geometry(rw, rh, 1920, 1080)
    lut = np.load(os.path.join(ROUT, "pwin", "lut.npy"))
    j = Job("seq_%s_%s" % (impl, mode))
    if hl != "hand":
        hg.kernels(j)
    if hl != "ptx":
        import hl_hand
        hl_hand.kernels(j)
        j.buf("expo3", data=np.array([inp0["exposure"]] * 3 + [1.0, 1.0], np.float32))
        j.buf("mv32", data=np.ascontiguousarray(inp0["mv"], np.float32))
        if hl == "cmp":
            j.buf("x16h", g["nh"] * g["nw"] * 16 * 2)
            for i in (0, 1):
                j.buf("chroma%dh" % i, g["oh16"] * g["ow16"] * 4 * 2)
                j.buf("luma%dh" % i, 4 * g["oh16"] * g["ow16"] * 2)
            j.buf("hiddenh", g["nh"] * g["nw"] * 4 * 2)
            j.buf("outh", g["oh"] * g["ow"] * 4 * 2)
    hg.state_buffers(j, g)
    hg.frame_buffers(j, g, inp0)
    j.buf("x16", g["nh"] * g["nw"] * 16 * 2)
    j.buf("pdl", g["nh"] * g["nw"] * 40 * 2)
    j.buf("lut", data=np.ascontiguousarray(lut, np.float16))
    j.buf("out", g["oh"] * g["ow"] * 4 * 2)
    if impl == "v1":
        import net_v1
        from job import spv
        net = net_v1.NetV1(j, T, g["nw"], g["nh"], x16="x16f", pdl="pdlf")
        j.kernel("ref_cvt", spv(os.path.join(net_v1.SH, "ref_cvt.comp")), 32)
        j.buf("x16f", g["nh"] * g["nw"] * 16 * 4)
        j.buf("pdlf", g["nh"] * g["nw"] * 40 * 4)
    else:
        import net_fast
        net = net_fast.NetFast(j, T, g["nw"], g["nh"], x16="x16", pdl="pdl")
    gin, gout = hg.grids(g)
    def record(f, cur):
        j.stamp("start")
        if hl == "hand":
            j.dispatch("hl_input", gin, "a:h%d_in" % f)
        else:
            j.dispatch("k_input", gin, "a:p%d_pin" % f, "a:rt%d" % f)
            if hl == "cmp":
                j.dispatch("hl_input", gin, "a:h%d_in" % f)
        j.barrier()
        j.stamp("input")
        if impl == "v1":
            nx = g["nh"] * g["nw"] * 16
            j.dispatch("ref_cvt", (-(-nx // 256),), "a:x16", "a:x16f", "i:%d" % nx, "i:0")
            j.barrier()
        net.record(f)
        if impl == "v1":
            npd = g["nh"] * g["nw"] * 40
            j.dispatch("ref_cvt", (-(-npd // 256),), "a:pdlf", "a:pdl", "i:%d" % npd, "i:1")
            j.barrier()
        j.stamp("network")
        if hl == "hand":
            j.dispatch("hl_output", gout, "a:h%d_out" % f)
        else:
            j.dispatch("k_output", gout, "a:p%d_pout" % f, "a:rt%d" % f)
            if hl == "cmp":
                j.dispatch("hl_output", gout, "a:h%d_out" % f)
        j.barrier()
        j.stamp("output")

    for f in range(n):
        inp = load_inputs(scene, mode, f)
        if f:
            j.load("color", np.ascontiguousarray(inp["color"], np.float16))
            j.load("mv", np.ascontiguousarray(inp["mv"], np.float16))
            j.load("depth", np.ascontiguousarray(inp["depth"], np.float32))
            j.load("expo", np.array([inp["exposure"]] * 4, np.float32))
            if hl != "ptx":
                j.load("mv32", np.ascontiguousarray(inp["mv"], np.float32))
                j.load("expo3", np.array([inp["exposure"]] * 3 + [1.0, 1.0], np.float32))
        cur = f & 1
        if hl != "hand":
            hg.params(j, g, inp["jitter"], f == 0, "p%d" % f)
            hg.tables(j, g, cur, "rt%d" % f)
        if hl != "ptx":
            hl_hand.input_params(j, g, inp["jitter"], f == 0, "h%d_in" % f, chroma="chroma%d" % cur,
                                 x16="x16h" if hl == "cmp" else "x16")
            hl_hand.output_params(j, g, inp["jitter"], f == 0, "h%d_out" % f, cur,
                                  out="outh" if hl == "cmp" else "out", sfx="h" if hl == "cmp" else "")
        j.begin()
        record(f, cur)
        j.submit()
        j.dump("out", "out%d" % f)
        if hl == "cmp":
            j.dump("x16", "x16_f%d" % f)
            j.dump("x16h", "x16h_f%d" % f)
            for b, k in (("out", "out"), ("chroma%d" % (1 - cur), "chroma"), ("luma%d" % (1 - cur), "luma"),
                         ("hidden", "hidden")):
                j.dump(b, "%s_f%d" % (k, f))
                j.dump(b.replace("%d" % (1 - cur), "%dh" % (1 - cur)) if k in ("chroma", "luma") else b + "h",
                       "%sh_f%d" % (k, f))
        if dumps:
            for b in ("x16", "pdl", "hidden", "chroma%d" % (1 - cur), "luma%d" % (1 - cur)):
                j.dump(b, "%s_f%d" % (b.rstrip("01"), f))
    if repeat:       # timing: the last frame again `repeat` times in one submit (state keeps evolving; timing only)
        j.begin()
        for r in range(repeat):
            record(n - 1, (n - 1) & 1)
        j.submit()
    return j, g


if __name__ == "__main__":
    impl = sys.argv[1] if len(sys.argv) > 1 else "v1"
    mode = sys.argv[2] if len(sys.argv) > 2 else "quality"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    scene = sys.argv[4] if len(sys.argv) > 4 else "city"
    hl = sys.argv[5] if len(sys.argv) > 5 else "ptx"
    j, g = build(impl, mode, n, scene, hl=hl)
    st = j.run(verbose=True)
    res = []
    for f in range(n):
        out = j.read("out%d" % f, np.float16, (g["oh"], g["ow"], 4))
        np.save(os.path.join(OUT, "k_%s%s_%s_%s_f%d.npy" % (impl, "" if hl == "ptx" else "_" + hl, scene, mode, f)), out)
        msg = "frame %2d:" % f
        rp = os.path.join(ROUT, "pwin", "k_%s_%s_seq_f%d.npy" % (scene, mode, f))
        if os.path.exists(rp):
            ref = np.load(rp)
            msg += " vs numpy %.2f dB;" % psnr(out, ref)
        nv = nv_frame(scene, mode, "K", f)
        if nv is not None:
            p = psnr(out, nv)
            msg += " vs RTX 50 %.2f dB" % p
            if os.path.exists(rp):
                msg += " (numpy %.2f dB)" % psnr(ref, nv)
        if same_as_nv(out, scene, mode, "K", f):
            msg += " bit-exact!"
        print(msg, flush=True)
