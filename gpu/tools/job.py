# SPDX-License-Identifier: GPL-3.0-or-later
"""Job scripts for out/gpu/build/Release/osr_run.exe (gpu/src/main.cpp) and shader builds.

Everything the GPU reads or writes goes through files in out/gpu/tmp (never in git)."""
import hashlib, os, struct, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.path.dirname(HERE)
ROOT = os.path.dirname(GPU)
OUT = os.path.join(ROOT, "out", "gpu")
TMP = os.path.join(OUT, "tmp")
SPV = os.path.join(OUT, "spv")
EXE = os.path.join(OUT, "build", "Release", "osr_run.exe")
GLSLANG = os.path.join(os.environ.get("VULKAN_SDK", r"C:\VulkanSDK\1.4.357.0"), "Bin", "glslangValidator.exe")
INC = os.path.join(GPU, "shaders", "include")


def spv(src, defines=None, name=None):
    """Compile a .comp (path) with -D defines; cached by content + defines."""
    defines = defines or {}
    os.makedirs(SPV, exist_ok=True)
    text = open(src, "rb").read()
    incs = b"".join(open(os.path.join(INC, f), "rb").read() for f in sorted(os.listdir(INC)))
    key = hashlib.sha1(text + incs + repr(sorted(defines.items())).encode()).hexdigest()[:12]
    stem = name or os.path.splitext(os.path.basename(src))[0]
    out = os.path.join(SPV, "%s_%s.spv" % (stem, key))
    if not os.path.exists(out):
        args = [GLSLANG, "-V", "--target-env", "vulkan1.3", "-I" + INC, "-o", out, src]
        args[1:1] = ["-D%s=%s" % (k, v) for k, v in defines.items()]
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("glslang %s %s:\n%s%s" % (src, defines, r.stdout[-4000:], r.stderr[-2000:]))
    return out


class Job:
    def __init__(self, tag="job"):
        os.makedirs(TMP, exist_ok=True)
        self.tag = tag
        self.lines = []
        self.n = 0
        self.dumps = {}

    def _file(self, data, hint):
        self.n += 1
        p = os.path.join(TMP, "%s_%s_%d.bin" % (self.tag, hint, self.n))
        with open(p, "wb") as f:
            f.write(data if isinstance(data, (bytes, bytearray)) else np.ascontiguousarray(data).tobytes())
        return p

    def kernel(self, name, path, subgroup=32):
        self.lines.append("kernel %s %s %d" % (name, path, subgroup))

    def buf(self, name, size=None, data=None):
        if data is not None:
            raw = data if isinstance(data, (bytes, bytearray)) else np.ascontiguousarray(data).tobytes()
            size = max(size or 0, len(raw))
            self.lines.append("buf %s %d %s" % (name, size, self._file(raw, name)))
        else:
            self.lines.append("buf %s %d" % (name, size))

    def load(self, name, data, offset=0):
        self.lines.append("load %s %s %d" % (name, self._file(data, name), offset))

    def patch(self, name, offset, src, add=0):
        self.lines.append("patch %s %d %s %d" % (name, offset, src, add))

    def begin(self):
        self.lines.append("begin")

    def dispatch(self, kernel, grid, *push):
        g = list(grid) + [1] * (3 - len(grid))
        self.lines.append("dispatch %s %d %d %d %s" % (kernel, g[0], g[1], g[2], " ".join(push)))

    def barrier(self):
        self.lines.append("barrier")

    def fill(self, name, v=0):
        self.lines.append("fill %s %d" % (name, v))

    def copy(self, dst, src):
        self.lines.append("copy %s %s" % (dst, src))

    def stamp(self, label):
        self.lines.append("stamp %s" % label)

    def submit(self):
        self.lines.append("submit")

    def dump(self, name, key=None, size=0):
        p = os.path.join(TMP, "%s_out_%s.bin" % (self.tag, key or name))
        self.lines.append("dump %s %s %d" % (name, p, size))
        self.dumps[key or name] = p

    def run(self, verbose=False):
        p = os.path.join(TMP, "%s.job" % self.tag)
        open(p, "w").write("\n".join(self.lines) + "\n")
        r = subprocess.run([EXE, p], capture_output=True, text=True)
        if verbose or r.returncode:
            print(r.stderr)
        if r.returncode:
            raise RuntimeError("osr_run failed")
        stamps = []
        for l in r.stdout.splitlines():
            if l.startswith("stamp "):
                _, lab, ms = l.split()
                stamps.append((lab, float(ms)))
        return stamps

    def read(self, key, dtype, shape=None):
        a = np.fromfile(self.dumps[key], dtype)
        return a.reshape(shape) if shape else a


# resource table (gpu/shaders/include/ptxrt.glsl: struct Res, 32 bytes)
F32, F16 = 0, 1


class ResTable:
    def __init__(self, n=32):
        self.raw = bytearray(32 * n)
        self.addr = {}

    def set(self, h, buf, w, h_, fmt, ch, linear=False, normalized=False):
        struct.pack_into("<Qiiiiii", self.raw, 32 * h, 0, w, h_, fmt, ch, int(linear) | 2 * int(normalized), 0)
        self.addr[h] = buf

    def emit(self, job, name="restab"):
        job.buf(name, data=bytes(self.raw))
        for h, b in self.addr.items():
            job.patch(name, 32 * h, b)
