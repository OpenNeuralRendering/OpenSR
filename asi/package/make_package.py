# SPDX-License-Identifier: GPL-3.0-or-later
"""The plugin package (OpenSR-asi-<version>.zip) from the CMake builds: opensr-amd.asi with its opensr-amd folder, and
plugins/OpenSR.asi.
Usage: make_package.py <stage> <opensr-gfx11 folder> <opensr-gfx103 folder> <out.zip>
stage: the stage folder of the RX 9000 build (-DOSR_ASI=ON -DOSR_ASI_LEGACY=ON); the other two come from the
-DOSR_GFX11=ON and -DOSR_RDNA2=ON builds, one kernel set each. A set that is missing or in another's place stops it."""
import pathlib
import re
import sys
import zipfile

repo = pathlib.Path(__file__).resolve().parents[2]
stage, gfx11, gfx103, out = map(pathlib.Path, sys.argv[1:5])
files = {}


def tree(src, dst, skip=()):
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if p.is_file() and rel.parts[0] not in skip:
            files[f"{dst}/{rel.as_posix()}"] = p


files["OptiScaler/plugins/opensr-amd.asi"] = stage / "OptiScaler/plugins/opensr-amd.asi"
files["plugins/OpenSR.asi"] = stage / "plugins/OpenSR.asi"
for name in ("LICENSE", "MIT-PERMISSION.md", "THEAUTOMATIC-PERMISSION.md", "THIRD_PARTY.md"):
    files[f"opensr-amd/{name}"] = repo / name
tree(stage / "opensr-amd/lang", "opensr-amd/lang")
tree(stage / "opensr", "opensr-amd/shaders", ("lang", "radv"))   # radv: Mesa's, only in the Linux packages
tree(gfx11, "opensr-amd/shaders-gfx11", ("radv",))
tree(gfx103, "opensr-amd/shaders-gfx103", ("radv",))

need = ["opensr-amd/lang/English.txt", "opensr-amd/shaders/aco/aco.txt", "opensr-amd/shaders-gfx11/rdna3.txt",
        "opensr-amd/shaders-gfx103/rdna2.txt"]
need += [f"opensr-amd/{d}/{k}.spv" for d in ("shaders", "shaders-gfx11", "shaders-gfx103") for k in ("osr_ingest", "osr_fmtx", "blk_enc0", "hl_output")]
need += [f"opensr-amd/shaders/aco/{k}.osra" for k in (stage / "opensr/aco/aco.txt").read_text().splitlines() if k and k[0] != "#"]
missing = [n for n in need if n not in files] + [n for n, p in files.items() if not p.is_file()]
bad = [n for n in files if re.search(r"nvngx|\.(dll|exe|pdb|log|onnx)$", n, re.I)]
if missing or bad:
    sys.exit(f"missing: {missing}, not for the package: {bad}")

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for name in sorted(files):
        info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, files[name].read_bytes(), compresslevel=9)
print(f"{out}: {len(files)} files, {out.stat().st_size} bytes")
