"""Per-kernel register / spill / local-memory usage of a DPC++ CUDA module.

DPC++ embeds the device code of libggml-cuda.so as CUDA ELF images (cubins,
e_machine 190) and/or PTX text.  This script carves every embedded cubin out
of the shared object and runs `cuobjdump -res-usage` on it; for PTX images it
reports .local frame sizes.  Usage (on a machine with the CUDA toolkit):

    python3 cubin_usage.py libggml-cuda.so [kernel-name-regex]
"""
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def cubins(data: bytes):
    i = 0
    while True:
        i = data.find(b"\x7fELF\x02\x01", i)
        if i < 0:
            return
        e_machine = struct.unpack_from("<H", data, i + 18)[0]
        if e_machine == 190:
            shoff = struct.unpack_from("<Q", data, i + 40)[0]
            shentsize, shnum = struct.unpack_from("<HH", data, i + 58)
            size = shoff + shentsize * shnum
            # sections may follow the header table in some images: take the max extent
            for k in range(shnum):
                off, sz = struct.unpack_from("<QQ", data, i + shoff + k * shentsize + 24)
                typ = struct.unpack_from("<I", data, i + shoff + k * shentsize + 4)[0]
                if typ != 8:  # SHT_NOBITS
                    size = max(size, off + sz)
            yield data[i:i + size]
            i += size
        else:
            i += 4


def main() -> None:
    so = Path(sys.argv[1])
    pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
    data = so.read_bytes()
    tmp = Path(tempfile.mkdtemp())
    n = 0
    for n, img in enumerate(cubins(data), 1):
        p = tmp / f"img{n}.cubin"
        p.write_bytes(img)
        out = subprocess.run(["cuobjdump", "-res-usage", str(p)], capture_output=True, text=True).stdout
        fn = None
        for ln in out.splitlines():
            m = re.search(r"Function (\S+):", ln)
            if m:
                fn = m.group(1)
                continue
            if fn and "REG:" in ln:
                dem = subprocess.run(["c++filt"], input=fn, capture_output=True, text=True).stdout.strip()
                if pat is None or pat.search(dem):
                    print(f"{ln.strip()}  ::  {dem[:220]}")
                fn = None
    print(f"# {n} cubin images")
    ptx = [m.start() for m in re.finditer(rb"\.version \d+\.\d+", data)]
    print(f"# {len(ptx)} PTX images")
    for k, a in enumerate(ptx):
        b = data.find(bytes(1), a)
        text = data[a:b].decode("latin-1")
        names = re.findall(r"\.entry\s+(\w+)", text)
        dems = [subprocess.run(["c++filt"], input=nm, capture_output=True, text=True).stdout.strip() for nm in names]
        if pat is not None and not any(pat.search(d) for d in dems + names):
            continue
        p = tmp / f"k{k}.ptx"
        p.write_text(text)
        r = subprocess.run(["ptxas", "-arch=sm_89", "-v", str(p), "-o", str(tmp / "o.cubin")],
                           capture_output=True, text=True)
        for ln in (r.stderr + r.stdout).splitlines():
            if "Used" in ln or "spill" in ln and ("bytes spill" in ln and not " 0 bytes spill stores, 0 bytes spill loads" in ln):
                print(f"  {ln.strip()}")
        for d in dems:
            print(f"    :: {d[:200]}")


if __name__ == "__main__":
    main()
