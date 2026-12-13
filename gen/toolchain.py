"""Portable toolchain discovery for kangaroo-sm120 generators.

Overrides (all optional):
  CUBIT_BIN     Path to the `cubit` binary (default: auto-detected from PATH or ../cubit)
  CUBIT_TABLE   Path to sm120.json(.gz) ISA table (default: sibling tables/ of cubit)
  NVDISASM_BIN  Path to nvdisasm for Gate-1 OPEX audit (optional; skipped if not found)
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNEL_B_BASE = os.path.join(REPO_ROOT, "sass", "kernelB_base.sass")
DIST_DIR = os.path.join(REPO_ROOT, "dist")


def find_cubit():
    env = os.environ.get("CUBIT_BIN")
    if env and os.path.isfile(env):
        return env
    w = shutil.which("cubit")
    if w:
        return w
    candidates = [
        os.path.join(REPO_ROOT, "cubit", "target", "release", "cubit"),
        os.path.join(os.path.dirname(REPO_ROOT), "cubit", "target", "release", "cubit"),
        os.path.expanduser("~/cubit/target/release/cubit"),
        "/root/workspace/btcpuzzle-cubit/cubit/target/release/cubit",
        "/workspace/cubit/target/release/cubit",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "Could not find `cubit` binary. Build https://github.com/kacper-daftcode/cubit "
        "(`cargo build --release`) and set CUBIT_BIN=/path/to/cubit or add it to PATH."
    )


def find_table(cubit_bin=None):
    env = os.environ.get("CUBIT_TABLE")
    if env and os.path.isfile(env):
        return env
    search_roots = []
    if cubit_bin:
        # e.g. <root>/target/release/cubit -> <root>
        d = os.path.dirname(os.path.abspath(cubit_bin))
        for _ in range(4):
            search_roots.append(d)
            d = os.path.dirname(d)
    search_roots += [
        os.path.join(REPO_ROOT, "cubit"),
        os.path.join(os.path.dirname(REPO_ROOT), "cubit"),
        os.path.expanduser("~/cubit"),
        "/workspace/cubit",
    ]
    for root in search_roots:
        for name in ("sm120.json.gz", "sm120.json"):
            p = os.path.join(root, "tables", name)
            if os.path.isfile(p):
                return p
    raise FileNotFoundError(
        "Could not find SM120 ISA table (`tables/sm120.json.gz`). "
        "Set CUBIT_TABLE=/path/to/cubit/tables/sm120.json.gz."
    )


def find_nvdisasm():
    env = os.environ.get("NVDISASM_BIN")
    if env and os.path.isfile(env):
        return env
    w = shutil.which("nvdisasm")
    if w:
        return w
    candidates = [
        "/usr/local/cuda/bin/nvdisasm",
        "/usr/local/cuda-13.0/bin/nvdisasm",
        "/usr/local/cuda-13/bin/nvdisasm",
        "/workspace/flare-test/src/.venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvdisasm",
    ]
    candidates += sorted(
        glob.glob("/usr/local/lib/python*/dist-packages/triton/backends/nvidia/bin/nvdisasm")
    )
    candidates += sorted(
        glob.glob(os.path.expanduser("~/.local/lib/python*/site-packages/triton/backends/nvidia/bin/nvdisasm"))
    )
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def assemble_cubin(sass_lines, out_cubin, keep_sass=False):
    """Assemble SASS lines with cubit and audit RD7 #024 RFC hazards + OPEX errors."""
    from fused_blocks import verify_zero_write_snoop_rfc
    verify_zero_write_snoop_rfc(sass_lines, context=os.path.basename(out_cubin))

    cubit = find_cubit()
    table = find_table(cubit)
    nvdis = find_nvdisasm()

    out_dir = os.path.dirname(os.path.abspath(out_cubin))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    sass_text = "\n".join(sass_lines) + "\n"
    if keep_sass:
        sass_path = out_cubin.replace(".cubin", ".sass")
        with open(sass_path, "w") as f:
            f.write(sass_text)
        tmp_ctx = None
    else:
        tmp_ctx = tempfile.NamedTemporaryFile(mode="w", suffix=".sass", delete=False)
        tmp_ctx.write(sass_text)
        tmp_ctx.close()
        sass_path = tmp_ctx.name

    verify_json_path = None
    env = os.environ.copy()
    if os.environ.get("CUBIT_STRICT_VERIFY") == "1":
        vj = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)
        vj.close()
        verify_json_path = vj.name
        env["CUBIT_VERIFY_JSON"] = verify_json_path
        env["CUBIT_VERIFY_FLOW"] = "1"

    try:
        r = subprocess.run(
            [cubit, "asm", "--table", table, sass_path, "-o", out_cubin],
            capture_output=True,
            text=True,
            env=env,
        )
        if r.returncode != 0:
            sys.stderr.write(r.stdout + "\n" + r.stderr + "\n")
            raise RuntimeError(f"cubit asm failed (rc={r.returncode}) for {out_cubin}")
        if verify_json_path and os.path.isfile(verify_json_path):
            with open(verify_json_path) as vf:
                for line in vf:
                    rep = json.loads(line)
                    kname = rep.get("kernel", "?")
                    raw = rep.get("flow", {}).get("raw", 0)
                    dep_cell = rep.get("dep", {}).get("below_cell", 0)
                    dep_arm = rep.get("dep", {}).get("barrier_arm", 0)
                    reuse_rw = rep.get("reuse", {}).get("rewritten", 0)
                    if raw or dep_cell or dep_arm or reuse_rw:
                        raise RuntimeError(
                            f"CUBIT_STRICT_VERIFY FAILED for {out_cubin} ({kname}): "
                            f"raw={raw}, dep_cell={dep_cell}, dep_arm={dep_arm}, reuse_rewritten={reuse_rw}"
                        )
    finally:
        if tmp_ctx is not None and os.path.exists(sass_path):
            os.unlink(sass_path)
        if verify_json_path and os.path.exists(verify_json_path):
            os.unlink(verify_json_path)

    opex_cnt = None
    if nvdis:
        nv = subprocess.run([nvdis, out_cubin], capture_output=True, text=True)
        opex = [l for l in nv.stderr.splitlines() if "opex" in l.lower()]
        opex_cnt = len(opex)
        if opex_cnt != 0:
            raise RuntimeError(f"Gate-1 FAILED: {opex_cnt} OPEX errors in {out_cubin}: {opex[:5]}")
    return r.stdout, opex_cnt
