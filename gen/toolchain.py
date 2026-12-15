"""Portable toolchain discovery for kangaroo-sm120 generators.

Overrides (all optional):
  CUBIT_BIN     Path to the `cubit` binary (default: auto-detected from PATH or ../cubit)
  CUBIT_TABLE   Path to sm120.json(.gz) ISA table (default: sibling tables/ of cubit)
  NVDISASM_BIN  Path to nvdisasm for Gate-1 OPEX audit (optional; skipped if not found)
"""
import glob
import json
import os
import re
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


_RD8_CTRL_RE = re.compile(
    r"\[B([0-5-]{6}):R([0-5-]):W([0-5-]):([Y-]):S(\d\d)\]\s+(.*?)\s*;"
)
_RD8_GUARD_RE = re.compile(r"^(@!?U?P\d+)\s+(.*)$")
_RD8_NONUNIFORM_SR_RE = re.compile(
    r"\b(SR_TID(?:\.[XYZ])?|SR_LANEID|SR_VIRTID)\b", re.IGNORECASE
)
_RD8_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_RD8_GPR_RE = re.compile(r"\bR(\d+)\b")


def verify_rd8_scoreboard_and_war(lines, context="schedule"):
    """Fail-closed RD8/RD9 Blackwell scoreboard, DEPBAR.LE, S2UR, LDS_ADDR WAR, and Y:S>=12 verifier.

    Enforces five silicon-certified RD8/RD9 P0 soundness laws on scheduled SASS lines:
      1. Universal `[Wx:Y:S01] -> [Bx]` (and `[Rx:Y:S01] -> [Bx]`) ban (Front U C12 / Front T C8):
         any scoreboard setter with `Y=1` and `S01` (exempting `LDGDEPBAR`) immediately followed
         by an instruction waiting on that same scoreboard silently corrupts 100% (`0%` pass)
         across all variable-latency producers (`S2UR`, `LDCU`, `S2R`, `LDS`, `LDG`).
      2. Unconditional `DEPBAR.LE S >= 4` floor for BOTH `Y=0` and `Y=1` (Front T C8):
         `S01..S03` corrupts 100% at `Y=0` (`W=1`) and `12.5%-55%` at `S03:Y` (`W=32`).
      3. `S2UR` non-uniform SR ban (Front U C12): `S2UR` reading `SR_TID.{X,Y,Z}`, `SR_LANEID`,
         or `SR_VIRTID` silently returns `0` on both SM120 and B300.
      4. Post-FIFO `LDS_ADDR` WAR ban (Front T C7): overwriting an `LDS` address GPR before
         waiting on that `LDS`'s read barrier `Rx` (or write barrier `Wx`) silently corrupts
         `320/320` (`100%`) behind slow MIO ops through `S12` on both SM120 and B300.
      5. Universal Blackwell `[Y=1, S12..S15]` OPEX / silent stall-collapse ban (`RD9_Y1_STALL_GE12`,
         RD9 Front V): any instruction with `yield_flag == True` (`Y`) and `stall >= 12` (`S12..S15`)
         triggers Blackwell OPEX errors / silent stall collapse (`S12/S13 <= 1c`, `S14/S15 < 8c` at
         `W=32`); unconditionally rejected fail-closed even without external `nvdisasm`.

    Raises RuntimeError (fail-closed) on any violation. Returns total SASS instructions audited.
    """
    try:
        from fused_blocks import _parse_rfc_insn
    except ImportError:
        from .fused_blocks import _parse_rfc_insn

    violations = []
    insns_audited = 0
    prev_meta = None  # (idx, mnem, guard, set_bars, y_flag, stall, line_stripped)
    pending_lds = {}  # addr_reg -> list[dict(idx, rbar, wbar, line)]

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith((".entry", ".endentry")):
            prev_meta = None
            pending_lds.clear()
            continue

        m = _RD8_CTRL_RE.search(line)
        if not m:
            continue

        insns_audited += 1
        bmask, rbar_s, wbar_s, y_s, stall_s, body = m.groups()
        waits = {int(c) for c in bmask if c != "-"}
        rbar = int(rbar_s) if rbar_s != "-" else None
        wbar = int(wbar_s) if wbar_s != "-" else None
        y_flag = (y_s == "Y")
        stall = int(stall_s)

        body = body.strip()
        guard = None
        gm = _RD8_GUARD_RE.match(body)
        if gm:
            guard = gm.group(1)
            body_nog = gm.group(2).strip()
        else:
            body_nog = body
        mnem = body_nog.split()[0].upper() if body_nog else ""

        # Rule 5: Universal Blackwell [Y=1, S12..S15] OPEX / silent stall-collapse ban (RD9 Front V)
        if y_flag and stall >= 12:
            violations.append(
                f"RD9_Y1_STALL_GE12 [{context}] insn#{idx}: "
                f"yield flag Y with S{stall:02d} (>= S12) triggers Blackwell OPEX error / "
                f"silent stall collapse (S12/S13 <= 1c, S14/S15 < 8c at W=32; use -:S{stall:02d} "
                f"with Y=0; RD9 Front V): `{stripped}`"
            )

        # Rule 1: Universal [Wx:Y:S01] / [Rx:Y:S01] -> [Bx] ban (exempting LDGDEPBAR)
        if prev_meta is not None:
            p_idx, p_mnem, _p_guard, p_bars, p_y, p_stall, p_line = prev_meta
            if p_y and p_stall == 1 and p_mnem != "LDGDEPBAR":
                hit = p_bars & waits
                if hit:
                    bars_s = ",".join(str(b) for b in sorted(hit))
                    violations.append(
                        f"RD8_WX_Y_S01_TO_BX [{context}] insn#{p_idx}->#{idx} (B{bars_s}): "
                        f"`{p_line}` sets barrier at Y:S01 immediately before waiter `{stripped}` "
                        f"(use S01:- or >= S02:Y; RD8 Front U C12 / Front T C8)"
                    )

        # Rule 2: Unconditional DEPBAR.LE S >= 4 (both Y=0 and Y=1)
        if mnem == "DEPBAR" or mnem.startswith("DEPBAR."):
            if stall < 4:
                violations.append(
                    f"RD8_DEPBAR_LE_STALL_LT4 [{context}] insn#{idx}: "
                    f"{mnem} has {y_s}:S{stall:02d} (< S04); Blackwell DEPBAR.LE unconditionally "
                    f"requires S >= 4 for BOTH Y=0 and Y=1 (RD8 Front T C8): `{stripped}`"
                )

        # Rule 3: S2UR non-uniform special-register ban (SR_TID.*, SR_LANEID, SR_VIRTID)
        if mnem == "S2UR" or mnem.startswith("S2UR."):
            srm = _RD8_NONUNIFORM_SR_RE.search(body_nog)
            if srm:
                violations.append(
                    f"RD8_S2UR_NONUNIFORM_SR [{context}] insn#{idx}: "
                    f"S2UR reads non-uniform SR `{srm.group(1)}` (silently returns 0 on Blackwell; "
                    f"use S2R; RD8 Front U C12): `{stripped}`"
                )

        # Rule 4: Post-FIFO LDS_ADDR WAR check (waits on current insn drain BEFORE its dst write)
        if waits and pending_lds:
            for ar in list(pending_lds.keys()):
                remaining = [
                    e for e in pending_lds[ar]
                    if (e["rbar"] not in waits) and (e["wbar"] not in waits)
                ]
                if remaining:
                    pending_lds[ar] = remaining
                else:
                    del pending_lds[ar]

        parsed_rfc = _parse_rfc_insn(line)
        dsts = parsed_rfc[4] if parsed_rfc is not None else set()
        if dsts and pending_lds:
            for d in sorted(dsts):
                if d in pending_lds:
                    for e in pending_lds[d]:
                        need = "/".join(
                            b for b in (
                                f"R{e['rbar']}" if e["rbar"] is not None else None,
                                f"W{e['wbar']}" if e["wbar"] is not None else None,
                            ) if b is not None
                        ) or "Rx/Wx"
                        violations.append(
                            f"RD8_LDS_ADDR_WAR [{context}] insn#{idx}: overwrites LDS address R{d} "
                            f"before waiting {need} from LDS at #{e['idx']} `{e['line']}` -> "
                            f"`{stripped}` (RD8 Front T C7)"
                        )
                    del pending_lds[d]

        if mnem == "LDS" or mnem.startswith("LDS."):
            bm = _RD8_BRACKET_RE.search(body_nog)
            if bm:
                for reg_s in _RD8_GPR_RE.findall(bm.group(1)):
                    ar = int(reg_s)
                    pending_lds.setdefault(ar, []).append(
                        {"idx": idx, "rbar": rbar, "wbar": wbar, "line": stripped}
                    )

        is_uncond_ctrl = (
            (mnem in ("BRA", "BRA.U", "BRXU.U", "EXIT", "RET") and guard is None)
            or mnem.startswith("BAR")
        )
        if is_uncond_ctrl:
            prev_meta = None
            pending_lds.clear()
        else:
            set_bars = {b for b in (rbar, wbar) if b is not None}
            prev_meta = (idx, mnem, guard, set_bars, y_flag, stall, stripped)

    if violations:
        summary = "\n  ".join(violations[:8])
        raise RuntimeError(
            f"RD8/RD9 Scoreboard/DEPBAR/S2UR/WAR/Y1-S12+ verification FAILED ({len(violations)} finding(s)):\n  {summary}"
        )
    return insns_audited


def assemble_cubin(sass_lines, out_cubin, keep_sass=False):
    """Assemble SASS lines with cubit and audit RD7 #024 RFC + RD8/RD9 scoreboard/WAR/Y1-S12+ + OPEX errors."""
    try:
        from fused_blocks import verify_zero_write_snoop_rfc
    except ImportError:
        from .fused_blocks import verify_zero_write_snoop_rfc
    ctx_name = os.path.basename(out_cubin)
    verify_zero_write_snoop_rfc(sass_lines, context=ctx_name)
    verify_rd8_scoreboard_and_war(sass_lines, context=ctx_name)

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
