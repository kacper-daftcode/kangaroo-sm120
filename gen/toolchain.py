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
_RD11_DEPBAR_RE = re.compile(r"\bSB([0-5])\s*,\s*(0x[0-9a-fA-F]+|\d+)", re.IGNORECASE)

_RD10_UMEMSETS_CONSUMERS = frozenset({
    "LDS", "LDSM", "STS", "STSM", "UTMASTG", "UBLKCP",
    "UTCHMMA", "UTCQMMA", "UTCOMMA",
})
_RD10_SM120_TRAP715_BASES = frozenset({
    "UTCATOMSWS", "CREDUX", "VIADDMNMX", "FMNMX3", "FFMA2",
})
_RD10_B300_SM120_UFPU_TRAP715_BASES = frozenset({
    "UFADD", "UFMUL", "UFFMA", "UFHADD", "UFHFMA", "UFSEL", "UFSETP",
    "UFMNMX", "UFSET", "UFRND", "UF2I", "UF2IP", "UI2F", "UI2FP",
    "UVIADD", "UVIMNMX", "MOV64IUR",
})
_RD11_B300_MUFU_NON_EX2_OPS = frozenset({
    "COS", "SIN", "LG2", "RCP", "RSQ", "SQRT", "TANH",
})
_RD11_SB_MAX_PENDING = 54


def _split_operands(body_nog):
    """Return list of stripped operand strings following the instruction mnemonic."""
    parts = body_nog.split(None, 1)
    if len(parts) < 2:
        return []
    return [op.strip() for op in parts[1].split(",") if op.strip()]


def _is_urz_token(tok):
    t = tok.strip().upper()
    if t.startswith(("-", "~", "|")):
        t = t.lstrip("-~|").rstrip("|")
    return t == "URZ"


def verify_rd8_scoreboard_and_war(
    lines,
    context="schedule",
    *,
    target_arch="sm_120a",
    allow_cctl_rml2=False,
):
    """Fail-closed RD8/RD9/RD10/RD11/RD12 Blackwell SASS soundness & portability verifier.

    Enforces silicon-certified P0 soundness laws on scheduled SASS lines:
      1. Universal `[Wx:Y:S01] -> [Bx]` (and `[Rx:Y:S01] -> [Bx]`) ban (RD8 Front U C12 / Front T C8).
      2. Unconditional `DEPBAR.LE S >= 4` floor for BOTH `Y=0` and `Y=1` (RD8 Front T C8).
      3. `S2UR` non-uniform SR ban (`SR_TID.{X,Y,Z}`, `SR_LANEID`, `SR_VIRTID`; RD8 Front U C12).
      4. Post-FIFO `LDS_ADDR` WAR ban (RD8 Front T C7).
      5. Universal Blackwell `[Y=1, S12..S15]` OPEX / silent stall-collapse ban (`RD9_Y1_STALL_GE12`).
      6. `CCTL.E.RML2` (`discard.global.L2`) dirty-write silent-obliteration ban (`RD10_CCTL_RML2_DIRTY_DISCARD`;
         100% silent data loss across all dirty modes on SM120 & B300 unless explicitly allowlisted).
      7. `54`-op `SB0..SB5` per-scoreboard pending cap (`RD11_SB_OVERFLOW_54`, razor-sharp `54 -> 55` cliff
         on SM120 & B300; counts both `Rx` and `Wx` setters until cleared by `Bx` / `DEPBAR.LE`).
      8. `UMEMSETS` `URZ`-only fill operand (`RD10_UMEMSETS_NON_URZ`, decode-time Trap `715` even when `UR=0`)
         and mandatory `FENCE.VIEW.ASYNC.S` before SMEM/async consumers (`RD10_UMEMSETS_NO_FENCE_VIEW`).
      9. Architecture Trap `715` guards:
         - SM120 (`sm_120a`): `UFHADD`/`UFHFMA` `.FTZ`/`.FMZ` (`RD10_UFH_FTZ_FMZ_TRAP715`), `UF2FP` non-`URZ`
           unused operand or `.TF32` (`RD10_UF2FP_TRAP715`), `UTCATOMSWS`/`CREDUX`/`VIADDMNMX`/`FMNMX3`/`FFMA2`
           and `MUFU.*.F16x2` (`RD10_SM120_TRAP715`).
         - B300 (`sm_103a`): 17 SM120 consumer UFPU/SIMD opcodes (`RD10_B300_SM120_UFPU_TRAP715`), `UF2FP`
           non-`URZ` unused operand (`RD10_UF2FP_TRAP715`), and 14 non-`EX2` packed `MUFU.{F16x2,BF16x2}`
           (`RD11_B300_MUFU_PACKED_TRAP715`).
     10. B300 portability checks (`target_arch="sm_103a"`):
         - `BAR.SYNC.DEFER_BLOCKING` requires `stall >= 8` (`RD11_B300_BAR_DEFER_STALL_LT8`; even
           `[Y:S01] + MEMBAR.SC.CTA` bypasses `8,101c` on B300!). On SM120 requires `stall >= 6`.
         - `BRA` / `BRA.U` requires `stall >= 4` (`RD11_B300_BRA_STALL_LT4`; `S01..S03` triggers B300
           wrong-path speculative fetch `+3.00c` diagonal `0x40/0x50/0x60` cliff & `+141.3%` `pJ_dyn`!).

    Raises RuntimeError (fail-closed) on any violation. Returns total SASS instructions audited.
    """
    try:
        from fused_blocks import _parse_rfc_insn
    except ImportError:
        from .fused_blocks import _parse_rfc_insn

    arch_norm = str(target_arch).strip().lower()
    is_b300 = arch_norm in ("sm_103a", "sm_103", "sm_100a", "sm_100", "b300")

    violations = []
    insns_audited = 0
    prev_meta = None  # (idx, mnem, guard, set_bars, y_flag, stall, line_stripped)
    pending_lds = {}  # addr_reg -> list[dict(idx, rbar, wbar, line)]
    pending_sb = [0] * 6
    dirty_umemsets_idx = None
    dirty_umemsets_line = None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith((".entry", ".endentry")):
            prev_meta = None
            pending_lds.clear()
            pending_sb = [0] * 6
            dirty_umemsets_idx = None
            dirty_umemsets_line = None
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
        mnem_parts = mnem.split(".") if mnem else []
        base_op = mnem_parts[0] if mnem_parts else ""
        mods = set(mnem_parts[1:])
        operands = _split_operands(body_nog)

        # Rule 5: Universal Blackwell [Y=1, S12..S15] OPEX / silent stall-collapse ban (RD9 Front V)
        if y_flag and stall >= 12:
            violations.append(
                f"RD9_Y1_STALL_GE12 [{context}] insn#{idx}: "
                f"yield flag Y with S{stall:02d} (>= S12) triggers Blackwell OPEX error / "
                f"silent stall collapse (S12/S13 <= 1c, S14/S15 < 8c at W=32; use -:S{stall:02d} "
                f"with Y=0; RD9 Front V): `{stripped}`"
            )

        # Rule 6: RD10 P0 CCTL.E.RML2 (discard.global.L2) dirty-write silent-obliteration ban
        if (not allow_cctl_rml2) and base_op == "CCTL" and "RML2" in mods:
            violations.append(
                f"RD10_CCTL_RML2_DIRTY_DISCARD [{context}] insn#{idx}: "
                f"{mnem} (discard.global.L2) silently obliterates 100% of dirty L2 lines without "
                f"DRAM writeback across st.wt/membar.sys/atomicAdd/prior kernels on SM120 & B300 "
                f"(pass allow_cctl_rml2=True only for verified 128B-aligned dead scratch): `{stripped}`"
            )

        # Rule 7: RD11 P0 54-op SB0..SB5 pending scoreboard cap (waits drain BEFORE current setter)
        for wb in waits:
            pending_sb[wb] = 0
        if base_op == "DEPBAR":
            dm = _RD11_DEPBAR_RE.search(body_nog)
            if dm:
                sb_i = int(dm.group(1))
                lim = int(dm.group(2), 0)
                pending_sb[sb_i] = min(pending_sb[sb_i], lim)
        set_bars_cur = {b for b in (rbar, wbar) if b is not None}
        for sb_i in sorted(set_bars_cur):
            pending_sb[sb_i] += 1
            if pending_sb[sb_i] > _RD11_SB_MAX_PENDING:
                violations.append(
                    f"RD11_SB_OVERFLOW_54 [{context}] insn#{idx} (SB{sb_i}): "
                    f"{pending_sb[sb_i]} unwaited ops on SB{sb_i} (> {_RD11_SB_MAX_PENDING} razor-sharp "
                    f"Blackwell FIFO cliff; stripe across free scoreboards e.g. W4/W5 for 3.68-4.09x "
                    f"issue rescue; RD11 Front AA): `{stripped}`"
                )

        # Rule 8: RD10 P0 UMEMSETS URZ-only & mandatory FENCE.VIEW.ASYNC.S
        if base_op == "FENCE" and {"VIEW", "ASYNC", "S"}.issubset(mods):
            dirty_umemsets_idx = None
            dirty_umemsets_line = None
        if base_op == "UMEMSETS":
            # Operands: [addr], fill_ur, size_ur  (operand 1 must be URZ)
            if len(operands) >= 2 and not _is_urz_token(operands[1]):
                violations.append(
                    f"RD10_UMEMSETS_NON_URZ [{context}] insn#{idx}: "
                    f"{mnem} fill operand `{operands[1]}` != URZ triggers unconditional decode-time "
                    f"CUDA_ERROR_ILLEGAL_INSTRUCTION (Trap 715) even when UR=0 on SM120 & B300 "
                    f"(RD10 Front X): `{stripped}`"
                )
            dirty_umemsets_idx = idx
            dirty_umemsets_line = stripped
        elif dirty_umemsets_idx is not None and base_op in _RD10_UMEMSETS_CONSUMERS:
            violations.append(
                f"RD10_UMEMSETS_NO_FENCE_VIEW [{context}] insn#{idx}: "
                f"{mnem} consumes SMEM after UMEMSETS at #{dirty_umemsets_idx} `{dirty_umemsets_line}` "
                f"without intervening FENCE.VIEW.ASYNC.S (99/100 SM120 & 100/100 B300 torn reads; "
                f"RD10 Front X): `{stripped}`"
            )
            dirty_umemsets_idx = None
            dirty_umemsets_line = None

        # Rule 9: RD10/RD11 P0 Architecture Trap 715 guards
        if base_op in ("UFHADD", "UFHFMA") and (not is_b300):
            if "FTZ" in mods or "FMZ" in mods:
                violations.append(
                    f"RD10_UFH_FTZ_FMZ_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} sets .FTZ/.FMZ (bit 80/76) which throws CUDA_ERROR_ILLEGAL_INSTRUCTION "
                    f"(Trap 715) on live SM120 even though nvdisasm accepts it (RD10 Front Y): `{stripped}`"
                )
        if base_op == "UF2FP":
            if (not is_b300) and "TF32" in mods:
                violations.append(
                    f"RD10_UF2FP_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} (.TF32) throws Trap 715 on SM120 (RD10 Front Y): `{stripped}`"
                )
            if "PACK_AB" in mods and len(operands) >= 4 and not _is_urz_token(operands[3]):
                violations.append(
                    f"RD10_UF2FP_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} requires unused URc == URZ (got `{operands[3]}`; Trap 715 on SM120 & B300; "
                    f"RD10 Front Y): `{stripped}`"
                )
            if "MERGE_C" in mods and len(operands) >= 2 and not _is_urz_token(operands[1]):
                violations.append(
                    f"RD10_UF2FP_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} requires unused URa == URZ (got `{operands[1]}`; Trap 715 on SM120 & B300; "
                    f"RD10 Front Y): `{stripped}`"
                )
        if not is_b300:
            if base_op in _RD10_SM120_TRAP715_BASES:
                violations.append(
                    f"RD10_SM120_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} throws CUDA_ERROR_ILLEGAL_INSTRUCTION (Trap 715) on SM120 "
                    f"(RD10/RD11): `{stripped}`"
                )
            elif base_op == "MUFU" and "F16X2" in mods:
                violations.append(
                    f"RD10_SM120_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} (packed MUFU.*.F16x2) throws Trap 715 on SM120 (RD11 Front CC): `{stripped}`"
                )
        else:
            if base_op in _RD10_B300_SM120_UFPU_TRAP715_BASES:
                violations.append(
                    f"RD10_B300_SM120_UFPU_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} is an SM120-only consumer UFPU/SIMD opcode that throws Trap 715 on B300 "
                    f"(RD10 Front Y): `{stripped}`"
                )
            elif base_op == "MUFU" and ({"F16X2", "BF16X2"} & mods) and (_RD11_B300_MUFU_NON_EX2_OPS & mods):
                violations.append(
                    f"RD11_B300_MUFU_PACKED_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} throws Trap 715 on B300 (only packed MUFU.EX2.{{F16x2,BF16x2}} are live; "
                    f"RD11 Front CC): `{stripped}`"
                )

        # Rule 10: RD11 B300 portability checks (BAR.SYNC.DEFER_BLOCKING >= S08 & BRA >= S04)
        if mnem.startswith("BAR.SYNC.DEFER_BLOCKING"):
            min_bar_stall = 8 if is_b300 else 6
            if stall < min_bar_stall:
                code = "RD11_B300_BAR_DEFER_STALL_LT8" if is_b300 else "RD11_SM120_BAR_DEFER_STALL_LT6"
                violations.append(
                    f"{code} [{context}] insn#{idx}: "
                    f"{mnem} carries S{stall:02d} (< S{min_bar_stall:02d}); on B300 even "
                    f"BAR.SYNC.DEFER_BLOCKING [Y:S01] + MEMBAR.SC.CTA bypasses by 8,101c "
                    f"(require >= S{min_bar_stall:02d} before MEMBAR.SC.CTA; RD11 Front BB): `{stripped}`"
                )
        if is_b300 and base_op == "BRA" and stall < 4:
            violations.append(
                f"RD11_B300_BRA_STALL_LT4 [{context}] insn#{idx}: "
                f"{mnem} carries S{stall:02d} (< S04) on {target_arch}; B300 wrong-path speculative "
                f"fetch triggers a +3.00c diagonal 0x40/0x50/0x60 cliff and +141.3% branch pJ_dyn "
                f"(use >= S04 / S05; RD11 Front BB): `{stripped}`"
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
            prev_meta = (idx, mnem, guard, set_bars_cur, y_flag, stall, stripped)

    if violations:
        summary = "\n  ".join(violations[:8])
        raise RuntimeError(
            f"RD8-RD12 Blackwell SASS verification FAILED ({len(violations)} finding(s)):\n  {summary}"
        )
    return insns_audited


def verify_b300_portability(lines, context="schedule", *, allow_cctl_rml2=False):
    """Fail-closed B300 (`sm_103a`) portability audit (adds BAR.SYNC.DEFER_BLOCKING >= S08, BRA >= S04,
    17 SM120 UFPU Trap 715, and 14 packed MUFU Trap 715 checks on top of RD8-RD12 universal guards)."""
    return verify_rd8_scoreboard_and_war(
        lines,
        context=context,
        target_arch="sm_103a",
        allow_cctl_rml2=allow_cctl_rml2,
    )


def check_rd12_b300_smem_portability_warnings(lines, context="schedule"):
    """Advisory RD12 SMEM portability check when porting SM120 schedules to B300 (`sm_103a`).

    Flags:
      - Back-to-back `STS.128` / `STSM.*.4` (B300 hardwired 7/8 `112 B/cy` throttle, `Q_hw=14`;
        split to `2x STS.64` / `STSM.x2` for `+14.28%` BW & `-4.68%..-5.63% pJ_tot/B`; SM120 has 0 throttle).
      - `ATOMS.CAST.SPIN` / `ATOMS.CAST.SPIN.64` software CAS spin-loops (F32/U64 SMEM atomics).
    """
    warnings = []
    prev_sts128 = None
    for idx, line in enumerate(lines):
        m = _RD8_CTRL_RE.search(line)
        if not m:
            continue
        body = m.group(6).strip()
        gm = _RD8_GUARD_RE.match(body)
        body_nog = gm.group(2).strip() if gm else body
        mnem = body_nog.split()[0].upper() if body_nog else ""
        parts = mnem.split(".")
        base = parts[0] if parts else ""
        mods = set(parts[1:])

        is_sts128 = (base == "STS" and "128" in mods) or (base == "STSM" and "4" in mods)
        if is_sts128:
            if prev_sts128 is not None and (idx - prev_sts128) <= 2:
                warnings.append(
                    f"RD12_B300_STSM4_THROTTLE [{context}] insn#{prev_sts128}->#{idx}: "
                    f"back-to-back {mnem} hits B300's 7/8 (112 B/cy, Q_hw=14) store throttle "
                    f"(use 2x STS.64 / STSM.x2 on B300 for +14.28% BW & -4.7..-5.6% pJ_tot/B)"
                )
            prev_sts128 = idx
        elif base in ("LDS", "LDSM"):
            # 1:1 LDS+STS interleave hides B300's 7/8 throttle completely (127.99 B/cy, RD12 Front EE)
            prev_sts128 = None

        if base == "ATOMS" and {"CAST", "SPIN"}.issubset(mods):
            warnings.append(
                f"RD12_ATOMS_CAST_SPIN [{context}] insn#{idx}: "
                f"{mnem} lowers to 5-insn software CAS spin-loop (96c SBDA / 3,145-3,433c SA); "
                f"use SHFL+ELECT (F32) or uint32_t counters (U64 -> ATOMS.POPC.INC.32)"
            )
    return warnings


def assemble_cubin(sass_lines, out_cubin, keep_sass=False, target_arch="sm_120a"):
    """Assemble SASS lines with cubit and audit RD7 #024 RFC + RD8-RD12 scoreboard/WAR/Trap715 + OPEX errors."""
    try:
        from fused_blocks import verify_zero_write_snoop_rfc
    except ImportError:
        from .fused_blocks import verify_zero_write_snoop_rfc
    ctx_name = os.path.basename(out_cubin)
    verify_zero_write_snoop_rfc(sass_lines, context=ctx_name)
    verify_rd8_scoreboard_and_war(sass_lines, context=ctx_name, target_arch=target_arch)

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
