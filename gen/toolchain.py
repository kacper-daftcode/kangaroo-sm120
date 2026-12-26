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
import warnings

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
    r"\[B([0-5-]{6}):R([0-5-]):W([0-5-]):([Y-]):S(\d\d)(?::[A-Za-z0-9_=]+)?\]\s+(.*?)\s*;"
)
_RD8_GUARD_RE = re.compile(r"^(@!?U?P\d+)\s+(.*)$")
_RD8_NONUNIFORM_SR_RE = re.compile(
    r"\b(SR_TID(?:\.[XYZ])?|SR_LANEID|SR_VIRTID)\b", re.IGNORECASE
)
_RD8_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_RD8_GPR_RE = re.compile(r"\bR(\d+)\b")
_RD11_DEPBAR_RE = re.compile(r"\bSB([0-5])\s*,\s*(0x[0-9a-fA-F]+|\d+)", re.IGNORECASE)

_RD14_CTRL_MARK_TAG_RE = re.compile(
    r"\[B[0-5-]{6}:R[0-5-]:W[0-5-]:[Y-]:S\d\d:([A-Za-z0-9_=]+)\]"
)
_RD14_INLINE_MARK_RE = re.compile(
    r"\[\s*(EXEMPT|EX|START|TILE|END)\s*\]", re.IGNORECASE
)
_RD14_BITS_124_122_RE = re.compile(
    r"(?:bits)?\[124:122\]\s*=\s*(?:0b)?([01]{3}|[0-7])\b", re.IGNORECASE
)
_RD14_HI_WORD_RE = re.compile(
    r"\b(?:hi|hi_word|ctrl_hi)\s*=\s*0x([0-9a-fA-F]{1,16})\b", re.IGNORECASE
)

_RD14_SCHED_MARK_NAMES = {
    0: "NONE",
    1: "START",
    2: "TILE",
    3: "NOOP_011",
    4: "END",
    5: "EXEMPT",
    6: "NOOP_110",
    7: "NOOP_111",
}
_RD14_SCHED_MARK_ALIASES = {
    "NONE": 0, "0": 0, "000": 0, "0B000": 0, "M0": 0, "M000": 0,
    "START": 1, "1": 1, "001": 1, "0B001": 1, "M1": 1, "M001": 1,
    "TILE": 2, "2": 2, "010": 2, "0B010": 2, "M2": 2, "M010": 2,
    "NOOP_011": 3, "3": 3, "011": 3, "0B011": 3, "M3": 3, "M011": 3,
    "END": 4, "4": 4, "100": 4, "0B100": 4, "M4": 4, "M100": 4,
    "EXEMPT": 5, "EX": 5, "5": 5, "101": 5, "0B101": 5, "M5": 5, "M101": 5,
    "NOOP_110": 6, "6": 6, "110": 6, "0B110": 6, "M6": 6, "M110": 6,
    "NOOP_111": 7, "7": 7, "111": 7, "0B111": 7, "M7": 7, "M111": 7,
}

# RD14 KK-2 / KK-S2 4-class deferred-barrier opcode classification:
# Class 0 (PPPP): never blocked by BAR.SYNC.DEFER_BLOCKING (act as ALU spacers advancing `d`).
# Note: UMOV is strictly EXCLUDED (Class 2 BBBP on BOTH B300 & SM120!).
_RD14_BAR_CLASS0_COMMON = frozenset({
    # Vector INT/FP ALU
    "IADD", "IADD3", "IMAD", "MOV", "LEA", "PRMT", "SEL", "BMSK", "SGXT",
    "SHF", "IABS", "VIADD", "VIADDMNMX", "VIMNMX", "VABSDIFF", "IDP", "ISETP",
    "P2R", "R2P", "PLOP3", "PSETP", "LOP3", "FFMA", "FFMA2", "FMUL", "FMUL2",
    "FADD", "FADD2", "FSETP", "FMNMX", "FMNMX3", "HFMA2", "HADD2", "HMUL2",
    "HSETP2", "HMNX2", "F2FP", "I2FP", "IMNMX", "MOVM", "HMMA",
    # Uniform ALU (strictly excluding UMOV = Class 2 BBBP!)
    "UIADD3", "ULEA", "UIMAD", "ULOP3", "UPLOP3", "USEL", "USHF", "UFLO",
    "UPOPC", "UBMSK", "USGXT", "UBREV", "UP2UR", "UR2UP", "UISETP", "UF2FP",
    "UIMNMX", "UPRMT", "UVIADD", "UVIMNMX",
    # Special Class 0 (KK-2)
    "CS2R", "VOTE", "VOTEU", "R2UR", "ELECT", "ERRBAR", "CREDUX",
})
# SM120 Explorer-measured Class 0 (KK-S2): warp-MMA + SM120 UFPU + CS2UR
_RD14_BAR_CLASS0_SM120 = frozenset({
    "OMMA", "QMMA", "IMMA", "CS2UR",
    "UFADD", "UFMUL", "UFFMA", "UFHADD", "UFHFMA", "UFSEL", "UFSETP",
    "UFMNMX", "UFSET", "UFRND", "UF2I", "UF2IP", "UI2F", "UI2FP",
})
# Class 2 (BBBP): blocked, released by EXEMPT ONLY when bit 109 = 0 (Y=0)
_RD14_BAR_CLASS2_OPS = frozenset({
    "UMOV", "DADD", "DFMA", "DMUL", "DSETP", "DMNMX", "NOP", "DEPBAR",
})
# Port B 0.5/cy (2-cycle structural issue spacing) ops (RD14 LL-12 / LL-S8; excludes SM120 1.0/cy IADD!)
_RD14_PORT_B_HALF_RATE_OPS = frozenset({
    "IADD3", "LEA", "PRMT", "SHF", "BMSK", "SGXT", "LOP3", "SEL", "IABS",
})
# Unified variable-latency load ops sharing per-SBx counter (RD14 LL-4 FIRST_N 53->54 freeze)
_RD14_UNIFIED_LOAD_SB_OPS = frozenset({
    "LDG", "TLD", "TLD4", "TEX", "SULD",
})
# Consumers whose Ra/Rb slots suffer RD14 LL-11 / LL-S7 IMAD.WIDE Rd_hi S01..S03 silent corruption
_RD14_WIDE_RDHI_RAB_OPS = frozenset({
    "IMAD", "IADD3", "IADD", "LEA", "LOP3", "SHF", "SEL", "PRMT", "BMSK",
    "SGXT", "IABS", "IDP", "VIMNMX", "IMNMX", "MOV", "ISETP",
})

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
_RD13_3WG_CTAPOOL_MAX_REGS = 504
_RD13_UDP_ALU_CONSUMERS = frozenset({
    "UIADD3", "ULOP3", "ULEA", "UIMAD", "USHF", "USEL", "UPRMT", "UISETP", "UFLO",
})
_RD13_NO_GPR_DST_OPS = frozenset({
    "STS", "STG", "STL", "ST", "STSM", "STTM", "UTMASTG", "UTMAREDG", "UTMALDG",
    "UBLKCP", "UBLKRED", "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCBAR",
    "UTCCOMMIT", "UTCCP", "BRA", "BRX", "BRXU", "CALL", "RET", "EXIT", "BAR",
    "SYNCS", "MEMBAR", "FENCE", "CCTL", "NOP", "ERRBAR", "CGAERRBAR", "DEPBAR",
    "ACQBULK", "PREEXIT", "BSYNC", "BSSY", "WARPSYNC", "NANOSLEEP", "YIELD",
    "RED", "REDG", "USETMAXREG", "SETMAXNREG", "PLOP3", "HSETP2", "UTMAPF",
})
_RD13_PRED_TOK_RE = re.compile(r"^!?U?(?:P\d+|PT)$", re.IGNORECASE)
_RD13_GPR_TOK_RE = re.compile(r"^[~|-]*(R\d+)(?:\.[A-Za-z0-9_]+)*\|?$")
_RD13_UR_TOK_RE = re.compile(r"^[~|-]*(UR\d+)(?:\.[A-Za-z0-9_]+)*\|?$", re.IGNORECASE)
_RD13_INT_IMM_RE = re.compile(r"^(-?0x[0-9a-fA-F]+|-?\d+)$")


def _parse_int_imm(tok):
    t = tok.strip()
    if _RD13_INT_IMM_RE.fullmatch(t):
        return int(t, 0)
    return None


def _parse_gpr_srcs_and_dsts_rd13(base_op, mods, operands):
    """Extract `(dst_gprs, src_gprs)` as integer register numbers for RD13 CS2R.64 RAW tracking."""
    if not operands:
        return set(), set()
    has_gpr_dst = not (
        base_op in _RD13_NO_GPR_DST_OPS
        or base_op.endswith("SETP")
        or (base_op.startswith("U") and base_op != "UR2R")
    )
    i = 0
    while i < len(operands) and _RD13_PRED_TOK_RE.match(operands[i]):
        i += 1
    dsts = set()
    src_start = i
    if has_gpr_dst and i < len(operands):
        dm = _RD13_GPR_TOK_RE.match(operands[i])
        if dm and dm.group(1) != "RZ":
            rn = int(dm.group(1)[1:])
            if bool(mods & {"128", "U128", "B128"}):
                w = 4
            elif (
                base_op in ("FFMA2", "FMUL2", "FADD2")
                or "WIDE" in mods
                or bool(mods & {"64", "U64", "B64"})
                or (base_op == "CS2R" and "32" not in mods)
            ):
                w = 2
            else:
                w = 1
            for off in range(w):
                dsts.add(rn + off)
            src_start = i + 1
    srcs = set()
    for tok in operands[src_start:]:
        for rm in re.finditer(r"(?<![A-Za-z0-9_])R(\d+)(?:\.(64))?\b", tok):
            rn = int(rm.group(1))
            srcs.add(rn)
            if rm.group(2) == "64":
                srcs.add(rn + 1)
        if base_op in ("STS", "STG", "STL", "ST") and "[" not in tok:
            sm = _RD13_GPR_TOK_RE.match(tok)
            if sm and sm.group(1) != "RZ":
                rn = int(sm.group(1)[1:])
                w = 4 if bool(mods & {"128", "U128", "B128", "256"}) else (2 if bool(mods & {"64", "U64", "B64"}) else 1)
                for off in range(w):
                    srcs.add(rn + off)
    return dsts, srcs


def _parse_ur_srcs_and_dsts_rd13(base_op, mods, operands):
    """Extract `(dst_urs, src_urs)` as integer uniform register numbers for RD13 CS2UR RAW tracking."""
    if not operands:
        return set(), set()
    has_ur_dst = (
        base_op in ("UMOV", "R2UR", "S2UR", "CS2UR", "LDCU", "ULDC", "CREDUX")
        or (base_op in _RD13_UDP_ALU_CONSUMERS and not base_op.endswith("SETP"))
    )
    i = 0
    while i < len(operands) and _RD13_PRED_TOK_RE.match(operands[i]):
        i += 1
    dsts = set()
    src_start = i
    if has_ur_dst and i < len(operands):
        dm = _RD13_UR_TOK_RE.match(operands[i])
        if dm and dm.group(1).upper() != "URZ":
            un = int(dm.group(1)[2:])
            if bool(mods & {"128", "U128", "B128"}):
                w = 4
            elif bool(mods & {"64", "U64", "B64"}) or (base_op == "CS2UR" and "32" not in mods):
                w = 2
            else:
                w = 1
            for off in range(w):
                dsts.add(un + off)
            src_start = i + 1
    srcs = set()
    for tok in operands[src_start:]:
        for um in re.finditer(r"(?<![A-Za-z0-9_])UR(\d+)(?:\.(64))?\b", tok, re.IGNORECASE):
            un = int(um.group(1))
            srcs.add(un)
            if um.group(2) == "64":
                srcs.add(un + 1)
    return dsts, srcs


def _parse_bar_id_and_count_rd13(mnem, operands):
    """Return `(bar_id, has_explicit_count)` for `BAR.SYNC*` / `BAR.RED*` instructions."""
    parts = mnem.split(".")
    if not parts or parts[0] != "BAR" or len(parts) < 2:
        return None, False
    sub = parts[1]
    if sub == "SYNC":
        if not operands:
            return None, False
        return _parse_int_imm(operands[0]), (len(operands) >= 2)
    if sub == "RED":
        idx = 0
        while idx < len(operands) and (
            _RD13_GPR_TOK_RE.match(operands[idx])
            or operands[idx].upper() == "RZ"
            or _RD13_PRED_TOK_RE.match(operands[idx])
        ):
            idx += 1
        bar_id = _parse_int_imm(operands[idx]) if idx < len(operands) else None
        rem = operands[idx + 1 :]
        count_toks = [t for t in rem if not _RD13_PRED_TOK_RE.match(t)]
        return bar_id, (len(count_toks) >= 1)
    return None, False


def _split_operands(body_nog):
    """Return list of stripped operand strings following the instruction mnemonic."""
    parts = body_nog.split(None, 1)
    if len(parts) < 2:
        return []
    return [op.strip() for op in parts[1].split(",") if op.strip()]


def decode_rd14_sched_mark(hi_word):
    """Decode Blackwell RD14 `bits[124:122]` (`(hi_word >> 58) & 0x7`) scheduler mark.

    Returns `(code: int, name: str)` where:
      0b000 (0) = NONE, 0b001 (1) = START, 0b010 (2) = TILE, 0b100 (4) = END,
      0b101 (5) = EXEMPT, and 0b011/0b110/0b111 (3/6/7) = hardware no-ops.
    """
    code = (int(hi_word) >> 58) & 0x7
    return code, _RD14_SCHED_MARK_NAMES[code]


def _parse_rd14_sched_mark(line):
    """Extract RD14 `(code, name)` from control-bracket tag, inline `[EXEMPT]`/`[EX]`,
    `bits[124:122]=101`, or raw 64-bit `hi=0x...` / `hi_word=0x...` annotations."""
    cm = _RD14_CTRL_MARK_TAG_RE.search(line)
    if cm:
        tag = cm.group(1).strip().upper()
        if "=" in tag:
            tag = tag.split("=", 1)[1].strip()
        if tag in _RD14_SCHED_MARK_ALIASES:
            c = _RD14_SCHED_MARK_ALIASES[tag]
            return c, _RD14_SCHED_MARK_NAMES[c]
    im = _RD14_INLINE_MARK_RE.search(line)
    if im:
        c = _RD14_SCHED_MARK_ALIASES[im.group(1).upper()]
        return c, _RD14_SCHED_MARK_NAMES[c]
    bm = _RD14_BITS_124_122_RE.search(line)
    if bm:
        raw = bm.group(1)
        c = int(raw, 2) if len(raw) == 3 else int(raw, 10)
        return c & 0x7, _RD14_SCHED_MARK_NAMES[c & 0x7]
    hm = _RD14_HI_WORD_RE.search(line)
    if hm:
        return decode_rd14_sched_mark(int(hm.group(1), 16))
    return 0, "NONE"


def _parse_carry_preds_rd14(base_op, mods, operands):
    """Extract `(carry_out_preds, carry_in_preds)` as uppercase `'P0'..'P6'` strings for RD14 LL-9."""
    if base_op not in ("IADD3", "IADD", "IMAD") or not operands:
        return set(), set()
    i = 1
    out_preds = set()
    max_pd = 2 if base_op in ("IADD3", "IADD") else 1
    pd_scanned = 0
    while i < len(operands) and pd_scanned < max_pd and _RD13_PRED_TOK_RE.match(operands[i]):
        t = operands[i].strip().lstrip("!").upper()
        if re.fullmatch(r"P\d+", t):
            out_preds.add(t)
        i += 1
        pd_scanned += 1
    in_preds = set()
    if "X" in mods:
        j = len(operands) - 1
        while j >= i and _RD13_PRED_TOK_RE.match(operands[j]):
            t = operands[j].strip().lstrip("!").upper()
            if re.fullmatch(r"P\d+", t):
                in_preds.add(t)
            j -= 1
    return out_preds, in_preds


def _parse_written_preds_rd14(base_op, mods, operands):
    """Extract any predicate registers `'P0'..'P6'` written by an instruction (for carry kill)."""
    if not operands:
        return set()
    if base_op in ("IADD3", "IADD", "IMAD"):
        out_p, _ = _parse_carry_preds_rd14(base_op, mods, operands)
        return out_p
    written = set()
    if base_op in ("ISETP", "FSETP", "DSETP", "HSETP2", "PLOP3", "PSETP", "VOTE", "MATCH"):
        for tok in operands[:2]:
            t = tok.strip().lstrip("!").upper()
            if re.fullmatch(r"P\d+", t):
                written.add(t)
    elif base_op in ("LOP3", "SHFL", "ATOMG", "ATOMS", "BAR"):
        for tok in operands[:2]:
            t = tok.strip().lstrip("!").upper()
            if re.fullmatch(r"P\d+", t):
                written.add(t)
    elif base_op == "R2P":
        # Conservative: R2P may overwrite any P0..P6
        return {f"P{k}" for k in range(7)}
    return written


def _guards_mutually_exclusive(g1, g2):
    """Return True iff guards `g1` and `g2` are exact complements (`@Px` vs `@!Px`)."""
    if not g1 or not g2:
        return False
    u1, u2 = g1.upper(), g2.upper()
    if u1 in ("@PT", "@!PT", "@UPT", "@!UPT") or u2 in ("@PT", "@!PT", "@UPT", "@!UPT"):
        return False
    return (u1 == "@!" + u2[1:]) or (u2 == "@!" + u1[1:])


def _parse_ra_rb_gprs_rd14(base_op, mods, operands):
    """Return GPR register numbers read on `Ra`/`Rb` (multiplier / ALU source) slots for RD14 LL-11.

    Strictly excludes `IMAD.WIDE` 64-bit accumulator `Rc` (tier-1 bypass `4.24c`, legal down to `S01`)!
    """
    if base_op not in _RD14_WIDE_RDHI_RAB_OPS or not operands:
        return set()
    if base_op == "IMAD" and "MOV" in mods:
        return set()
    i = 0
    if base_op == "ISETP":
        while i < len(operands) and _RD13_PRED_TOK_RE.match(operands[i]):
            i += 1
        src_toks = operands[i : i + 2]
    elif base_op == "LOP3":
        if _RD13_PRED_TOK_RE.match(operands[0]):
            i = 1
        i += 1  # skip Rd
        src_toks = operands[i : i + 3]
    elif base_op in ("IADD3", "IADD"):
        i = 1  # skip Rd
        pd_scanned = 0
        while i < len(operands) and pd_scanned < 2 and _RD13_PRED_TOK_RE.match(operands[i]):
            i += 1
            pd_scanned += 1
        src_toks = operands[i : i + (3 if base_op == "IADD3" else 2)]
    elif base_op == "IMAD":
        i = 1  # skip Rd
        if i < len(operands) and _RD13_PRED_TOK_RE.match(operands[i]):
            i += 1  # skip optional Pd
        src_toks = operands[i : i + 2]  # ONLY Ra & Rb (exclude Rc!)
    else:
        src_toks = operands[1:3]

    out = set()
    for tok in src_toks:
        rm = _RD13_GPR_TOK_RE.match(tok)
        if rm and rm.group(1) != "RZ":
            out.add(int(rm.group(1)[1:]))
    return out


def _parse_imad_hi_rc_gpr_rd14(operands):
    """Return integer register number of `Rc` on `IMAD.HI*` if `Rc` is a non-`RZ` GPR, else None."""
    if len(operands) < 4:
        return None
    idx = 2 if _RD13_PRED_TOK_RE.match(operands[1]) else 1
    rc_idx = idx + 2
    if rc_idx >= len(operands):
        return None
    rm = _RD13_GPR_TOK_RE.match(operands[rc_idx])
    if rm and rm.group(1) != "RZ":
        return int(rm.group(1)[1:])
    return None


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
    strict_usetmaxnreg_spin=False,
):
    """Fail-closed RD8-RD14 Blackwell SASS soundness & portability verifier.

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
           unused operand or `.TF32` (`RD10_UF2FP_TRAP715`), `UTCATOMSWS`/`CREDUX`/`VIADDMNMX`/`FMNMX3`/`FFMA2`,
           `MUFU.*.F16x2` (`RD10_SM120_TRAP715`), and `UTMALDG.3D.W128` (`RD13_SM120_W128_TRAP715`, while
           whitelisting live SM120 `UTMASTG.2D.SCATTER4` & `UTMAPF.L2.2D.GATHER4`!).
         - B300 (`sm_103a`): 17 SM120 consumer UFPU/SIMD opcodes (`RD10_B300_SM120_UFPU_TRAP715`), `UF2FP`
           non-`URZ` unused operand (`RD10_UF2FP_TRAP715`), 14 non-`EX2` packed `MUFU.{F16x2,BF16x2}`
           (`RD11_B300_MUFU_PACKED_TRAP715`), and `CS2UR` absent opcode (`RD13_B300_CS2UR_ABSENT_TRAP`).
     10. B300 portability checks (`target_arch="sm_103a"`):
         - `BAR.SYNC.DEFER_BLOCKING` requires cumulative `d >= 8` before `MEMBAR` (`RD11_B300_BAR_DEFER_STALL_LT8`;
           even `[Y:S01] + MEMBAR.SC.CTA` bypasses `8,101c` on B300!), and `d >= 6` before any Class 1-3 op.
         - `BRA` / `BRA.U` requires `stall >= 4` (`RD11_B300_BRA_STALL_LT4`; `S01..S03` triggers B300
           wrong-path speculative fetch `+3.00c` diagonal `0x40/0x50/0x60` cliff & `+141.3%` `pJ_dyn`!).
     11. RD13 Wave-9 P0 special-register, barrier, `USETMAXREG` & TMA guards:
         - `RD13_CS2R64_STALL_LT6`: symmetric `lo=6 / hi=6` stall floor after 64-bit `CS2R` (no `.32`)
           to any reader of `Rd` OR `Rd+1` on BOTH SM120 & B300 (`S=1..5` reads STALE on both halves!).
         - `RD13_CS2UR_NON_ALU_STALL_LT6` / `RD13_CS2UR_ALU_STALL_LT4` (SM120): symmetric `UR_lo == UR_hi`
           requires `S >= 6` into `UMOV`/`MOV R,UR` (STALE at `S=4,5`!) and `S >= 4` into UDP ALU `UIADD3`.
         - `RD13_BAR0_PARTIAL_COUNT_TRAP715`: mixed partial-count `BAR 0, <count>` + full-CTA `BAR 0`
           in the same kernel traps `715` on SM120 & B300 (reserve `BAR 0` for `__syncthreads()`, use `BAR 1..15`).
         - `RD13_3WG_CTAPOOL_504_CAP`: 3-WG `USETMAXREG` sums `> 504` (`3x168`) deadlock `TRY_ALLOC`.
         - `RD13_USETMAXREG_UNGATED_SPIN`: emits `RuntimeWarning` (or fails closed when
           `strict_usetmaxnreg_spin=True`) on ungated `USETMAXREG.TRY_ALLOC` spin-wait (`+21-44 W` leak).
     12. RD14 Wave-10 P0 deferred-barrier, `EXEMPT`, carry, `IMAD.WIDE`/`HI`, unified `SB`, & texture/surface guards:
         - `RD14_BAR_DEFER_ARM_D6`: cumulative issue distance `d = S_bar + sum(S_intervening_ALU) >= 6`
           after `BAR.*.DEFER_BLOCKING` before any Class 1-3 op (`S=5`/`d=5` slips `99.5-99.9%`; `[S00, Y=0]`
           hard drain allowed; preserves B300 `>= S08` before `MEMBAR.SC.CTA`!).
         - `RD14_BAR_EXEMPT_CLOBBER`: bans ANY `BAR.*` carrying `EXEMPT` (`bits[124:122] == 0b101`; clobbers
           1-bit `pending_bar` latch, `444/444` stale; `SYNCS.ARRIVE [EX]` is 100% hardware-disjoint & safe!).
         - `RD14_ASYNC_PROXY_DUAL_EXEMPT`: bans dual-`EXEMPT` `FENCE.VIEW.ASYNC.S + UBLKCP*` without
           `MEMBAR.ALL.CTA` (`444/444` stale on B300 & `564/564` on SM120!).
         - `RD14_P0_CARRY_STALL_FLOOR`: enforces `P0`-carry RAW floor `>= 4` for `IADD3/IADD3.X -> IADD3.X`,
           `>= 5` for cross-pipe `IADD3/IADD3.X -> IMAD.X` on B300 (`32/32` fail at `S04`!), and SM120
           Explorer-measured `>= 5` for native `IADD/IADD.X -> IADD.X/IADD3.X` (modeling Port B `0.5/cy`
           `2`-cycle structural issue spacing so interleaved `ptxas` `IADD3.X` chains pass cleanly).
         - `RD14_IMAD_WIDE_RDHI_S04` & `RD14_IMAD_HI_ODD_RC_TRAP715`: rejects `IMAD.WIDE*` `Rd+1` (`Rd_hi`)
           consumed on `Ra`/`Rb` at `< 4` stall cycles (`S01..S03` silent corruption; `Rd->Rc` `4.24c` tier-1
           is safe down to `S01`!) and rejects `IMAD.HI*` with odd non-`RZ` `Rc` (`CUresult = 715`!).
         - `RD14_SB_FIRST_N_53` & `RD14_SUST_TO_TLD_STALE_L1`: unifies `LDG + TLD/TLD4/TEX/SULD` in per-`SBx`
           load counter (`54` pending loads followed by any subsequent load freezes even onto an empty barrier!),
           and rejects same-kernel `SUST -> TLD/TEX/TLD4` regardless of intervening `MEMBAR`/`CCTL.IVALL`
           (`CCTL.IVALL` wipes ONLY `LDG` L1; cure via `SULD` or next kernel launch!).

    Raises RuntimeError (fail-closed) on any P0 violation. Returns total SASS instructions audited.
    """
    try:
        from fused_blocks import _parse_rfc_insn
    except ImportError:
        from .fused_blocks import _parse_rfc_insn

    arch_norm = str(target_arch).strip().lower()
    is_b300 = arch_norm in ("sm_103a", "sm_103", "sm_100a", "sm_100", "b300")

    violations = []
    spin_warnings = []
    insns_audited = 0
    prev_meta = None  # (idx, mnem, guard, set_bars, y_flag, stall, line_stripped)
    pending_lds = {}  # addr_reg -> list[dict(idx, rbar, wbar, line)]
    pending_sb = [0] * 6
    pending_load_sb = [0] * 6  # RD14 LL-4 unified LDG + TLD/TLD4/TEX/SULD per-SBx counter
    dirty_umemsets_idx = None
    dirty_umemsets_line = None

    # RD13 per-entry & per-BB trackers
    cs2r64_defs = {}  # reg_num -> (prod_idx, accum_stall, "lo"|"hi", prod_line)
    cs2ur_defs = {}   # ur_num  -> (prod_idx, accum_stall, "lo"|"hi", prod_line)
    bar0_full_idx = None
    bar0_partial_hits = []  # list[(idx, stripped)]
    saw_pc_gate = False
    saw_bar0_before_umr = False
    umr_role_counts = []  # list[(idx, count, stripped)]

    # RD14 per-entry & per-BB trackers
    bar_defer_pending = None      # (prod_idx, accum_d, prod_line)
    saw_membar_all_cta = False
    exempt_fence_async_s = None   # (idx, stripped)
    saw_sust = None               # (idx, stripped) — per-entry only; CCTL.IVALL/MEMBAR do NOT clear!
    carry_defs = {}               # pred -> (prod_idx, prod_base, prod_mnem, prod_guard, prod_issue_t, prod_line)
    next_min_issue_t = 0
    last_portb_05_t = None
    imad_wide_rdhi_defs = {}      # reg_num -> (prod_idx, accum_stall, prod_line)

    def _finalize_entry():
        nonlocal bar0_full_idx, bar0_partial_hits, umr_role_counts, bar_defer_pending, saw_sust
        if bar0_full_idx is not None and bar0_partial_hits:
            for b_idx, b_line in bar0_partial_hits:
                violations.append(
                    f"RD13_BAR0_PARTIAL_COUNT_TRAP715 [{context}] insn#{b_idx}: "
                    f"mixed partial-count BAR 0 `{b_line}` and full-CTA BAR 0 (at #{bar0_full_idx}) "
                    f"in same kernel traps CUDA_ERROR_ILLEGAL_INSTRUCTION (Trap 715) on SM120 & B300 "
                    f"(reserve BAR 0 for __syncthreads(), use BAR 1..15 for subgroups; RD13 II-9)"
                )
        if len(umr_role_counts) == 3:
            tot = sum(c for _, c, _ in umr_role_counts)
            if tot > _RD13_3WG_CTAPOOL_MAX_REGS:
                u_idx, _, u_line = umr_role_counts[-1]
                sums = "+".join(str(c) for _, c, _ in umr_role_counts)
                violations.append(
                    f"RD13_3WG_CTAPOOL_504_CAP [{context}] insn#{u_idx}: "
                    f"3-WG USETMAXREG sum {sums} = {tot} > {_RD13_3WG_CTAPOOL_MAX_REGS} (3x168 hard "
                    f"Blackwell 3-WG CTAPOOL ceiling; deadlocks TRY_ALLOC forever; RD13 II-6): `{u_line}`"
                )
        if bar_defer_pending is not None:
            b_idx, b_dist, b_line = bar_defer_pending
            if b_dist < 6:
                violations.append(
                    f"RD14_BAR_DEFER_ARM_D6 [{context}] insn#{b_idx}: "
                    f"BAR.*.DEFER_BLOCKING ends block/entry with cumulative distance d={b_dist}c (< 6c floor; "
                    f"require d = S_bar + sum(S_ALU) >= 6 or [S00, Y=0] hard drain; RD14 KK-1): `{b_line}`"
                )
        bar0_full_idx = None
        bar0_partial_hits = []
        umr_role_counts = []
        bar_defer_pending = None
        saw_sust = None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith((".entry", ".endentry")):
            _finalize_entry()
            prev_meta = None
            pending_lds.clear()
            pending_sb = [0] * 6
            pending_load_sb = [0] * 6
            dirty_umemsets_idx = None
            dirty_umemsets_line = None
            cs2r64_defs.clear()
            cs2ur_defs.clear()
            saw_pc_gate = False
            saw_bar0_before_umr = False
            saw_membar_all_cta = False
            exempt_fence_async_s = None
            carry_defs.clear()
            next_min_issue_t = 0
            last_portb_05_t = None
            imad_wide_rdhi_defs.clear()
            continue

        # Reset intra-BB stall trackers on branch target labels
        if re.match(r"^[A-Za-z_.][A-Za-z0-9_.$]*:\s*(?:\[|$)", stripped):
            cs2r64_defs.clear()
            cs2ur_defs.clear()
            carry_defs.clear()
            next_min_issue_t = 0
            last_portb_05_t = None
            imad_wide_rdhi_defs.clear()
            saw_membar_all_cta = False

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
        sched_mark_code, sched_mark_name = _parse_rd14_sched_mark(line)
        is_exempt = (sched_mark_code == 5)

        body = _RD14_BITS_124_122_RE.sub("", _RD14_INLINE_MARK_RE.sub("", body)).strip()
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

        # Compute effective issue timestamp honoring Port B 0.5/cy (2-cycle structural issue spacing)
        is_portb_05 = base_op in _RD14_PORT_B_HALF_RATE_OPS
        if is_portb_05 and last_portb_05_t is not None:
            issue_t = max(next_min_issue_t, last_portb_05_t + 2)
        else:
            issue_t = next_min_issue_t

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

        # Rule 7 & RD14 LL-4: Unified 54-op SB0..SB5 cap & FIRST_N 53->54 cross-barrier load freeze
        for wb in waits:
            pending_sb[wb] = 0
            pending_load_sb[wb] = 0
        if base_op == "DEPBAR":
            dm = _RD11_DEPBAR_RE.search(body_nog)
            if dm:
                sb_i = int(dm.group(1))
                lim = int(dm.group(2), 0)
                pending_sb[sb_i] = min(pending_sb[sb_i], lim)
                pending_load_sb[sb_i] = min(pending_load_sb[sb_i], lim)
        set_bars_cur = {b for b in (rbar, wbar) if b is not None}
        is_unified_load = base_op in _RD14_UNIFIED_LOAD_SB_OPS
        if is_unified_load:
            for sb_full in range(6):
                if pending_load_sb[sb_full] >= _RD11_SB_MAX_PENDING:
                    violations.append(
                        f"RD14_SB_FIRST_N_53 [{context}] insn#{idx} (SB{sb_full}): "
                        f"{mnem} issued while SB{sb_full} already holds {pending_load_sb[sb_full]} "
                        f"unwaited unified LDG+TLD/TLD4/TEX/SULD load(s) (>= {_RD11_SB_MAX_PENDING}); "
                        f"reaching 54 loads on SB{sb_full} freezes the very next load even onto an "
                        f"empty barrier (cap at <= 53 when any load follows before draining; "
                        f"RD14 LL-4 FIRST_N 53->54): `{stripped}`"
                    )
                    break
        for sb_i in sorted(set_bars_cur):
            pending_sb[sb_i] += 1
            if is_unified_load:
                pending_load_sb[sb_i] += 1
            if pending_sb[sb_i] > _RD11_SB_MAX_PENDING:
                violations.append(
                    f"RD11_SB_OVERFLOW_54 [{context}] insn#{idx} (SB{sb_i}): "
                    f"{pending_sb[sb_i]} unwaited ops on SB{sb_i} (> {_RD11_SB_MAX_PENDING} razor-sharp "
                    f"Blackwell FIFO cliff; stripe across free scoreboards e.g. W4/W5 for 3.68-4.09x "
                    f"issue rescue; RD11 Front AA): `{stripped}`"
                )

        # Rule 12f (RD14 P0 LL-8): Same-kernel SUST -> TLD/TEX/TLD4 stale-L1 hazard (CCTL.IVALL-immune!)
        if base_op == "SUST":
            if saw_sust is None:
                saw_sust = (idx, stripped)
        elif saw_sust is not None and base_op in ("TLD", "TLD4", "TEX"):
            s_idx, s_line = saw_sust
            violations.append(
                f"RD14_SUST_TO_TLD_STALE_L1 [{context}] insn#{s_idx}->#{idx}: "
                f"same-kernel {mnem} after SUST `{s_line}` reads 16/16 stale L1 data regardless of "
                f"intervening MEMBAR/FENCE/BAR/CCTL.IVALL (CCTL.IVALL wipes ONLY LDG L1, leaving "
                f"TLD 2D & SULD resident; cure ONLY via SULD or next kernel launch; RD14 LL-8): `{stripped}`"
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

        # Rule 12b (RD14 P0 KK-3 & KK-4): BAR.* [EXEMPT] 1-bit pending_bar clobber ban
        # & dual-EXEMPT FENCE.VIEW.ASYNC.S + UBLKCP* without MEMBAR.ALL.CTA
        if base_op == "BAR" and is_exempt:
            violations.append(
                f"RD14_BAR_EXEMPT_CLOBBER [{context}] insn#{idx}: "
                f"{mnem} carries EXEMPT (bits[124:122]=0b101, mark={sched_mark_name}) which clobbers "
                f"the warp's 1-bit pending_bar latch (444/444 stale; BAR.ARV [EX] clobbers exact N-1 "
                f"non-completing warps; SYNCS.ARRIVE [EX] is hardware-disjoint & safe; RD14 KK-3): `{stripped}`"
            )
        if base_op == "BAR":
            saw_membar_all_cta = False
            exempt_fence_async_s = None
        elif base_op == "MEMBAR" and "ALL" in mods:
            saw_membar_all_cta = True
            exempt_fence_async_s = None
        elif base_op in ("STS", "STSM", "UMEMSETS"):
            saw_membar_all_cta = False
        elif base_op == "FENCE" and {"VIEW", "ASYNC", "S"}.issubset(mods):
            if is_exempt and not saw_membar_all_cta:
                exempt_fence_async_s = (idx, stripped)
            else:
                exempt_fence_async_s = None
        elif base_op in ("UBLKCP", "UBLKRED"):
            if is_exempt and exempt_fence_async_s is not None:
                f_idx, f_line = exempt_fence_async_s
                violations.append(
                    f"RD14_ASYNC_PROXY_DUAL_EXEMPT [{context}] insn#{f_idx}->#{idx}: "
                    f"dual-EXEMPT FENCE.VIEW.ASYNC.S (`{f_line}`) + {mnem} [EXEMPT] without "
                    f"MEMBAR.ALL.CTA (Class-3 BBBB wall) causes 100% stale async-proxy reads "
                    f"(444/444 B300 / 564/564 SM120; RD14 KK-4): `{stripped}`"
                )
            exempt_fence_async_s = None
            saw_membar_all_cta = False

        # Rule 12d (RD14 P0 LL-11): IMAD.HI* odd non-RZ Rc Trap 715
        if base_op == "IMAD" and "HI" in mods:
            rc_num = _parse_imad_hi_rc_gpr_rd14(operands)
            if rc_num is not None and (rc_num % 2 == 1):
                violations.append(
                    f"RD14_IMAD_HI_ODD_RC_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} has odd non-RZ Rc=R{rc_num} (Rc % 2 == 1); IMAD.HI* requires an "
                    f"even-aligned 64-bit Rc pair R[c+1:c] or RZ and hard-traps "
                    f"CUDA_ERROR_ILLEGAL_INSTRUCTION (CUresult = 715; RD14 LL-11): `{stripped}`"
                )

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
            elif base_op == "UTMALDG" and "W128" in mods:
                # RD13 HH-SM120-1d: UTMALDG.3D.W128 (0x3b4, bit 82=0) decodes as INVALID2 -> Trap 715!
                # Note: UTMASTG.2D.SCATTER4 (0x3b5, bit 83=1) & UTMAPF.L2.2D.GATHER4 (0x5b8, bit 84=1) are LIVE on SM120!
                violations.append(
                    f"RD13_SM120_W128_TRAP715 [{context}] insn#{idx}: "
                    f"{mnem} (UTMALDG.3D.W128, bit 82=0) decodes as INVALID2 and traps "
                    f"CUDA_ERROR_ILLEGAL_INSTRUCTION (Trap 715) on SM120 (B300-only; RD13 HH-SM120-1d): `{stripped}`"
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
            elif base_op == "CS2UR":
                violations.append(
                    f"RD13_B300_CS2UR_ABSENT_TRAP [{context}] insn#{idx}: "
                    f"{mnem} (0x8cb) is SM120-only and ABSENT from B300 (sm_103a) ISA -> Trap 715 "
                    f"(use CS2R.32/CS2R.64 at 2.000 wops/cy/SM; RD13 II-11): `{stripped}`"
                )

        # Rule 11a (RD13 P0): CS2R.64 symmetric lo=6 / hi=6 stall floor (BOTH SM120 & B300!)
        if base_op in ("BAR", "BSYNC"):
            cs2r64_defs.clear()
            cs2ur_defs.clear()
            carry_defs.clear()
            next_min_issue_t = 0
            last_portb_05_t = None
            imad_wide_rdhi_defs.clear()
        else:
            rd13_dsts, rd13_srcs = _parse_gpr_srcs_and_dsts_rd13(base_op, mods, operands)
            if cs2r64_defs and rd13_srcs:
                for sr in sorted(rd13_srcs):
                    if sr in cs2r64_defs:
                        p_idx, acc_st, half_tag, p_line = cs2r64_defs[sr]
                        if acc_st < 6:
                            violations.append(
                                f"RD13_CS2R64_STALL_LT6 [{context}] insn#{p_idx}->#{idx}: "
                                f"{mnem} reads 64-bit CS2R {half_tag} half R{sr} after {acc_st}c (< 6c floor; "
                                f"CS2R.64 is symmetric lo=6/hi=6 on SM120 & B300 — both Rd & Rd+1 read STALE "
                                f"at S=1..5; RD13 JJ-14/II-13): `{p_line}` -> `{stripped}`"
                            )
            for dg in rd13_dsts:
                cs2r64_defs.pop(dg, None)
            if base_op == "CS2R" and "32" not in mods and operands:
                dm_c = _RD13_GPR_TOK_RE.match(operands[0])
                if dm_c and dm_c.group(1) != "RZ":
                    rn_c = int(dm_c.group(1)[1:])
                    cs2r64_defs[rn_c] = (idx, 0, "lo", stripped)
                    cs2r64_defs[rn_c + 1] = (idx, 0, "hi", stripped)

            # Rule 11b (RD13 P0 SM120): CS2UR.32/64 consumer-pipe-dependent latency (UIADD3 >= 4c, UMOV/MOV R,UR >= 6c!)
            ur_dsts, ur_srcs = _parse_ur_srcs_and_dsts_rd13(base_op, mods, operands)
            if (not is_b300) and cs2ur_defs and ur_srcs:
                is_udp_alu = base_op in _RD13_UDP_ALU_CONSUMERS
                req_st = 4 if is_udp_alu else 6
                err_code = "RD13_CS2UR_ALU_STALL_LT4" if is_udp_alu else "RD13_CS2UR_NON_ALU_STALL_LT6"
                for us in sorted(ur_srcs):
                    if us in cs2ur_defs:
                        p_idx, acc_st, half_tag, p_line = cs2ur_defs[us]
                        if acc_st < req_st:
                            violations.append(
                                f"{err_code} [{context}] insn#{p_idx}->#{idx}: "
                                f"{mnem} reads CS2UR {half_tag} half UR{us} after {acc_st}c (< {req_st}c floor; "
                                f"SM120 CS2UR.32/64 is symmetric 4c into UDP ALU UIADD3, but reads STALE at "
                                f"S=4,5 -> requires S >= 6 into UMOV/MOV R,UR; RD13 JJ-14): `{p_line}` -> `{stripped}`"
                            )
            for du in ur_dsts:
                cs2ur_defs.pop(du, None)
            if (not is_b300) and base_op == "CS2UR" and operands:
                dm_u = _RD13_UR_TOK_RE.match(operands[0])
                if dm_u and dm_u.group(1).upper() != "URZ":
                    un_c = int(dm_u.group(1)[2:])
                    cs2ur_defs[un_c] = (idx, 0, "lo", stripped)
                    if "32" not in mods:
                        cs2ur_defs[un_c + 1] = (idx, 0, "hi", stripped)

            # Rule 12c (RD14 P0 LL-9 / LL-S6): Pipe-pair-dependent P0-carry bypass floor
            #   - IADD3/IADD3.X -> IADD3.X: >= 4c (SM120 & B300)
            #   - IADD3/IADD3.X -> IMAD*.X: >= 5c on B300 (32/32 FAIL at S04!), >= 4c on SM120
            #   - Native IADD/IADD.X -> IADD.X/IADD3.X: >= 5c on SM120 (Explorer-measured LL-S6; IADD->IMAD.X >= 4c)
            if carry_defs and "X" in mods and base_op in ("IADD3", "IADD", "IMAD"):
                _, cin_preds = _parse_carry_preds_rd14(base_op, mods, operands)
                for cp in sorted(cin_preds):
                    if cp in carry_defs:
                        p_idx, p_base, p_mnem, p_guard, p_issue_t, p_line = carry_defs[cp]
                        if _guards_mutually_exclusive(p_guard, guard):
                            continue
                        dt = issue_t - p_issue_t
                        if base_op == "IMAD":
                            req_c = 5 if is_b300 else 4
                            prov = (
                                "B300 cross-pipe Port-B -> Class-A IADD3->IMAD.X fails 32/32 at S04 (RD14 LL-9)"
                                if is_b300
                                else "Blackwell P0-carry floor (RD14 LL-9/LL-S6)"
                            )
                        elif (not is_b300) and p_base == "IADD":
                            req_c = 5
                            prov = "SM120 Explorer-measured native IADD/IADD.X -> IADD.X/IADD3.X fails 32/32 at S04 (RD14 LL-S6)"
                        else:
                            req_c = 4
                            prov = "intra-Port-B IADD3/IADD3.X -> IADD3.X has zero interlock below S04 (RD14 LL-9)"
                        if dt < req_c:
                            violations.append(
                                f"RD14_P0_CARRY_STALL_FLOOR [{context}] insn#{p_idx}->#{idx}: "
                                f"{mnem} consumes carry {cp} from {p_mnem} after {dt}c (< {req_c}c floor; "
                                f"{prov}): `{p_line}` -> `{stripped}`"
                            )

            written_preds = _parse_written_preds_rd14(base_op, mods, operands)
            if guard is None:
                for wp in written_preds:
                    carry_defs.pop(wp, None)
            if base_op in ("IADD3", "IADD"):
                c_outs, _ = _parse_carry_preds_rd14(base_op, mods, operands)
                for wp in c_outs:
                    carry_defs[wp] = (idx, base_op, mnem, guard, issue_t, stripped)

            # Rule 12e (RD14 P0 LL-11 / LL-S7): IMAD.WIDE* Rd_hi (Rd+1) -> Ra/Rb < 4c silent corruption hole
            if imad_wide_rdhi_defs:
                rab_srcs = _parse_ra_rb_gprs_rd14(base_op, mods, operands)
                for sr in sorted(rab_srcs):
                    if sr in imad_wide_rdhi_defs:
                        p_idx, acc_st, p_line = imad_wide_rdhi_defs[sr]
                        if acc_st < 4:
                            violations.append(
                                f"RD14_IMAD_WIDE_RDHI_S04 [{context}] insn#{p_idx}->#{idx}: "
                                f"{mnem} reads IMAD.WIDE Rd_hi R{sr} on Ra/Rb after {acc_st}c (< 4c floor; "
                                f"S01..S03 silently corrupts 26/32 lanes on B300 & 11-26/32 on SM120; "
                                f"Rd->Rc 64b acc is 4.24c safe down to S01; RD14 LL-11): `{p_line}` -> `{stripped}`"
                            )
            if guard is None:
                for dg in rd13_dsts:
                    imad_wide_rdhi_defs.pop(dg, None)
            if base_op == "IMAD" and "WIDE" in mods and operands:
                dm_w = _RD13_GPR_TOK_RE.match(operands[0])
                if dm_w and dm_w.group(1) != "RZ":
                    imad_wide_rdhi_defs[int(dm_w.group(1)[1:]) + 1] = (idx, 0, stripped)

            step_st = max(1, stall)
            if cs2r64_defs:
                cs2r64_defs = {
                    rk: (pi, ast + step_st, ht, pl)
                    for rk, (pi, ast, ht, pl) in cs2r64_defs.items()
                    if (ast + step_st) < 6
                }
            if cs2ur_defs:
                cs2ur_defs = {
                    uk: (pi, ast + step_st, ht, pl)
                    for uk, (pi, ast, ht, pl) in cs2ur_defs.items()
                    if (ast + step_st) < 6
                }
            if imad_wide_rdhi_defs:
                imad_wide_rdhi_defs = {
                    rk: (pi, ast + step_st, pl)
                    for rk, (pi, ast, pl) in imad_wide_rdhi_defs.items()
                    if (ast + step_st) < 4
                }
            if is_portb_05:
                last_portb_05_t = issue_t
            next_min_issue_t = issue_t + step_st
            if carry_defs:
                carry_defs = {
                    pk: entry
                    for pk, entry in carry_defs.items()
                    if (next_min_issue_t - entry[4]) < 10
                }

        # Rule 11c (RD13 P0): BAR 0 partial-count Trap 715 & producer-consumer barrier gate tracking
        if base_op == "BAR":
            bar_id, has_cnt = _parse_bar_id_and_count_rd13(mnem, operands)
            if bar_id == 0:
                if has_cnt:
                    bar0_partial_hits.append((idx, stripped))
                else:
                    if bar0_full_idx is None:
                        bar0_full_idx = idx
                    saw_pc_gate = False
                    saw_bar0_before_umr = True
            elif bar_id is not None and bar_id != 0:
                saw_pc_gate = True
                saw_bar0_before_umr = False
            elif mnem.startswith(("BAR.ARV", "BAR.ARRIVE")):
                bid_arv = _parse_int_imm(operands[0]) if operands else None
                if bid_arv is not None and bid_arv != 0:
                    saw_pc_gate = True
                    saw_bar0_before_umr = False
        elif base_op == "SYNCS":
            saw_pc_gate = True
            saw_bar0_before_umr = False

        # Rule 11d (RD13 P0): 3-WG CTAPOOL = 504 cap & ungated USETMAXREG.TRY_ALLOC spin warning
        if base_op == "USETMAXREG":
            reg_imm = None
            has_up = False
            for tok in operands:
                if re.fullmatch(r"UP\d+", tok.upper()):
                    has_up = True
                iv = _parse_int_imm(tok)
                if iv is not None:
                    reg_imm = iv
            if reg_imm is not None and reg_imm > 0:
                umr_role_counts.append((idx, reg_imm, stripped))
            is_try_alloc = ("TRY_ALLOC" in mnem) or ("ALLOC" in mods and "DEALLOC" not in mods)
            if is_try_alloc:
                has_spin_bra = False
                seen_ahead = 0
                for nxt in lines[idx + 1 :]:
                    nm = _RD8_CTRL_RE.search(nxt)
                    if not nm:
                        continue
                    seen_ahead += 1
                    nb = nm.group(6).strip().upper()
                    if "BRA" in nb and ("!UP" in nb or "@!UP" in nb):
                        has_spin_bra = True
                        break
                    if seen_ahead >= 4:
                        break
                if (has_spin_bra or has_up or saw_bar0_before_umr) and not saw_pc_gate:
                    msg = (
                        f"RD13_USETMAXREG_UNGATED_SPIN [{context}] insn#{idx}: "
                        f"ungated {mnem} spin-wait without preceding non-0 BAR/SYNCS gate leaks "
                        f"+32.5-44.1 W (SM120) / +21.1-29.6 W (B300); cure via producer bar.arrive / "
                        f"consumer bar.sync (BAR 1..15; RD13 JJ-12/II-8): `{stripped}`"
                    )
                    if strict_usetmaxnreg_spin:
                        violations.append(msg)
                    else:
                        spin_warnings.append(msg)

        # Rule 10 & Rule 12a (RD11/RD14 P0 KK-1/KK-2): Deferred-barrier cumulative arming law
        #   - `d = S_bar + sum(S_intervening_ALU) >= 6` before any Class 1-3 op on SM120 & B300
        #   - Preserves B300 `>= S08` before `MEMBAR` (`RD11_B300_BAR_DEFER_STALL_LT8`)
        #   - `[S00, Y=0]` is a hard pipeline drain (blocks even Class-0 ALU & overrides EXEMPT)
        if bar_defer_pending is not None:
            b_idx, b_dist, b_line = bar_defer_pending
            class0_ops = _RD14_BAR_CLASS0_COMMON if is_b300 else (_RD14_BAR_CLASS0_COMMON | _RD14_BAR_CLASS0_SM120)
            is_class0 = base_op in class0_ops
            is_class3 = (base_op == "MEMBAR")
            is_class2 = (
                base_op in _RD14_BAR_CLASS2_OPS
                or (base_op in ("BRA", "BRX", "BRXU") and guard is None)
            )
            if is_class0:
                if stall == 0 and not y_flag:
                    bar_defer_pending = None
                else:
                    bar_defer_pending = (b_idx, b_dist + stall, b_line)
            else:
                released_by_exempt = is_exempt and (not is_class3) and ((not is_class2) or (not y_flag))
                if released_by_exempt:
                    bar_defer_pending = (b_idx, b_dist + stall, b_line)
                else:
                    if b_dist < 6:
                        violations.append(
                            f"RD14_BAR_DEFER_ARM_D6 [{context}] insn#{b_idx}->#{idx}: "
                            f"BAR.*.DEFER_BLOCKING cumulative issue distance d={b_dist}c (< 6c floor) "
                            f"before Class 1-3 op `{mnem}` (S=5 / d=5 slips 99.5-99.9% under SMSP contention; "
                            f"require d = S_bar + sum(S_ALU) >= 6 or [S00, Y=0] hard drain; RD14 KK-1): "
                            f"`{b_line}` -> `{stripped}`"
                        )
                    if is_b300 and base_op == "MEMBAR" and b_dist < 8:
                        violations.append(
                            f"RD11_B300_BAR_DEFER_STALL_LT8 [{context}] insn#{b_idx}->#{idx}: "
                            f"BAR.*.DEFER_BLOCKING cumulative distance d={b_dist}c (< S08) before "
                            f"{mnem} on {target_arch}; on B300 even BAR.SYNC.DEFER_BLOCKING [Y:S01] + "
                            f"MEMBAR.SC.CTA bypasses by 8,101c (require >= S08 before MEMBAR.SC.CTA; "
                            f"RD11 Front BB): `{b_line}` -> `{stripped}`"
                        )
                    bar_defer_pending = None

        if base_op == "BAR" and "DEFER_BLOCKING" in mods:
            if not (stall == 0 and not y_flag):
                bar_defer_pending = (idx, stall, stripped)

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
            cs2r64_defs.clear()
            cs2ur_defs.clear()
            carry_defs.clear()
            next_min_issue_t = 0
            last_portb_05_t = None
            imad_wide_rdhi_defs.clear()
        else:
            prev_meta = (idx, mnem, guard, set_bars_cur, y_flag, stall, stripped)

    _finalize_entry()

    for w in spin_warnings:
        warnings.warn(w, RuntimeWarning, stacklevel=2)

    if violations:
        summary = "\n  ".join(violations[:8])
        raise RuntimeError(
            f"RD8-RD14 Blackwell SASS verification FAILED ({len(violations)} finding(s)):\n  {summary}"
        )
    return insns_audited


def verify_b300_portability(
    lines,
    context="schedule",
    *,
    allow_cctl_rml2=False,
    strict_usetmaxnreg_spin=False,
):
    """Fail-closed B300 (`sm_103a`) portability audit (adds BAR.SYNC.DEFER_BLOCKING >= S08 before
    MEMBAR.SC.CTA & d >= 6 before Class 1-3 ops, BRA >= S04, 17 SM120 UFPU Trap 715, 14 packed
    MUFU Trap 715, RD13 B300 CS2UR-absent Trap 715, and RD14 B300 IADD3->IMAD.X >= S05 carry floor
    checks on top of RD8-RD14 universal guards)."""
    return verify_rd8_scoreboard_and_war(
        lines,
        context=context,
        target_arch="sm_103a",
        allow_cctl_rml2=allow_cctl_rml2,
        strict_usetmaxnreg_spin=strict_usetmaxnreg_spin,
    )


def check_rd13_usetmaxnreg_spin_warnings(lines, context="schedule"):
    """Advisory RD13 checker returning ungated `USETMAXREG.TRY_ALLOC` spin-wait warnings (`+21-44 W`)."""
    warns = []
    saw_pc_gate = False
    saw_bar0 = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith((".entry", ".endentry")):
            saw_pc_gate = False
            saw_bar0 = False
            continue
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
        operands = _split_operands(body_nog)
        if base == "BAR":
            bar_id, has_cnt = _parse_bar_id_and_count_rd13(mnem, operands)
            if bar_id == 0 and not has_cnt:
                saw_pc_gate = False
                saw_bar0 = True
            elif (bar_id is not None and bar_id != 0) or (
                mnem.startswith(("BAR.ARV", "BAR.ARRIVE"))
                and operands
                and (_parse_int_imm(operands[0]) or 0) != 0
            ):
                saw_pc_gate = True
                saw_bar0 = False
        elif base == "SYNCS":
            saw_pc_gate = True
            saw_bar0 = False
        elif base == "USETMAXREG" and (("TRY_ALLOC" in mnem) or ("ALLOC" in mods and "DEALLOC" not in mods)):
            has_up = any(re.fullmatch(r"UP\d+", tok.upper()) for tok in operands)
            has_spin_bra = False
            seen = 0
            for nxt in lines[idx + 1 :]:
                nm = _RD8_CTRL_RE.search(nxt)
                if not nm:
                    continue
                seen += 1
                nb = nm.group(6).strip().upper()
                if "BRA" in nb and ("!UP" in nb or "@!UP" in nb):
                    has_spin_bra = True
                    break
                if seen >= 4:
                    break
            if (has_spin_bra or has_up or saw_bar0) and not saw_pc_gate:
                warns.append(
                    f"RD13_USETMAXREG_UNGATED_SPIN [{context}] insn#{idx}: "
                    f"ungated {mnem} spin-wait leaks +32.5-44.1 W (SM120) / +21.1-29.6 W (B300); "
                    f"gate behind non-0 BAR/SYNCS after producer DEALLOC (RD13 JJ-12/II-8)"
                )
    return warns


def check_rd12_b300_smem_portability_warnings(lines, context="schedule"):
    """Advisory RD12/RD13 portability check when porting SM120 schedules to B300 (`sm_103a`).

    Flags:
      - Back-to-back `STS.128` / `STSM.*.4` (B300 hardwired 7/8 `112 B/cy` throttle, `Q_hw=14`;
        split to `2x STS.64` / `STSM.x2` for `+14.28%` BW & `-4.68%..-5.63% pJ_tot/B`; SM120 has 0 throttle).
      - `ATOMS.CAST.SPIN` / `ATOMS.CAST.SPIN.64` software CAS spin-loops (F32/U64 SMEM atomics).
      - RD13 ungated `USETMAXREG.TRY_ALLOC` spin-wait (`+21.1-29.6 W` B300 / `+32.5-44.1 W` SM120).
    """
    warnings_out = []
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
                warnings_out.append(
                    f"RD12_B300_STSM4_THROTTLE [{context}] insn#{prev_sts128}->#{idx}: "
                    f"back-to-back {mnem} hits B300's 7/8 (112 B/cy, Q_hw=14) store throttle "
                    f"(use 2x STS.64 / STSM.x2 on B300 for +14.28% BW & -4.7..-5.6% pJ_tot/B)"
                )
            prev_sts128 = idx
        elif base in ("LDS", "LDSM"):
            # 1:1 LDS+STS interleave hides B300's 7/8 throttle completely (127.99 B/cy, RD12 Front EE)
            prev_sts128 = None

        if base == "ATOMS" and {"CAST", "SPIN"}.issubset(mods):
            warnings_out.append(
                f"RD12_ATOMS_CAST_SPIN [{context}] insn#{idx}: "
                f"{mnem} lowers to 5-insn software CAS spin-loop (96c SBDA / 3,145-3,433c SA); "
                f"use SHFL+ELECT (F32) or uint32_t counters (U64 -> ATOMS.POPC.INC.32)"
            )
    warnings_out.extend(check_rd13_usetmaxnreg_spin_warnings(lines, context=context))
    return warnings_out


def assemble_cubin(sass_lines, out_cubin, keep_sass=False, target_arch="sm_120a"):
    """Assemble SASS lines with cubit and audit RD7 #024 RFC + RD8-RD14 scoreboard/WAR/Trap715/RD14 guards + OPEX errors."""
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
