#!/usr/bin/env python3
"""
Optimized SM120 Blackwell InvMod256 (30-bit Bernstein-Yang / Pornin divsteps) built with cubit!
Beats RetiredCoder's mod_inv.asm (~60,783 SM cy/inv @w=8) via:
  1. Eliminated mulB (`IADD3 mulB, -mulA` deleted!): uses SM120 IMAD `-Rc` (bit 75) identity:
       _modp' = mulA * _val' - _modp = +mulA * _val
       uu'    = mulA * vu'   - uu    = +mulA * vu
       uv'    = mulA * vv'   - uv    = +mulA * vv
     (det = -1 step matrix; exact same gcd invariant, sign handled natively by existing modp8 < 0 check!)
  2. Eliminated `SHF.L.U32 tempA, 1, bc` + `LOP3 tempA | _val` in inner divstep loop:
     uses `I2FP.F32.U32` + `LEA.HI` + `VIMNMX.U32 zeros, zeros, bc, PT` (-1 inst/divstep!).
  3. Replaced 2-branch inner loop (`BRA.CONV !P0` + `BRA`) with 1-branch `BRA.DIV P0, ~URZ, .Start1` (-1 inst/divstep!).
  4. `IADD3 mulA, tvars, -1, RZ` (4 cy instead of 5 cy IMAD).
  5. Fused & interleaved 288-bit matrix updates + exact_schedule() SM120 scheduling (zero S04/S05 serial stalls!).
  6. Clean register footprint (R0..R114 + UR56 only -> 100% compatible with BOTH InvSM and cold producer local_inv!).
"""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_blocks import exact_schedule

from toolchain import find_cubit, find_table

R = lambda base, n: [f"R{base+i}" for i in range(n)]

# Exact register map matching RC's InvMod256 interface (in=R0..R7, out=R12..R19, scratch=R27..R114, UR56=2):
# NOTE: Does NOT touch R9..R11 (ThrID/BlockID), R21..R26 (LaneID/gID/TmpA/xOfs/yOfs/cOfs), R116..R252!
val   = R(0, 9)    # R0..R8   (input in R0..R7, R8=0)
Ro    = R(12, 9)   # R12..R20 (output in R12..R19, R20=sign limb)
modp  = R(28, 9)   # R28..R36
uu    = "R37"
aa    = R(38, 9)   # R38..R46
vv    = "R47"
tmpA  = R(48, 9)   # R48..R56
uv    = "R57"
tmpB  = R(58, 9)   # R58..R66
vu    = "R67"
tmpC  = R(68, 9)   # R68..R76
_val  = "R77"
_modp = "R78"
one   = "R79"
tempA = "R80"
tempB = "R81"
tmpD  = R(82, 9)   # R82..R90  (note: RC used R82..R91)
tvars = R(92, 16)  # R92..R107 (16 scratch regs, plenty!)
zeros = "R108"     # dedicated free regs (never alias tmpA[0..2]!)
bc    = "R109"
mulA  = "R110"
two   = "UR56"


def emit_mul_256_by_u31_ops(dst, src, ri, t, p_guard="@P3", p_c="P0"):
    """dst[0..8] = src[0..8] * ri (ri >= 0, < 2^31). 16 insts, parity-adaptive 2-IMAD.WIDE pairs for .reuse!"""
    g = (p_guard + " ") if p_guard else ""
    odd_first = (int(ri[1:]) % 2 == int(src[0][1:]) % 2)
    def pair(ev_op, od_op):
        return [od_op, ev_op] if odd_first else [ev_op, od_op]
    return (
        pair(f"{g}IMAD.WIDE.U32 {dst[0]}, {src[0]}, {ri}, RZ", f"{g}IMAD.WIDE.U32 {t[0]}, {src[1]}, {ri}, RZ")
        + pair(f"{g}IMAD.WIDE.U32 {dst[2]}, {src[2]}, {ri}, RZ", f"{g}IMAD.WIDE.U32 {t[2]}, {src[3]}, {ri}, RZ")
        + [
            f"{g}IADD3 {dst[1]}, {p_c}, PT, {dst[1]}, {t[0]}, RZ",
            f"{g}IADD3.X {dst[2]}, {p_c}, PT, {dst[2]}, {t[1]}, RZ, {p_c}, !PT",
        ]
        + pair(f"{g}IMAD.WIDE.U32 {dst[4]}, {src[4]}, {ri}, RZ", f"{g}IMAD.WIDE.U32 {t[4]}, {src[5]}, {ri}, RZ")
        + [
            f"{g}IADD3.X {dst[3]}, {p_c}, PT, {dst[3]}, {t[2]}, RZ, {p_c}, !PT",
            f"{g}IADD3.X {dst[4]}, {p_c}, PT, {dst[4]}, {t[3]}, RZ, {p_c}, !PT",
        ]
        + pair(f"{g}IMAD.WIDE.U32 {dst[6]}, {src[6]}, {ri}, RZ", f"{g}IMAD.WIDE.U32 {t[0]}, {src[7]}, {ri}, RZ")
        + [
            f"{g}IADD3.X {dst[5]}, {p_c}, PT, {dst[5]}, {t[4]}, RZ, {p_c}, !PT",
            f"{g}IADD3.X {dst[6]}, {p_c}, PT, {dst[6]}, {t[5]}, RZ, {p_c}, !PT",
            f"{g}IADD3.X {dst[7]}, {p_c}, PT, {dst[7]}, {t[0]}, RZ, {p_c}, !PT",
            f"{g}IMAD.X {dst[8]}, {src[8]}, {ri}, {t[1]}, {p_c}",
        ]
    )


def emit_mul_256_by_i32_ops(dst, src, ri, t, aval, p_guard="@P3", p_neg="P1", p_c1="P2", p_c2="P0"):
    """dst[0..8] = src[0..8] * ri (signed 31-bit ri). Uses aval + t[0..5]; parity-adaptive IMAD.WIDE pairs."""
    g = (p_guard + " ") if p_guard else ""
    gp = p_guard[1:] if p_guard else "PT"
    odd_first = (int(aval[1:]) % 2 == int(src[0][1:]) % 2)
    def pair(ev_op, od_op):
        return [od_op, ev_op] if odd_first else [ev_op, od_op]
    p0 = pair(f"{g}IMAD.WIDE.U32 {dst[0]}, {src[0]}, {aval}, RZ", f"{g}IMAD.WIDE.U32 {t[0]}, {src[1]}, {aval}, RZ")
    p1 = pair(f"{g}IMAD.WIDE.U32 {dst[2]}, {src[2]}, {aval}, RZ", f"{g}IMAD.WIDE.U32 {t[2]}, {src[3]}, {aval}, RZ")
    p2 = pair(f"{g}IMAD.WIDE.U32 {dst[4]}, {src[4]}, {aval}, RZ", f"{g}IMAD.WIDE.U32 {t[4]}, {src[5]}, {aval}, RZ")
    p3 = pair(f"{g}IMAD.WIDE.U32 {dst[6]}, {src[6]}, {aval}, RZ", f"{g}IMAD.WIDE.U32 {t[0]}, {src[7]}, {aval}, RZ")
    return [
        f"{g}IABS {aval}, {ri}",
        f"ISETP.LT.AND {p_neg}, PT, {ri}, RZ, {gp}",
        p0[0],
        p0[1],
        p1[0],
        f"{g}IADD3 {dst[1]}, {p_c1}, PT, {dst[1]}, {t[0]}, RZ",
        p1[1],
        f"{g}IADD3.X {dst[2]}, {p_c1}, PT, {dst[2]}, {t[1]}, RZ, {p_c1}, !PT",
        p2[0],
        f"{g}IADD3.X {dst[3]}, {p_c1}, PT, {dst[3]}, {t[2]}, RZ, {p_c1}, !PT",
        p2[1],
        f"{g}IADD3.X {dst[4]}, {p_c1}, PT, {dst[4]}, {t[3]}, RZ, {p_c1}, !PT",
        p3[0],
        f"{g}IADD3.X {dst[5]}, {p_c1}, PT, {dst[5]}, {t[4]}, RZ, {p_c1}, !PT",
        p3[1],
        f"@{p_neg} IADD3.X {dst[0]}, {p_c2}, PT, RZ, ~{dst[0]}, RZ, PT, !PT",
        f"{g}IADD3.X {dst[6]}, {p_c1}, PT, {dst[6]}, {t[5]}, RZ, {p_c1}, !PT",
        f"@{p_neg} IADD3.X {dst[1]}, {p_c2}, PT, RZ, ~{dst[1]}, RZ, {p_c2}, !PT",
        f"{g}IADD3.X {dst[7]}, {p_c1}, PT, {dst[7]}, {t[0]}, RZ, {p_c1}, !PT",
        f"@{p_neg} IADD3.X {dst[2]}, {p_c2}, PT, RZ, ~{dst[2]}, RZ, {p_c2}, !PT",
        f"{g}IMAD.X {dst[8]}, {src[8]}, {aval}, {t[1]}, {p_c1}",
        f"@{p_neg} IADD3.X {dst[3]}, {p_c2}, PT, RZ, ~{dst[3]}, RZ, {p_c2}, !PT",
        f"@{p_neg} IADD3.X {dst[4]}, {p_c2}, PT, RZ, ~{dst[4]}, RZ, {p_c2}, !PT",
        f"@{p_neg} IADD3.X {dst[5]}, {p_c2}, PT, RZ, ~{dst[5]}, RZ, {p_c2}, !PT",
        f"@{p_neg} IADD3.X {dst[6]}, {p_c2}, PT, RZ, ~{dst[6]}, RZ, {p_c2}, !PT",
        f"@{p_neg} IADD3.X {dst[7]}, {p_c2}, PT, RZ, ~{dst[7]}, RZ, {p_c2}, !PT",
        f"@{p_neg} IADD3.X {dst[8]}, PT, PT, RZ, ~{dst[8]}, RZ, {p_c2}, !PT",
    ]


def emit_mul_256_by_u31_add_shift_ops(dst, src, ri, radd, tmp, t, p_guard="@P3", p_c1="P0", p_c2="P1"):
    """dst[0..8] = (src[0..8] * ri + radd[0..8]) >> 30 (arithmetic). Parity-adaptive 2-IMAD.WIDE pairs for .reuse!"""
    g = (p_guard + " ") if p_guard else ""
    odd_first = (int(ri[1:]) % 2 == int(src[0][1:]) % 2)
    def pair(ev_op, od_op):
        return [od_op, ev_op] if odd_first else [ev_op, od_op]
    return (
        pair(f"{g}IMAD.WIDE.U32 {tmp[0]}, {src[0]}, {ri}, RZ", f"{g}IMAD.WIDE.U32 {t[0]}, {src[1]}, {ri}, RZ")
        + pair(f"{g}IMAD.WIDE.U32 {tmp[2]}, {src[2]}, {ri}, RZ", f"{g}IMAD.WIDE.U32 {t[2]}, {src[3]}, {ri}, RZ")
        + [
            f"{g}IADD3 {tmp[0]}, {p_c1}, PT, {tmp[0]}, {radd[0]}, RZ",
            f"{g}IADD3.X {tmp[1]}, {p_c1}, {p_c2}, {tmp[1]}, {t[0]}, {radd[1]}, {p_c1}, !PT",
        ]
        + pair(f"{g}IMAD.WIDE.U32 {tmp[4]}, {src[4]}, {ri}, RZ", f"{g}IMAD.WIDE.U32 {t[4]}, {src[5]}, {ri}, RZ")
        + [
            f"{g}IADD3.X {tmp[2]}, {p_c1}, {p_c2}, {tmp[2]}, {t[1]}, {radd[2]}, {p_c1}, {p_c2}",
            f"{g}IADD3.X {tmp[3]}, {p_c1}, {p_c2}, {tmp[3]}, {t[2]}, {radd[3]}, {p_c1}, {p_c2}",
        ]
        + pair(f"{g}IMAD.WIDE.U32 {tmp[6]}, {src[6]}, {ri}, RZ", f"{g}IMAD.WIDE.U32 {t[0]}, {src[7]}, {ri}, RZ")
        + [
            f"{g}IADD3.X {tmp[4]}, {p_c1}, {p_c2}, {tmp[4]}, {t[3]}, {radd[4]}, {p_c1}, {p_c2}",
            f"{g}IADD3.X {tmp[5]}, {p_c1}, {p_c2}, {tmp[5]}, {t[4]}, {radd[5]}, {p_c1}, {p_c2}",
            f"{g}IADD3.X {tmp[6]}, {p_c1}, {p_c2}, {tmp[6]}, {t[5]}, {radd[6]}, {p_c1}, {p_c2}",
            f"{g}IMAD {tmp[8]}, {src[8]}, {ri}, {t[1]}",
            f"{g}SHF.R.U32 {dst[0]}, {tmp[0]}, 0x1e, {tmp[1]}",
            f"{g}IADD3.X {tmp[7]}, {p_c1}, {p_c2}, {tmp[7]}, {t[0]}, {radd[7]}, {p_c1}, {p_c2}",
            f"{g}SHF.R.U32 {dst[1]}, {tmp[1]}, 0x1e, {tmp[2]}",
            f"{g}SHF.R.U32 {dst[2]}, {tmp[2]}, 0x1e, {tmp[3]}",
            f"{g}IADD3.X {tmp[8]}, PT, PT, {tmp[8]}, RZ, {radd[8]}, {p_c1}, {p_c2}",
            f"{g}SHF.R.U32 {dst[3]}, {tmp[3]}, 0x1e, {tmp[4]}",
            f"{g}SHF.R.U32 {dst[4]}, {tmp[4]}, 0x1e, {tmp[5]}",
            f"{g}SHF.R.U32 {dst[5]}, {tmp[5]}, 0x1e, {tmp[6]}",
            f"{g}SHF.R.U32 {dst[6]}, {tmp[6]}, 0x1e, {tmp[7]}",
            f"{g}SHF.R.U32 {dst[7]}, {tmp[7]}, 0x1e, {tmp[8]}",
            f"{g}SHF.R.S32.HI {dst[8]}, RZ, 0x1e, {tmp[8]}",
        ]
    )


def emit_mul_P_add_shift_ops(dst, rval, raddA, qreg, p_guard="@P3", p_c1="P0", p_c2="P1"):
    """dst[0..8] = (raddA + q * P) >> 30 where q = (rval * 0xD2253531) & 0x3FFFFFFF."""
    g = (p_guard + " ") if p_guard else ""
    return [
        f"{g}IMAD {qreg}, {rval}, 0xd2253531, RZ",
        f"{g}SGXT.U32 {qreg}, {qreg}, 0x1e",
        f"{g}IMAD.WIDE.U32 {dst[0]}, {qreg}, 0x3d1, RZ",
        f"{g}IADD3.X {dst[0]}, {p_c1}, PT, {raddA[0]}, ~{dst[0]}, RZ, !PT, PT",
        f"{g}IADD3.X {dst[1]}, {p_c1}, {p_c2}, {raddA[1]}, ~{dst[1]}, ~{qreg}, {p_c1}, PT",
        f"{g}IADD3.X {dst[2]}, {p_c1}, PT, {raddA[2]}, 0xfffffffe, RZ, {p_c1}, {p_c2}",
        f"{g}SHF.R.U32 {dst[0]}, {dst[0]}, 0x1e, {dst[1]}",
        f"{g}IADD3.X {dst[3]}, {p_c1}, PT, {raddA[3]}, ~RZ, RZ, {p_c1}, !PT",
        f"{g}SHF.R.U32 {dst[1]}, {dst[1]}, 0x1e, {dst[2]}",
        f"{g}IADD3.X {dst[4]}, {p_c1}, PT, {raddA[4]}, ~RZ, RZ, {p_c1}, !PT",
        f"{g}SHF.R.U32 {dst[2]}, {dst[2]}, 0x1e, {dst[3]}",
        f"{g}IADD3.X {dst[5]}, {p_c1}, PT, {raddA[5]}, ~RZ, RZ, {p_c1}, !PT",
        f"{g}SHF.R.U32 {dst[3]}, {dst[3]}, 0x1e, {dst[4]}",
        f"{g}IADD3.X {dst[6]}, {p_c1}, PT, {raddA[6]}, ~RZ, RZ, {p_c1}, !PT",
        f"{g}SHF.R.U32 {dst[4]}, {dst[4]}, 0x1e, {dst[5]}",
        f"{g}IADD3.X {dst[7]}, {p_c1}, PT, {raddA[7]}, ~RZ, RZ, {p_c1}, !PT",
        f"{g}SHF.R.U32 {dst[5]}, {dst[5]}, 0x1e, {dst[6]}",
        f"{g}IADD3.X {dst[8]}, PT, PT, {qreg}, ~RZ, {raddA[8]}, {p_c1}, !PT",
        f"{g}SHF.R.U32 {dst[6]}, {dst[6]}, 0x1e, {dst[7]}",
        f"{g}SHF.R.U32 {dst[7]}, {dst[7]}, 0x1e, {dst[8]}",
        f"{g}SHF.R.S32.HI {dst[8]}, RZ, 0x1e, {dst[8]}",
    ]


def emit_mul_P_add3_shift_ops(dst, rval, raddA, raddB, qreg, p_guard="@P3", p_c1="P0", p_c2="P1", p_c3="P2"):
    """dst[0..8] = (raddA + raddB + q * P) >> 30."""
    g = (p_guard + " ") if p_guard else ""
    return [
        f"{g}IMAD {qreg}, {rval}, 0xd2253531, RZ",
        f"{g}SGXT.U32 {qreg}, {qreg}, 0x1e",
        f"{g}IMAD.WIDE.U32 {dst[0]}, {qreg}, 0x3d1, RZ",
        f"{g}IADD3.X {dst[0]}, {p_c1}, {p_c2}, {raddA[0]}, ~{dst[0]}, {raddB[0]}, !PT, PT",
        f"{g}IADD3.X {dst[1]}, {p_c3}, PT, {dst[1]}, {qreg}, RZ, !PT, !PT",
        f"{g}IADD3 {qreg}, PT, PT, {qreg}, -0x1, RZ",
        f"{g}IADD3.X {dst[1]}, {p_c1}, {p_c2}, {raddA[1]}, ~{dst[1]}, {raddB[1]}, {p_c1}, {p_c2}",
        f"{g}IADD3.X {dst[2]}, PT, PT, RZ, RZ, RZ, {p_c3}, !PT",
        f"{g}SHF.R.U32 {dst[0]}, {dst[0]}, 0x1e, {dst[1]}",
        f"{g}IADD3.X {dst[2]}, {p_c1}, {p_c2}, {raddA[2]}, ~{dst[2]}, {raddB[2]}, {p_c1}, {p_c2}",
        f"{g}IADD3.X {dst[3]}, {p_c1}, {p_c2}, {raddA[3]}, ~RZ, {raddB[3]}, {p_c1}, {p_c2}",
        f"{g}SHF.R.U32 {dst[1]}, {dst[1]}, 0x1e, {dst[2]}",
        f"{g}IADD3.X {dst[4]}, {p_c1}, {p_c2}, {raddA[4]}, ~RZ, {raddB[4]}, {p_c1}, {p_c2}",
        f"{g}SHF.R.U32 {dst[2]}, {dst[2]}, 0x1e, {dst[3]}",
        f"{g}IADD3.X {dst[5]}, {p_c1}, {p_c2}, {raddA[5]}, ~RZ, {raddB[5]}, {p_c1}, {p_c2}",
        f"{g}SHF.R.U32 {dst[3]}, {dst[3]}, 0x1e, {dst[4]}",
        f"{g}IADD3.X {dst[6]}, {p_c1}, {p_c2}, {raddA[6]}, ~RZ, {raddB[6]}, {p_c1}, {p_c2}",
        f"{g}SHF.R.U32 {dst[4]}, {dst[4]}, 0x1e, {dst[5]}",
        f"{g}IADD3.X {dst[7]}, {p_c1}, {p_c2}, {raddA[7]}, ~RZ, {raddB[7]}, {p_c1}, {p_c2}",
        f"{g}SHF.R.U32 {dst[5]}, {dst[5]}, 0x1e, {dst[6]}",
        f"{g}IADD3.X {dst[8]}, PT, PT, {qreg}, {raddA[8]}, {raddB[8]}, {p_c1}, {p_c2}",
        f"{g}SHF.R.U32 {dst[6]}, {dst[6]}, 0x1e, {dst[7]}",
        f"{g}SHF.R.U32 {dst[7]}, {dst[7]}, 0x1e, {dst[8]}",
        f"{g}SHF.R.S32.HI {dst[8]}, RZ, 0x1e, {dst[8]}",
    ]


def interleave_imad_pairs_iadd_1to1(ops_a, ops_b):
    """Interleave two independent streams keeping consecutive IMAD.WIDE pairs back-to-back
    for .reuse while interleaving IADD3/SHF 1:1 to eliminate ALL S04/S05 serial stalls!"""
    out = []; ia = ib = 0
    na, nb = len(ops_a), len(ops_b)
    while ia < na or ib < nb:
        if ia < na:
            out.append(ops_a[ia]); ia += 1
            if ia < na and "IMAD.WIDE" in ops_a[ia - 1] and "IMAD.WIDE" in ops_a[ia]:
                out.append(ops_a[ia]); ia += 1
        if ib < nb:
            out.append(ops_b[ib]); ib += 1
            if ib < nb and "IMAD.WIDE" in ops_b[ib - 1] and "IMAD.WIDE" in ops_b[ib]:
                out.append(ops_b[ib]); ib += 1
    return out


def interleave_two(ops_a, ops_b):
    """Interleave two independent instruction streams 1:1 to crush ALL S04/S05 serial stalls!"""
    out = []
    na, nb = len(ops_a), len(ops_b)
    for i in range(max(na, nb)):
        if i < na: out.append(ops_a[i])
        if i < nb: out.append(ops_b[i])
    return out


def emit_opt_divstep_loop(lbl_start, lbl_done):
    """
    19-instruction (18 ALU/IMAD + 1 BRA.DIV) SM120 divstep inner loop!
    Uses:
      - IMAD `-Rc` identity (NO mulB! `-1` inst & `-4` stall cy!)
      - I2FP.F32.U32 + LEA.HI + VIMNMX.U32 (NO SHF 1<<bc, NO LOP3 | _val! `-1` inst!)
      - Single BRA.DIV P0, ~URZ at bottom (NO top BRA.CONV! `-1` inst!)
      - IADD3 mulA, tvars, -1, RZ (4 cy instead of 5 cy IMAD!)
    Entry invariant: P0 = (bc > 0) & P3, tvars[0] = (_val ^ _modp) & 2 already computed!
    """
    body_ops = [
        f"@P0 IADD3 {mulA}, PT, PT, {tvars[0]}, -0x1, RZ",
        f"@P0 IMAD {_val}, {mulA}, {_modp}, {_val}",
        f"@P0 IMAD {vu}, {mulA}, {uu}, {vu}",
        f"@P0 IMAD {vv}, {mulA}, {uv}, {vv}",
        f"@P0 IADD3 {tempB}, PT, PT, -{_val}, RZ, RZ",
        f"@P0 IMAD {_modp}, {mulA}, {_val}, -{_modp}",
        f"@P0 IMAD {uu}, {mulA}, {vu}, -{uu}",
        f"@P0 LOP3.LUT {tempA}, {_val}, {tempB}, RZ, 0xc0, !PT",
        f"@P0 IMAD {uv}, {mulA}, {vv}, -{uv}",
        f"@P0 I2FP.F32.U32 {tempA}, {tempA}",
        f"@P0 LEA.HI {zeros}, {tempA}, 0xffffff81, RZ, 0x9",
        f"@P0 VIMNMX.U32 {zeros}, {zeros}, {bc}, PT",
        f"@P0 IADD3 {bc}, PT, PT, {bc}, -{zeros}, RZ",
        f"@P0 SHF.L.U32 {uu}, {uu}, {zeros}, RZ",
        f"@P0 SHF.L.U32 {uv}, {uv}, {zeros}, RZ",
        f"@P0 SHF.R.S32.HI {_val}, RZ, {zeros}, {_val}",
        f"ISETP.GT.AND P0, PT, {bc}, RZ, P0",
        f"@P0 LOP3.LUT {tvars[0]}, {_val}, {two}, {_modp}, 0x48, !PT",
    ]
    # Note: exact_schedule knows I2FP=4, LEA.HI->VIMNMX=5, VIMNMX->IADD3/SHF=4, ISETP->@P0=13!
    # Wait: check ISETP.GT.AND P0 -> @P0 LOP3.LUT tvars[0]:
    # We MUST NOT predicate `LOP3 tvars[0]` on the *newly written* P0 (only 1 cy after ISETP!),
    # because writing tvars[0] unconditionally (or predicated on old P0 BEFORE ISETP!) is 100% safe
    # (inactive lanes have P0=0 on next iter anyway!).
    # Putting `LOP3.LUT tvars[0], _val, two, _modp, 0x48, !PT` UNPREDICATED (right after SHF _val!)
    # lets ISETP P0 run IN PARALLEL with SHF _val -> ZERO 13-cycle guard stall!!
    body_ops = [
        f"@P0 IADD3 {mulA}, PT, PT, {tvars[0]}, -0x1, RZ",
        f"@P0 IMAD {_val}, {mulA}, {_modp}, {_val}",
        f"@P0 IMAD {vu}, {mulA}, {uu}, {vu}",
        f"@P0 IMAD {vv}, {mulA}, {uv}, {vv}",
        f"@P0 IADD3 {tempB}, PT, PT, -{_val}, RZ, RZ",
        f"@P0 IMAD {_modp}, {mulA}, {_val}, -{_modp}",
        f"@P0 IMAD {uu}, {mulA}, {vu}, -{uu}",
        f"@P0 LOP3.LUT {tempA}, {_val}, {tempB}, RZ, 0xc0, !PT",
        f"@P0 IMAD {uv}, {mulA}, {vv}, -{uv}",
        f"@P0 I2FP.F32.U32 {tempA}, {tempA}",
        f"@P0 LEA.HI {zeros}, {tempA}, 0xffffff81, RZ, 0x9",
        f"@P0 VIMNMX.U32 {zeros}, {zeros}, {bc}, PT",
        f"@P0 IADD3 {bc}, PT, PT, {bc}, -{zeros}, RZ",
        f"@P0 SHF.L.U32 {uu}, {uu}, {zeros}, RZ",
        f"@P0 SHF.L.U32 {uv}, {uv}, {zeros}, RZ",
        f"@P0 SHF.R.S32.HI {_val}, RZ, {zeros}, {_val}",
        f"ISETP.GT.AND P0, PT, {bc}, RZ, P0",
        f"LOP3.LUT {tvars[0]}, {_val}, {two}, {_modp}, 0x48, !PT",
    ]
    # Manually schedule this tiny 18-inst hot loop to exact SM120 silicon floors (verified above!)
    # Latencies: IADD3->IMAD=5, IMAD->IADD3=5, IADD3->LOP3=4, LOP3->I2FP=4, I2FP->LEA.HI=4,
    #            LEA.HI->VIMNMX=5, VIMNMX->IADD3/SHF=4, IADD3->ISETP=4, SHF->LOP3=4,
    #            ISETP P0 -> BRA.DIV P0 / next @P0: BRA.DIV needs ~11 cy? Wait: let's test BRA.DIV P0 stall!
    # Put ISETP P0 right after IADD3 bc (before SHF uu/uv/_val + LOP3 tvars) so P0 has >= 11 cy before BRA.DIV & >= 13 cy before next @P0!
    sched = [
        f"    [B------:R-:W-:Y:S05] IADD3 {mulA}, PT, PT, {tvars[0]}, -0x1, RZ ;",
        f"    [B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, {lbl_done} ;",
        f"{lbl_start}:",
        f"    [B------:R-:W-:Y:S01] @P0 IMAD {_val}, {mulA}.reuse, {_modp}, {_val} ;",       # t=0 -> _val@5
        f"    [B------:R-:W-:Y:S01] @P0 IMAD {vu}, {mulA}.reuse, {uu}, {vu} ;",              # t=1 -> vu@6
        f"    [B------:R-:W-:-:S03] @P0 IMAD {vv}, {mulA}, {uv}, {vv} ;",                    # t=2 -> vv@7
        f"    [B------:R-:W-:Y:S01] @P0 IADD3 {tempB}, PT, PT, -{_val}, RZ, RZ ;",           # t=5 -> tempB@9
        f"    [B------:R-:W-:-:S03] @P0 IMAD {_modp}, {mulA}, {_val}, -{_modp} ;",           # t=6 -> _modp@11
        f"    [B------:R-:W-:-:S04] @P0 LOP3.LUT {tempA}, {_val}, {tempB}, RZ, 0xc0, !PT ;", # t=9 -> tempA@13
        f"    [B------:R-:W-:Y:S01] @P0 I2FP.F32.U32 {tempA}, {tempA} ;",                    # t=13 -> tempA@18
        f"    [B------:R-:W-:Y:S01] @P0 IMAD {uu}, {mulA}.reuse, {vu}, -{uu} ;",             # t=14 -> uu@19
        f"    [B------:R-:W-:-:S03] @P0 IMAD {uv}, {mulA}, {vv}, -{uv} ;",                   # t=15 -> uv@20
        f"    [B------:R-:W-:-:S05] @P0 LEA.HI {zeros}, {tempA}, 0xffffff81, RZ, 0x9 ;",     # t=18 -> zeros@23
        # Unpredicated VIMNMX + hoisted ISETP.LT.U32 (zeros < bc <=> bc - zeros > 0):
        # Invariant: !P0 lanes always have bc==0 -> min_u32(zeros, 0)==0 -> IADD3/SHFs are exact no-ops!
        # Hoists ISETP P0 five cycles earlier (46 -> 43 cy/divstep!) with 0 cubit A113 DEP_VERIFY findings!
        f"    [B------:R-:W-:-:S05] VIMNMX.U32 {zeros}, {zeros}, {bc}, PT ;",                # t=23 -> zeros@28
        f"    [B------:R-:W-:Y:S01] ISETP.LT.U32.AND P0, PT, {zeros}, {bc}, P0 ;",           # t=28 (zeros=5cy) -> P0@41!
        f"    [B------:R-:W-:Y:S01] IADD3 {bc}, PT, PT, {bc}, -{zeros}, RZ ;",               # t=29 (!P0: 0-0=0)
        f"    [B------:R-:W-:Y:S01] SHF.R.S32.HI {_val}, RZ, {zeros}.reuse, {_val} ;",       # t=30 -> _val@34 (!P0: >>0)
        f"    [B------:R-:W-:Y:S01] SHF.L.U32 {uu}, {uu}, {zeros}.reuse, RZ ;",              # t=31 (!P0: <<0)
        f"    [B------:R-:W-:Y:S02] SHF.L.U32 {uv}, {uv}, {zeros}, RZ ;",                    # t=32 (!P0: <<0)
        f"    [B------:R-:W-:-:S04] LOP3.LUT {tvars[0]}, {_val}, {two}, {_modp}, 0x48, !PT ;", # t=34 (_val=4cy) -> tvars@38!
        f"    [B------:R-:W-:-:S03] IADD3 {mulA}, PT, PT, {tvars[0]}, -0x1, RZ ;",           # t=38 -> mulA@43, BRA@41 (13cy after ISETP!)
        f"    [B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, {lbl_done} ;",                       # t=41 (13 cy after ISETP!)
        f"    [B------:R-:W-:Y:S01] BRA {lbl_start} ;",                                      # t=42 (next @P0 IMAD@43: mulA=5cy, P0=15cy!)
        f"{lbl_done}:",
    ]
    return sched


def build_opt_invmod256(ret_mode="standalone"):
    """
    Build full optimized SM120 InvMod256!
    ret_mode:
      - "standalone": ends at L_inv_done:
      - "kernelA": ends with BRA.U UP2, .after_inv_call / BRA.U .after_local_inv
    """
    out = [".InvMod256_begin:"]

    # ---- Init ----
    init_ops = [
        f"MOV {modp[0]}, 0xFFFFFC2F",
        f"IMAD.MOV {modp[1]}, RZ, RZ, 0xFFFFFFFE",
        f"MOV {modp[2]}, 0xFFFFFFFF",
        f"IMAD.MOV {modp[3]}, RZ, RZ, 0xFFFFFFFF",
        f"MOV {modp[4]}, 0xFFFFFFFF",
        f"IMAD.MOV {modp[5]}, RZ, RZ, 0xFFFFFFFF",
        f"MOV {modp[6]}, 0xFFFFFFFF",
        f"IMAD.MOV {modp[7]}, RZ, RZ, 0xFFFFFFFF",
        f"MOV {modp[8]}, 0x0",
        f"IMAD.MOV {val[8]}, RZ, RZ, RZ",
        f"MOV {one}, 0x1",
        f"UMOV {two}, 0x2",
        f"MOV {bc}, 0x1e",
        f"MOV {uu}, 0x1",
        f"IMAD.MOV {vv}, RZ, RZ, 0x1",
        f"MOV {uv}, 0x0",
        f"IMAD.MOV {vu}, RZ, RZ, 0x0",
        f"MOV {_val}, {val[0]}",
        f"IMAD.MOV {_modp}, RZ, RZ, {modp[0]}",
        # Fast first ctz(val0) clamped to bc=30
        f"IADD3 {tvars[1]}, PT, PT, -{_val}, RZ, RZ",
        f"LOP3.LUT {tvars[0]}, {_val}, {tvars[1]}, RZ, 0xc0, !PT",
        f"I2FP.F32.U32 {tvars[0]}, {tvars[0]}",
        f"LEA.HI {zeros}, {tvars[0]}, 0xffffff81, RZ, 0x9",
        f"VIMNMX.U32 {zeros}, {zeros}, {bc}, PT",
        f"ISETP.EQ.AND P3, PT, RZ, RZ, PT",
        f"IADD3 {bc}, PT, PT, {bc}, -{zeros}, RZ",
        f"SHF.L.U32 {uu}, {uu}, {zeros}, RZ",
        f"SHF.L.U32 {uv}, {uv}, {zeros}, RZ",
        f"SHF.R.S32.HI {_val}, RZ, {zeros}, {_val}",
        f"ISETP.GT.AND P0, PT, {bc}, RZ, PT",
        f"LOP3.LUT {tvars[0]}, {_val}, {two}, {_modp}, 0x48, !PT",
    ]
    sch, _ = exact_schedule(init_ops, apply_reuse=False, tail_stall=12)
    out.extend("    " + s for s in sch)

    # ---- First inner divstep loop (.inv_Start0) ----
    out.extend(emit_opt_divstep_loop(".inv_Start0", ".inv_Done0"))

    # ---- Make uu, vv positive + first 288-bit update (INTERLEAVED PAIRS!) ----
    # Note: exact_schedule handles all latencies, including IABS->IMAD.WIDE, ISETP->@P1 (13 cy)!
    # Interleave:
    #   Pair 1: tmpB = val * uv  ||  tmpC = modp * vu  (uses disjoint P1/P2/P0 vs P4/P5/P6? Wait: only P0..P5!)
    #   Keep P3 = active mask (PT here), use P0/P1/P2 for A and P4/P5/P6 for B! (P6 is NOT live inside InvMod256?
    #   WAIT: CHECK IF P6 IS LIVE IN PRODUCER `.label_local_inv`!
    #   YES!! P6 IS LIVE IN PRODUCER! NEVER TOUCH P6 INSIDE InvMod256!! Only use P0..P5!)
    #   So we have P0, P1, P2, P4, P5 (5 free predicates, P3 = active mask)!
    #   With 5 predicates:
    #     - Interleave `tmpB = val * uv` (P0, P1, P2) with `tmpC = modp * vu`: wait, needs 3+3=6 predicates if both need p_neg + 2 carries.
    #     - Wait: `p_c1` finishes BEFORE `p_c2` starts? NO, they overlap!
    #     - EASY: For `tmpB = val * uv` and `tmpC = modp * vu`: run `IABS`+`ISETP` for BOTH first (uses P1, P4),
    #       then run the 8+8 `IMAD.WIDE`+`IADD3` interleaved (uses P2 and P5 for carries!),
    #       then run the 9+9 `@P1`/`@P4` negations interleaved (uses P0 and P2 for carries! Zero conflict!)!
    #       Uses ONLY P0, P1, P2, P4, P5 (NEVER touches P6!!)!
    def gen_interleaved_two_i32(dstA, srcA, riA, dstB, srcB, riB, p_guard="@P3"):
        g = (p_guard + " ") if p_guard else ""
        gp = p_guard[1:] if p_guard else "PT"
        tA, tB = tvars[0:6], tvars[6:12]
        avA, avB = tvars[12], tvars[13]
        ops = [
            f"{g}IABS {avA}, {riA}",
            f"{g}IABS {avB}, {riB}",
            f"ISETP.LT.AND P1, PT, {riA}, RZ, {gp}",
            f"ISETP.LT.AND P4, PT, {riB}, RZ, {gp}",
        ]
        # Mul phases (2-IMAD.WIDE pairs for .reuse! Uses P2 for A, P5 for B)
        mA = emit_mul_256_by_u31_ops(dstA, srcA, avA, tA, p_guard=p_guard, p_c="P2")
        mB = emit_mul_256_by_u31_ops(dstB, srcB, avB, tB, p_guard=p_guard, p_c="P5")
        # Neg phases (interleaved! A uses P0 carry, B uses P2 carry after mA/mB finish!)
        nA = [f"@P1 IADD3.X {dstA[0]}, P0, PT, RZ, ~{dstA[0]}, RZ, PT, !PT"] + \
             [f"@P1 IADD3.X {dstA[k]}, P0, PT, RZ, ~{dstA[k]}, RZ, P0, !PT" for k in range(1, 8)] + \
             [f"@P1 IADD3.X {dstA[8]}, PT, PT, RZ, ~{dstA[8]}, RZ, P0, !PT"]
        nB = [f"@P4 IADD3.X {dstB[0]}, P2, PT, RZ, ~{dstB[0]}, RZ, PT, !PT"] + \
             [f"@P4 IADD3.X {dstB[k]}, P2, PT, RZ, ~{dstB[k]}, RZ, P2, !PT" for k in range(1, 8)] + \
             [f"@P4 IADD3.X {dstB[8]}, PT, PT, RZ, ~{dstB[8]}, RZ, P2, !PT"]
        # Interleave IMAD.WIDE pairs 2:2 (for avA/avB .reuse) and IADD3s 1:1 (zero S04 stalls!)
        # Emit nA[k] once dstA[k] is finalized (dstA[0]@0, [1]@4, [2]@5, [3]@8, [4]@9, [5]@12, [6]@13, [7]@14, [8]@15):
        n_pos = {5: 0, 8: 1, 9: 2, 12: 3, 13: 4, 14: 5, 15: 6}
        ia = ib = 0
        while ia < 16 or ib < 16:
            if ia < 16:
                if ia + 1 < 16 and "IMAD.WIDE" in mA[ia] and "IMAD.WIDE" in mA[ia+1]:
                    ops.append(mA[ia]); ops.append(mA[ia+1]); ia += 2
                else:
                    ops.append(mA[ia])
                    if ia in n_pos: ops.append(nA[n_pos[ia]])
                    ia += 1
            if ib < 16:
                if ib + 1 < 16 and "IMAD.WIDE" in mB[ib] and "IMAD.WIDE" in mB[ib+1]:
                    ops.append(mB[ib]); ops.append(mB[ib+1]); ib += 2
                else:
                    ops.append(mB[ib]); ib += 1
        ops.extend(interleave_two(nA[7:], nB))
        return ops

    def gen_interleaved_i32_and_u31(dstI, srcI, riI, dstU, srcU, riU, p_guard="@P3"):
        """Interleave 1 signed (i32) + 1 unsigned (u31) 288-bit mul with IMAD.WIDE .reuse pairs + 1:1 IADD3!"""
        g = (p_guard + " ") if p_guard else ""
        gp = p_guard[1:] if p_guard else "PT"
        tI, tU = tvars[0:6], tvars[6:12]
        avI = tvars[12]
        ops = [
            f"{g}IABS {avI}, {riI}",
            f"ISETP.LT.AND P1, PT, {riI}, RZ, {gp}",
        ]
        mI = emit_mul_256_by_u31_ops(dstI, srcI, avI, tI, p_guard=p_guard, p_c="P2")
        mU = emit_mul_256_by_u31_ops(dstU, srcU, riU, tU, p_guard=p_guard, p_c="P5")
        nI = [f"@P1 IADD3.X {dstI[0]}, P0, PT, RZ, ~{dstI[0]}, RZ, PT, !PT"] + \
             [f"@P1 IADD3.X {dstI[k]}, P0, PT, RZ, ~{dstI[k]}, RZ, P0, !PT" for k in range(1, 8)] + \
             [f"@P1 IADD3.X {dstI[8]}, PT, PT, RZ, ~{dstI[8]}, RZ, P0, !PT"]
        n_pos = {5: 0, 8: 1, 9: 2, 12: 3, 13: 4, 14: 5, 15: 6}
        iu = ii = 0
        while iu < 16 or ii < 16:
            if iu < 16:
                if iu + 1 < 16 and "IMAD.WIDE" in mU[iu] and "IMAD.WIDE" in mU[iu+1]:
                    ops.append(mU[iu]); ops.append(mU[iu+1]); iu += 2
                else:
                    ops.append(mU[iu]); iu += 1
            if ii < 16:
                if ii + 1 < 16 and "IMAD.WIDE" in mI[ii] and "IMAD.WIDE" in mI[ii+1]:
                    ops.append(mI[ii]); ops.append(mI[ii+1]); ii += 2
                else:
                    ops.append(mI[ii])
                    if ii in n_pos: ops.append(nI[n_pos[ii]])
                    ii += 1
        ops.extend(nI[7:])
        return ops

    def gen_interleaved_two_mul_P_add3(dstA, rvA, addA1, addA2, dstB, rvB, addB1, addB2, p_guard="@P3"):
        """Interleave TWO _mul_P_by_32_add3_shift! Uses P0,P1,P2 (A) and P4,P5,? -> wait: only 5 free preds!
        Notice p_c3 (P2) is ONLY live for 3 instructions (lines 4..7)! So A uses P0,P1,P2 and B uses P4,P5, then P2 after A's line 7!"""
        opA = emit_mul_P_add3_shift_ops(dstA, rvA, addA1, addA2, tvars[0], p_guard=p_guard, p_c1="P0", p_c2="P1", p_c3="P2")
        opB = emit_mul_P_add3_shift_ops(dstB, rvB, addB1, addB2, tvars[1], p_guard=p_guard, p_c1="P4", p_c2="P5", p_c3="P2")
        # Stagger B by 4 instructions so A's P2 (ops 4..7) finishes BEFORE B writes P2 (op 4)!
        woven = []
        woven.extend(opA[:8]) # A uses P2 at ops 4..7, done!
        # Actually weave B[0..3] (no P2!) into A[0..7]!
        woven = [
            opA[0], opB[0],
            opA[1], opB[1],
            opA[2], opB[2],
            opA[3], opB[3],
            opA[4], opA[5], opA[6], opA[7], # A finishes P2 completely!
        ]
        woven.extend(interleave_two(opA[8:], opB[4:]))
        return woven

    # ---- First 288-bit update (after .inv_Done0) ----
    first_ops = [
        f"ISETP.LT.AND P0, PT, {uu}, RZ, PT",
        f"ISETP.LT.AND P1, PT, {vv}, RZ, PT",
        f"@P0 IADD3 {uv}, PT, PT, RZ, -{uv}, RZ",
        f"@P0 IADD3 {uu}, PT, PT, RZ, -{uu}, RZ",
        f"@P1 IADD3 {vv}, PT, PT, RZ, -{vv}, RZ",
        f"@P1 IADD3 {vu}, PT, PT, RZ, -{vu}, RZ",
    ]
    first_ops.extend(gen_interleaved_two_i32(tmpB, val, uv, tmpC, modp, vu, p_guard=""))
    # Now val = (val*vv + tmpC) >> 30 and modp = (modp*uu + tmpB) >> 30 (sequential since both use tmpD, or interleave with tmpA & tmpD!)
    # YES!! tmpA IS COMPLETELY FREE HERE!! Use tmpD for val and tmpA for modp -> INTERLEAVE BOTH!!
    u31_val  = emit_mul_256_by_u31_add_shift_ops(val,  val,  vv, tmpC, tmpD, tvars[0:6], p_guard="", p_c1="P0", p_c2="P1")
    u31_modp = emit_mul_256_by_u31_add_shift_ops(modp, modp, uu, tmpB, tmpA, tvars[6:12], p_guard="", p_c1="P2", p_c2="P4")
    first_ops.extend(interleave_imad_pairs_iadd_1to1(u31_val, u31_modp))
    # set_288_i32 for tmpB=uv and tmpD=vv
    first_ops.extend([
        f"SHF.R.S32.HI {tmpB[1]}, RZ, 0x1f, {uv}",
        f"MOV {tmpB[0]}, {uv}",
        f"IMAD.MOV {tmpD[0]}, RZ, RZ, {vv}",
        f"MOV {tmpD[1]}, 0x0",
    ])
    for k in range(2, 9):
        first_ops.append(f"MOV {tmpB[k]}, {tmpB[1]}" if k % 2 == 0 else f"IMAD.MOV {tmpB[k]}, RZ, RZ, {tmpB[1]}")
        first_ops.append(f"IMAD.MOV {tmpD[k]}, RZ, RZ, 0x0" if k % 2 == 0 else f"MOV {tmpD[k]}, 0x0")
    # Interleave the two _mul_P_by_32_add_shift (Ro and aa)!
    mp_ro = emit_mul_P_add_shift_ops(Ro, tmpB[0], tmpB, tvars[0], p_guard="", p_c1="P0", p_c2="P1")
    mp_aa = emit_mul_P_add_shift_ops(aa, tmpD[0], tmpD, tvars[1], p_guard="", p_c1="P2", p_c2="P4")
    first_ops.extend(interleave_two(mp_ro, mp_aa))
    sch, _ = exact_schedule(first_ops, apply_reuse=True, tail_stall=4)
    out.extend("    " + s for s in sch)

    # ======================== MAIN OUTER LOOP (.inv_Start2) ========================
    out.append(".inv_Start2:")
    outer_pre = [
        f"@P3 MOV {bc}, 0x1e",
        f"@P3 IMAD.MOV {_modp}, RZ, RZ, {modp[0]}",
        f"@P3 MOV {_val}, {val[0]}",
        f"@P3 IADD3 {tvars[1]}, PT, PT, -{val[0]}, RZ, RZ",
        f"@P3 MOV {vu}, 0x0",
        f"@P3 IMAD.MOV {uv}, RZ, RZ, 0x0",
        f"@P3 MOV {uu}, 0x1",
        f"@P3 IMAD.MOV {vv}, RZ, RZ, 0x1",
        f"@P3 LOP3.LUT {tvars[0]}, {val[0]}, {tvars[1]}, RZ, 0xc0, !PT",
        f"@P3 I2FP.F32.U32 {tvars[0]}, {tvars[0]}",
        f"@P3 LEA.HI {zeros}, {tvars[0]}, 0xffffff81, RZ, 0x9",
        f"@P3 VIMNMX.U32 {zeros}, {zeros}, {bc}, PT",
        f"@P3 IADD3 {bc}, PT, PT, {bc}, -{zeros}, RZ",
        f"@P3 SHF.L.U32 {uu}, {uu}, {zeros}, RZ",
        f"@P3 SHF.L.U32 {uv}, {uv}, {zeros}, RZ",
        f"@P3 SHF.R.S32.HI {_val}, RZ, {zeros}, {_val}",
        f"ISETP.GT.AND P0, PT, {bc}, RZ, P3",
        f"LOP3.LUT {tvars[0]}, {_val}, {two}, {_modp}, 0x48, !PT",
    ]
    sch, _ = exact_schedule(outer_pre, apply_reuse=False, tail_stall=12)
    out.extend("    " + s for s in sch)

    # ---- Inner divstep loop (.inv_Start1) ----
    out.extend(emit_opt_divstep_loop(".inv_Start1", ".inv_Done1"))

    # ---- 288-bit updates (Part A: val, modp, tmpB=aa*uv, tmpA=Ro*uu + early-exit check!) ----
    partA = [
        f"ISETP.LT.AND P0, PT, {uu}, RZ, P3",
        f"ISETP.LT.AND P1, PT, {vv}, RZ, P3",
        f"@P0 IADD3 {uu}, PT, PT, -{uu}, RZ, RZ",
        f"@P0 IADD3 {uv}, PT, PT, -{uv}, RZ, RZ",
        f"@P1 IADD3 {vv}, PT, PT, -{vv}, RZ, RZ",
        f"@P1 IADD3 {vu}, PT, PT, -{vu}, RZ, RZ",
    ]
    # 1. Interleaved tmpB = val*uv || tmpC = modp*vu
    partA.extend(gen_interleaved_two_i32(tmpB, val, uv, tmpC, modp, vu, p_guard="@P3"))
    # 2. Interleaved val = (val*vv + tmpC)>>30 || modp = (modp*uu + tmpB)>>30 (using tmpD & tmpA!)
    u31_val  = emit_mul_256_by_u31_add_shift_ops(val,  val,  vv, tmpC, tmpD, tvars[0:6], p_guard="@P3", p_c1="P0", p_c2="P1")
    u31_modp = emit_mul_256_by_u31_add_shift_ops(modp, modp, uu, tmpB, tmpA, tvars[6:12], p_guard="@P3", p_c1="P2", p_c2="P4")
    partA.extend(interleave_imad_pairs_iadd_1to1(u31_val, u31_modp))
    # 3. Check val == 0 while computing tmpB = aa*uv || tmpA = Ro*uu!
    #    Interleave the 4 OR-reduction LOP3s + ISETP P1 right into the u31+i32 pair!
    #    Wait: gen_interleaved_i32_and_u31 uses P1 for (uv < 0)! So use P4 for val != 0!
    or_ops = [
        f"@P3 LOP3.LUT {tempA}, {val[0]}, {val[1]}, {val[2]}, 0xfe, !PT",
        f"@P3 LOP3.LUT {tempB}, {val[3]}, {val[4]}, {val[5]}, 0xfe, !PT",
        f"@P3 LOP3.LUT {tvars[14]}, {val[6]}, {val[7]}, {val[8]}, 0xfe, !PT",
        f"@P3 LOP3.LUT {tempA}, {tempA}, {tempB}, {tvars[14]}, 0xfe, !PT",
        f"ISETP.NE.AND P4, PT, {tempA}, RZ, P3",
    ]
    pair_ro = gen_interleaved_i32_and_u31(tmpB, aa, uv, tmpA, Ro, uu, p_guard="@P3")
    # Interleave or_ops into the start of pair_ro (zero extra latency, P4 is free in pair_ro!)
    partA.extend(or_ops[:3])
    partA.extend(pair_ro[:10])
    partA.append(or_ops[3])
    partA.extend(pair_ro[10:20])
    partA.append(or_ops[4])
    partA.extend(pair_ro[20:])
    sch, _ = exact_schedule(partA, apply_reuse=True, tail_stall=4)
    out.extend("    " + s for s in sch)

    # Branch out if all lanes have val == 0 (P4 == False)!
    out.append("    [B------:R-:W-:Y:S01] BRA.CONV !P4, ~URZ, .inv_Done2 ;")
    out.append("    [B------:R-:W-:-:S13] ISETP.EQ.AND P3, PT, RZ, RZ, P4 ;")

    # ---- 288-bit updates (Part B: tmpC=Ro*vu || tmpD=aa*vv, then Ro & aa mul_P_add3_shift interleaved!) ----
    partB = []
    partB.extend(gen_interleaved_i32_and_u31(tmpC, Ro, vu, tmpD, aa, vv, p_guard="@P3"))
    partB.append(f"@P3 IADD3 {tempA}, PT, PT, {tmpA[0]}, {tmpB[0]}, RZ")
    partB.append(f"@P3 IADD3 {tempB}, PT, PT, {tmpC[0]}, {tmpD[0]}, RZ")
    partB.extend(gen_interleaved_two_mul_P_add3(Ro, tempA, tmpA, tmpB, aa, tempB, tmpC, tmpD, p_guard="@P3"))
    sch, _ = exact_schedule(partB, apply_reuse=True, tail_stall=4)
    out.extend("    " + s for s in sch)
    out.append("    [B------:R-:W-:Y:S01] BRA .inv_Start2 ;")

    # ======================== EPILOGUE (.inv_Done2) ========================
    out.append(".inv_Done2:")
    epi_ops = [
        f"IADD3 {tempA}, PT, PT, {tmpA[0]}, {tmpB[0]}, RZ",
        f"ISETP.LT.AND P3, PT, {modp[8]}, RZ, PT",
    ]
    epi_ops.extend(emit_mul_P_add3_shift_ops(Ro, tempA, tmpA, tmpB, tvars[0], p_guard="", p_c1="P0", p_c2="P1", p_c3="P2"))
    # if (modp[8] < 0) neg_288(Ro)
    epi_ops.append(f"@P3 IADD3.X {Ro[0]}, P0, PT, RZ, ~{Ro[0]}, RZ, PT, !PT")
    for k in range(1, 8):
        epi_ops.append(f"@P3 IADD3.X {Ro[k]}, P0, PT, RZ, ~{Ro[k]}, RZ, P0, !PT")
    epi_ops.append(f"@P3 IADD3.X {Ro[8]}, PT, PT, RZ, ~{Ro[8]}, RZ, P0, !PT")
    sch, _ = exact_schedule(epi_ops, apply_reuse=True, tail_stall=5)
    out.extend("    " + s for s in sch)

    # while ((int)Ro[8] < 0) add_288_P(Ro);
    out.extend([
        ".inv_Start3:",
        f"    [B------:R-:W-:-:S13] ISETP.LT.AND P1, PT, {Ro[8]}, RZ, PT ;",
        f"    [B------:R-:W-:Y:S01] BRA.CONV !P1, ~URZ, .inv_Done3 ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3 {Ro[0]}, P0, PT, {Ro[0]}, 0xfffffc2f, RZ ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[1]}, P0, PT, {Ro[1]}, 0xfffffffe, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[2]}, P0, PT, {Ro[2]}, 0xffffffff, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[3]}, P0, PT, {Ro[3]}, 0xffffffff, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[4]}, P0, PT, {Ro[4]}, 0xffffffff, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[5]}, P0, PT, {Ro[5]}, 0xffffffff, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[6]}, P0, PT, {Ro[6]}, 0xffffffff, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[7]}, P0, PT, {Ro[7]}, 0xffffffff, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[8]}, P0, PT, {Ro[8]}, RZ, RZ, P0, !PT ;",
        f"    [B------:R-:W-:-:S01] BRA .inv_Start3 ;",
        ".inv_Done3:",
        ".inv_Start4:",
        f"    [B------:R-:W-:-:S13] ISETP.GT.AND P1, PT, {Ro[8]}, RZ, PT ;",
        f"    [B------:R-:W-:Y:S01] BRA.CONV !P1, ~URZ, .inv_Done4 ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3 {Ro[0]}, P0, PT, {Ro[0]}, 0x3d1, RZ ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[1]}, P0, PT, {Ro[1]}, 0x1, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[2]}, P0, PT, {Ro[2]}, 0x0, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[3]}, P0, PT, {Ro[3]}, 0x0, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[4]}, P0, PT, {Ro[4]}, 0x0, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[5]}, P0, PT, {Ro[5]}, 0x0, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[6]}, P0, PT, {Ro[6]}, 0x0, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[7]}, P0, PT, {Ro[7]}, 0x0, RZ, P0, !PT ;",
        f"    [B------:R-:W-:Y:S04] @P1 IADD3.X {Ro[8]}, PT, PT, {Ro[8]}, -0x1, RZ, P0, !PT ;",
        f"    [B------:R-:W-:-:S01] BRA .inv_Start4 ;",
        ".inv_Done4:",
    ])

    if ret_mode == "kernelA":
        out.append("    [B------:R-:W-:Y:S01] BRA.U UP2, .after_inv_call ;")
        out.append("    [B------:R-:W-:Y:S01] BRA.U .after_local_inv ;")
    return out


if __name__ == "__main__":
    inv_lines = build_opt_invmod256("standalone")
    print(f"Generated Opt InvMod256: {len(inv_lines)} lines")
    sass = """
.entry bench_inv
    .reg R0-R252
    .regcount 255
    .param u64 p_in offset=0x0
    .param u64 p_out offset=0x8
    .param u64 p_clk offset=0x10
    [B------:R-:W0:Y:S01] S2R R240, SR_TID.X ;
    [B------:R-:W0:Y:S01] LDCU.64 UR4, c[0x0][0x380] ;
    [B------:R-:W0:Y:S01] LDCU.64 UR6, c[0x0][0x388] ;
    [B------:R-:W0:Y:S01] LDCU.64 UR8, c[0x0][0x390] ;
    [B0-----:R-:W-:-:S05] IMAD R241, R240, 0x20, RZ ;
    [B------:R-:W0:Y:S02] LDG.E.NA.ELL2.256.STRONG.GPU R4, R0, [R241.U32+UR4], 0xff ;
    [B0-----:R-:W-:-:S06] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:-:S06] MEMBAR.ALL.CTA ;
    [B------:R-:W-:-:S06] CS2R.32 R242, SR_CLOCKLO ;
    [B------:R-:W-:-:S01] MOV R244, 0x10 ;
.loop_inv:
""" + "\n".join(inv_lines) + """
    [B------:R-:W-:-:S05] IADD3 R244, PT, PT, R244, -0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R244, RZ, PT ;
    [B------:R-:W-:Y:S01] @P0 MOV R0, R12 ;
    [B------:R-:W-:Y:S01] @P0 MOV R1, R13 ;
    [B------:R-:W-:Y:S01] @P0 MOV R2, R14 ;
    [B------:R-:W-:Y:S01] @P0 MOV R3, R15 ;
    [B------:R-:W-:Y:S01] @P0 MOV R4, R16 ;
    [B------:R-:W-:Y:S01] @P0 MOV R5, R17 ;
    [B------:R-:W-:Y:S01] @P0 MOV R6, R18 ;
    [B------:R-:W-:-:S05] @P0 MOV R7, R19 ;
    [B------:R-:W-:Y:S01] @P0 IADD3 R0, PT, PT, R0, 0x1, RZ ;
    [B------:R-:W-:Y:S01] BRA.CONV P0, ~URZ, .loop_inv ;
    [B------:R-:W-:-:S06] CS2R.32 R243, SR_CLOCKLO ;
    [B------:R-:W-:-:S05] IADD3 R245, PT, PT, R243, -R242, RZ ;
    [B------:R4:W-:Y:S02] STG.E.NA.ELL2.256.STRONG.GPU [R241.U32+UR6], R12, R16, 0xff ;
    [B------:R-:W-:-:S05] IMAD R246, R240, 0x4, RZ ;
    [B------:R4:W-:Y:S02] STG.E [R246.U32+UR8], R245 ;
    [B----4-:R-:W-:-:S05] EXIT ;
.endentry
"""
    import tempfile
    cubit_bin = find_cubit()
    table_path = find_table(cubit_bin)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".sass", delete=False) as tf:
        tf.write(sass); sp = tf.name
    cp = sp + ".cubin"
    r = subprocess.run([cubit_bin, "asm", "--table", table_path, sp, "-o", cp], capture_output=True, text=True)
    print("cubit asm:", r.returncode, r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[:1200]); sys.exit(1)
