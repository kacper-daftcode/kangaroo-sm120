#!/usr/bin/env python3
"""
100% Register-Resident w=12 (BS_inv=384, .regcount 168, ZERO LDS!) K=1 Dedicated KernelInv for RTX 5090!
Key features:
  1. Keeps ALL 6 persistent 256-bit operands (V0..V3, P01, P23) in 4-aligned R116..R163 <= R165 (.regcount 168)!
     -> ZERO LDS, ZERO L2 reloads, 12 warps/InvSM occupancy!
  2. Exact SM-balanced AND SMSP-balanced global warp cap:
       slot = warp_in_cta * n_inv_sms + ctaid
       if slot >= total_active_warps: EXIT
     Examples for GS=24 (~41.5 batches/half-iter):
       - inv=4 (166 prodSMs), N=42 -> (11,11,10,10) warps/InvSM (2.625 warps/SMSP!)
       - inv=5 (165 prodSMs), N=42 -> (9,9,8,8,8)   warps/InvSM (2.10  warps/SMSP!)
       - inv=6 (164 prodSMs), N=42 -> (7,7,7,7,7,7) warps/InvSM (1.75  warps/SMSP!)
  3. Zero-convoy LDG.E.STRONG.GPU stop polling + optional NANOSLEEP + early InvOut0/1 STG + MEMBAR.ALL.GPU!
  4. Upgraded opt_inv (60 .reuse hits + Class-S SGXT.U32) + generalized .reuse exact_schedule!
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opt_inv import build_opt_invmod256
from twostream_blocks import gen_2way_mulmod, gen_single_mulmod_v4

from toolchain import DIST_DIR, assemble_cubin

R = lambda base, n=8: [f"R{base+i}" for i in range(n)]

# Working registers (R0..R110, shared with opt_inv)
A1      = R(0, 8)     # R0..R7   (opt_inv input val[0..7]!)
Ro1     = R(12, 8)    # R12..R19 (opt_inv output Ro[0..7]!)
B1      = R(20, 8)    # R20..R27
A2      = R(28, 8)    # R28..R35
B2      = R(36, 8)    # R36..R43
Ro2     = R(44, 8)    # R44..R51
Rt1     = R(52, 24)   # R52..R75
Rt2     = R(76, 24)   # R76..R99
Tmp8    = R(100, 8)   # R100..R107
# R108..R110 used by opt_inv (zeros, bc, mulA) -> safe scratch OUTSIDE opt_inv!
qOfs    = "R108"
qEpoch  = "R109"
qVal    = "R110"

# Persistent control regs across opt_inv (R111..R115 — untouched by opt_inv!)
InvLaneID = "R111"
TmpOne    = "R112"
cid0      = "R113"
cOfs0     = "R114"
TmpS      = "R115"

# 100% Register-Resident 4-aligned Storage across opt_inv (R116..R163 <= R165 -> .regcount 168!)
V0      = R(116, 8)   # R116..R123 (4-aligned!)
V1      = R(124, 8)   # R124..R131 (4-aligned!)
V2      = R(132, 8)   # R132..R139 (4-aligned!)
V3      = R(140, 8)   # R140..R147 (4-aligned!)
P01     = R(148, 8)   # R148..R155
P23     = R(156, 8)   # R156..R163

CPolicy   = "UR0"
InvBase   = "UR20"
uStopThr  = "UR22"


def build_w12_k1_inv(n_inv_sms=5, total_active_warps=42, max_warps=4096, wait_sleep=0, regcount=168):
    assert max_warps in (2048, 4096)
    if max_warps == 4096:
        OFF_QUEUE      = 0x4400
        OFF_MBOX_OUT   = OFF_QUEUE + 4 * 32768
        OFF_MBOX_IN    = OFF_MBOX_OUT + max_warps * 128
        OFF_READY_FLAG = OFF_MBOX_IN  + max_warps * 128
    else:
        OFF_QUEUE      = 0x2400
        OFF_MBOX_OUT   = OFF_QUEUE + 4 * 32768
        OFF_MBOX_IN    = OFF_MBOX_OUT + max_warps * 128
        OFF_READY_FLAG = OFF_MBOX_IN  + max_warps * 128

    cold = []
    lines = []
    emit = lines.append

    emit(".entry KernelInv")
    emit("    .reg R0-R163")
    emit(f"    .regcount {regcount}")
    emit("    .param b8[192] p0 offset=0x0")

    # ---- Prologue ----
    emit(f"    [B------:R-:W0:Y:S01] S2R {TmpS}, SR_TID.X ;")
    emit(f"    [B------:R-:W0:Y:S01] S2R {qOfs}, SR_CTAID.X ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV UR63, 0x0 ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {CPolicy}, c[0x0][0x358] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {InvBase}, c[0x0][0x3c0] ;")
    emit(f"    [B------:R-:W0:Y:S02] LDCU {uStopThr}, c[0x0][0x3d0] ;")
    emit(f"    [B0-----:R-:W-:-:S05] SGXT.U32 {InvLaneID}, {TmpS}, 0x5 ;")
    emit(f"    [B------:R-:W-:-:S05] SHF.R.U32.HI {qEpoch}, RZ, 0x5, {TmpS} ;")
    # Exact SM- & SMSP-balanced global warp slot: slot = warp_in_cta * n_inv_sms + ctaid
    if total_active_warps > 0:
        emit(f"    [B------:R-:W-:-:S05] IMAD {qEpoch}, {qEpoch}, {hex(n_inv_sms)}, {qOfs} ;")
        emit(f"    [B------:R-:W-:-:S13] ISETP.GE.AND P5, PT, {qEpoch}, {hex(total_active_warps)}, PT ;")
        emit(f"    [B------:R-:W-:Y:S01] @P5 EXIT ;")
    emit(f"    [B------:R-:W-:-:S05] MOV {TmpOne}, 0x1 ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P6, PT, {InvLaneID}, RZ, PT ;")

    # ======================== MAIN LOOP ========================
    emit(".inv_main_loop:")
    emit(f"    [B------:R-:W0:Y:S02] @P6 ATOMG.E.ADD.EL.STRONG.GPU PT, {qOfs}, [RZ.U32+{InvBase}], {TmpOne} ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P0, PT, RZ, RZ, PT ;")
    emit(f"    [B0-----:R-:W0:Y:S03] SHFL.IDX PT, {qOfs}, {qOfs}, RZ, 0x1f ;")
    emit(f"    [B0-----:R-:W-:-:S05] SHF.R.U32.HI {qEpoch}, RZ, 0xa, {qOfs} ;")
    emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {qOfs}, {qOfs}, 0xa ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {qOfs}, {qOfs}, {hex(4*32)}, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {qOfs}, {InvLaneID}, 0x4, {qOfs} ;")
    emit(".wait32_b0:")
    emit(f"    [B------:R-:W0:Y:S02] @P0 LDG.E.EL.STRONG.GPU {qVal}, [{qOfs}.U32+{InvBase}+{hex(OFF_QUEUE)}] ;")
    emit(f"    [B0-----:R-:W-:-:S05] SHF.R.U32.HI {TmpS}, RZ, 0xc, {qVal} ;")
    emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {cid0}, {qVal}, 0xc ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.NE.AND P1, PT, {cid0}, RZ, PT ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P1, PT, {TmpS}, {qEpoch}, P1 ;")
    emit(f"    [B------:R-:W-:-:S13] PLOP3.LUT P0, PT, P0, P1, PT, 0x20, 0x0 ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, .wait32_done_b0 ;")
    emit(f"    [B------:R-:W0:Y:S02] @P6 LDG.E.STRONG.GPU {TmpS}, [RZ.U32+{InvBase}+0x100] ;")
    emit(f"    [B0-----:R-:W0:Y:S03] SHFL.IDX PT, {TmpS}, {TmpS}, RZ, 0x1f ;")
    emit(f"    [B0-----:R-:W-:-:S13] ISETP.GT.AND P1, PT, {TmpS}, {uStopThr}, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.CONV P1, ~URZ, .inv_end ;")
    if wait_sleep > 0:
        emit(f"    [B------:R-:W-:Y:S01] NANOSLEEP {hex(wait_sleep)} ;")
    emit(f"    [B------:R-:W-:-:S01] BRA.U .wait32_b0 ;")
    emit(".wait32_done_b0:")
    emit(f"    [B------:R-:W-:-:S05] IADD3 {cid0}, PT, PT, {cid0}, -0x1, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {cOfs0}, {cid0}, {hex(4*32)}, RZ ;")

    # Load V0..V3 directly into persistent R116..R147!
    emit(f"    [B------:R-:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V0[4]}, {V0[0]}, [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x00)}], 0xff ;")
    emit(f"    [B------:R-:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V1[4]}, {V1[0]}, [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x20)}], 0xff ;")
    emit(f"    [B------:R-:W1:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V2[4]}, {V2[0]}, [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x40)}], 0xff ;")
    emit(f"    [B------:R-:W2:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V3[4]}, {V3[0]}, [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x60)}], 0xff ;")

    # P01 = V0*V1, P23 = V2*V3 -> directly into R148..R163!
    lines.extend("    " + s for s in gen_2way_mulmod(
        V0, V1, P01, Rt1, V2, V3, P23, Rt2, "fwd0", cold, first_wait="B012---"
    ))
    # A1 (R0..R7) = P01 * P23
    lines.extend("    " + s for s in gen_single_mulmod_v4(P01, P23, A1, Rt1, "comb0", cold))

    # opt_inv: R0..R7 -> R12..R19 (Ro1)
    lines.extend(build_opt_invmod256("standalone"))
    emit(f"    [B------:R-:W-:-:S05] ISETP.EQ.AND P6, PT, {InvLaneID}, RZ, PT ;")

    # Expand 100% from registers + early STG InvOut0/1 + MEMBAR.ALL.GPU + signal!
    lines.extend("    " + s for s in gen_2way_mulmod(
        Ro1, P23, B1, Rt1, Ro1, P01, B2, Rt2, "ex_p", cold
    ))
    lines.extend("    " + s for s in gen_2way_mulmod(
        B1, V1, A2, Rt1, B1, V0, Ro2, Rt2, "ex_01", cold, first_wait="B----4-"
    ))
    emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_IN+0x00)}], {A2[0]}, {A2[4]}, 0xff ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_IN+0x20)}], {Ro2[0]}, {Ro2[4]}, 0xff ;")
    lines.extend("    " + s for s in gen_2way_mulmod(
        B2, V3, Tmp8, Rt1, B2, V2, A1, Rt2, "ex_23", cold,
        post_plop_lines=[f"[B------:R-:W-:Y:S01] IMAD {TmpS}, {cid0}, 0x4, RZ ;"]
    ))
    emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_IN+0x40)}], {Tmp8[0]}, {Tmp8[4]}, 0xff ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_IN+0x60)}], {A1[0]}, {A1[4]}, 0xff ;")
    emit(f"    [B----4-:R-:W-:-:S06] MEMBAR.ALL.GPU ;")
    emit(f"    [B------:R4:W-:Y:S02] REDG.E.OR.EL.STRONG.GPU [{TmpS}.U32+{InvBase}+{hex(OFF_READY_FLAG)}], {TmpOne} ;")
    emit(f"    [B----4-:R-:W-:Y:S01] BRA.U .inv_main_loop ;")

    # ======================== SHUTDOWN (.inv_end) ========================
    emit(".inv_end:")
    emit(f"    [B------:R-:W-:Y:S01] MOV {cOfs0}, {hex(OFF_READY_FLAG)} ;")
    for k in range(4):
        emit(f"    [B------:R-:W-:Y:S01] MOV {A1[k]}, 0x100 ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {cOfs0}, {InvLaneID}, 0x20, {cOfs0} ;")
    rf_bytes = max_warps * 4
    for off in range(0, rf_bytes, 0x400):
        s = "02" if off == rf_bytes - 0x400 else "01"
        emit(f"    [B------:R4:W-:Y:S{s}] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs0}.U32+{InvBase}+{hex(off)}], {A1[0]}, {A1[0]}, 0xff ;")
    emit(f"    [B----4-:R-:W-:-:S05] EXIT ;")

    lines.extend(cold)
    emit(".endentry")
    return lines


if __name__ == "__main__":
    n_inv_sms = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    tot_act   = int(sys.argv[2]) if len(sys.argv) > 2 else 47
    max_warps = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
    out_cubin = sys.argv[4] if len(sys.argv) > 4 else os.path.join(DIST_DIR, "inv_s6_w47_mw2k.cubin")
    wait_slp  = int(sys.argv[5], 0) if len(sys.argv) > 5 else 0
    regcnt    = int(sys.argv[6]) if len(sys.argv) > 6 else 255

    sass_lines = build_w12_k1_inv(n_inv_sms=n_inv_sms, total_active_warps=tot_act,
                                  max_warps=max_warps, wait_sleep=wait_slp, regcount=regcnt)
    _, opex = assemble_cubin(sass_lines, out_cubin, keep_sass=bool(os.environ.get("KEEP_SASS")))
    print(f"Built {out_cubin} (KernelInv invSM={n_inv_sms}, totW={tot_act}, maxW={max_warps}, reg={regcnt}, .reuse={sum(l.count('.reuse') for l in sass_lines)}, lines={len(sass_lines)})")
    if opex is not None:
        print(f"nvdisasm OPEX errors: {opex}")
