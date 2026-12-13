#!/usr/bin/env python3
"""
Track B Champion Candidate B:
w=8 (BS=256, .regcount 255) GS=28 (HALF=14, 7 pairs) with 12 SaveRegs + Compact-C (cSlots=24)!
  - Active L2 working set at prodSM=185 (invSM=3):
      X in L2: 16 slots (12 in SaveRegs!) + Y: 28 slots + C: 24 slots = 68 slots * 32B * 256 * 185 + 1.16MB = 99.5 MB (< 104 MB L2 cliff!)
  - Power draw at 1672 MHz: ~350-375 W (< 400 W cap -> ROCK-SOLID 1672 MHz for 30+ steady iters!)
  - T_half ~ 61,500 SM cy > T_inv (58,100 cy) -> pairs with 100% register-resident w=8 K=2 KernelInvFast at ONLY inv=3..4 SMs (184..185 Producer SMs)!
  - Also supports GS=24 (HALF=12, 6 pairs, all 12 in SaveRegs!) for clean apples-to-apples comparison,
    and optional 12-bit packed JumpsList (`pack12=True`) for Step 4!
  - ZERO InvSM inside KernelA (2-stream dedicated KernelInvFast), MAX_WARPS=4096, reads InvBase from TKparams.Reserved2!
"""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opt_inv import build_opt_invmod256
from fused_blocks import exact_schedule, emit_submod_ops
from twostream_blocks import (
    emit_2way_submod_ops,
    emit_2way_2p_sub2_ops,
    gen_single_mulmod_v4,
    gen_2way_mulmod as _gen_2way_mulmod_2ch,
    gen_2way_sqraddmod,
)
from power_diet import gen_2way_mulmod_4ch as _gen_2way_mulmod_4ch

from toolchain import DIST_DIR, assemble_cubin

JMP_CNT = 512
DPTABLE_MAX_CNT = 16
DP_FLAG   = 0x0800
INV_FLAG  = 0x0200
JMP2_FLAG = 0x0400
MD_LEN    = 10

MAX_WARPS      = 4096
OFF_ITER_CNT   = 0x0400
OFF_QUEUE      = 0x4400
OFF_MBOX_OUT   = OFF_QUEUE + 4 * 32768            # 0x24400
OFF_MBOX_IN    = OFF_MBOX_OUT + MAX_WARPS * 128   # 0xA4400
OFF_READY_FLAG = OFF_MBOX_IN  + MAX_WARPS * 128   # 0x124400

R = lambda base, n=8: [f"R{base+i}" for i in range(n)]

# ---- 253-Register Map (R0..R252 ONLY -> zero BUG-040!) ----
V_inv      = R(0, 8)      # R0..R7   (also opt_inv input)
jmpB       = "R8"
jmpA       = "R9"
idxXA      = "R10"
idxXB      = "R11"
V_xA       = R(12, 8)     # R12..R19 (also opt_inv output)
NT_A       = R(20, 2)     # R20=TmpB, R21=0
TmpB       = "R20"
gID        = "R22"
TmpA       = "R23"
xOfs       = "R24"
dOfs       = "R25"
yOfs       = "R25"
NT_B       = R(26, 2)     # R26=TmpE/cOfs outside NP? Wait: keep cOfs in R26 outside NP, compute cOfs from xOfs inside NP!
TmpE       = "R26"
cOfs       = "R26"        # outside NP loop ONLY; inside NP loop R26=NT_B[0], and we use uCBaseOfs (UR!) for Compact-C!
V_xB       = R(28, 8)     # R28..R35
V_a        = R(36, 8)     # R36..R43
V_b        = R(44, 8)     # R44..R51
V_lamA     = R(52, 8)     # R52..R59
V_lamB     = R(60, 8)     # R60..R67
V_yA       = R(68, 8)     # R68..R75
Rt1        = R(76, 24)    # R76..R99
Rt2        = R(100, 24)   # R100..R123
TotalReg   = R(116, 8)    # R116..R123 (cold local_inv backup ONLY — untouched by opt_inv!)
EightSaveA = R(124, 8)
EightSaveB = R(132, 8)
EightSaveC = R(140, 8)
SaveRegs   = R(148, 96)   # R148..R243 (12 points X[0..11] of Half 0!)
V_yB       = R(244, 8)    # R244..R251
LS         = "R252"

# ---- Uniform Registers (URZ = 0, UR56 used by opt_inv!; RD7 #024 128-bit aligned quad UR[4k:4k+3], UR >> 2) ----
CPolicy         = "UR0"   # Q0: {CPolicy=UR0:1, IterCnt=UR2, uItLoopInd=UR3} -> 1q UISETP.LT at .np_done!
IterCnt         = "UR2"
uItLoopInd      = "UR3"
L2Base          = "UR4"
j12Base         = "UR6"
DbgBase         = "UR8"
uGrStride       = "UR10"
uPartStride     = "UR11"
uTwoGrStride    = "UR12"
BlockCnt        = "UR13"
uLastGrOfs      = "UR14"  # (HALF_GROUP - 1) * uGrStride
uGrLoopCnt      = "UR15"
uMaskA          = "UR16"
uMaskB          = "UR17"
uHalfCStride    = "UR18"  # HALF_C * uGrStride
InvBase         = "UR20"  # UR20:UR21 = TKparams.Reserved2
uStopThr        = "UR22"
uHalfPartStride = "UR23"
uCDeltaH0       = "UR24"  # offset from xOfs (in Half 0) to C_H0[p]: uPartStrideDbl - 2*uGrStride (wait: xOfs=k*gr -> C[2p]=2p-2? Let's derive!)
uCDeltaH1       = "UR25"  # offset from xOfs (in Half 1) to C_H1[p]!
uRetB           = "UR26"
uRetB0, uRetB1  = "UR26", "UR27"
uCallB          = "UR28"
uCallB0, uCallB1= "UR28", "UR29"
uYPrevOfs       = "UR30"  # uPartStride - uGrStride
uScratch        = "UR31"
uCPrev3Ofs      = "UR32"  # dynamic per-half! Set before NP loop!
uCPrev4Ofs      = "UR33"  # dynamic per-half! Set before NP loop!
DPTableBase     = "UR34"
L1S2Base        = "UR36"
LastPntsBase    = "UR38"
uDP_Mask        = "UR40"  # Q10: {uDP_Mask=UR40, uOne=UR41, JumpsListBase=UR42:43} -> 1q UIMAD.WIDE at .np_done!
uOne            = "UR41"
JumpsListBase   = "UR42"
uTwoThrCnt      = "UR44"  # Q11: {uTwoThrCnt=UR44, uKangGrInd=UR45, uKangCnt=UR46, uThrCnt=UR47} -> 1q hot-loop URF quad (RD7 #024)
uKangGrInd      = "UR45"
uKangCnt        = "UR46"
uThrCnt         = "UR47"
DPTableBaseB    = "UR48"
uGrInd          = "UR51"
uPartStrideDbl  = "UR53"
uIterCntOrig    = "UR54"
uLastPntInd     = "UR55"
uTmpTmp0        = "UR56"  # Q14: {uTmpTmp0=UR56, uTmpTmp1=UR57, uPrologFlag=UR58, uBlockID=UR59} -> 3q->2q JumpsListBase init!
uTmpTmp1        = "UR57"
uPrologFlag     = "UR58"
uBlockID        = "UR59"
uYPrev2Ofs      = "UR61"  # uPartStride - 2*uGrStride
uCLastPairOfs   = "UR62"  # uPartStrideDbl + (HALF_C - 2) * uGrStride


def copy8(dst, src, guard="", tail_stall=1):
    g = (guard + " ") if guard else ""
    out = []
    for i in range(8):
        s = tail_stall if i == 7 else 1
        y = "Y" if s <= 2 else "-"
        if i % 2 == 0:
            out.append(f"[B------:R-:W-:{y}:S{s:02d}] {g}IMAD.MOV {dst[i]}, RZ, RZ, {src[i]} ;")
        else:
            out.append(f"[B------:R-:W-:{y}:S{s:02d}] {g}MOV {dst[i]}, {src[i]} ;")
    return out


def copy16_interleaved(dstA, srcA, dstB, srcB, guard="", tail_stall=5):
    g = (guard + " ") if guard else ""
    out = []
    for i in range(8):
        out.append(f"[B------:R-:W-:Y:S01] {g}IMAD.MOV {dstA[i]}, RZ, RZ, {srcA[i]} ;")
        s = tail_stall if i == 7 else 1
        y = "Y" if s <= 2 else "-"
        out.append(f"[B------:R-:W-:{y}:S{s:02d}] {g}MOV {dstB[i]}, {srcB[i]} ;")
    return out


def lds_jX_unpred(idxA, idxB, dstA, dstB, wbar="W3", rbar="R-"):
    return [
        f"[B------:{rbar}:{wbar}:Y:S01] LDS.128 {dstA[0]}, [{idxA}.X16] ;",
        f"[B------:{rbar}:{wbar}:Y:S01] LDS.128 {dstA[4]}, [{idxA}.X16+{hex(16*JMP_CNT)}] ;",
        f"[B------:{rbar}:{wbar}:Y:S01] LDS.128 {dstB[0]}, [{idxB}.X16] ;",
        f"[B------:{rbar}:{wbar}:Y:S02] LDS.128 {dstB[4]}, [{idxB}.X16+{hex(16*JMP_CNT)}] ;",
    ]


def gen_lds_pair_jX(srcA0, srcB0, bitA, bitB, dstA, dstB, wbar="W3", rbar="R-", wait_src=None):
    wb = wait_src if wait_src else "B------"
    return [
        f"[B------:R-:W-:Y:S01] LOP3.LUT P0, RZ, {LS}.reuse, {hex(1<<bitA)}, RZ, 0xc0, !PT ;",
        f"[B------:R-:W-:Y:S01] LOP3.LUT P3, RZ, {LS}, {hex(1<<bitB)}, RZ, 0xc0, !PT ;",
        f"[{wb}:R-:W-:Y:S01] SGXT.U32 {idxXA}, {srcA0}, 0x9 ;",
        f"[B------:R-:W-:-:S11] SGXT.U32 {idxXB}, {srcB0}, 0x9 ;",
        f"[B------:R-:W-:Y:S01] @P0 IADD3 {idxXA}, PT, PT, {idxXA}, {hex((48*1024)//16)}, RZ ;",
        f"[B------:R-:W-:-:S04] @P3 IADD3 {idxXB}, PT, PT, {idxXB}, {hex((48*1024)//16)}, RZ ;",
    ] + lds_jX_unpred(idxXA, idxXB, dstA, dstB, wbar, rbar)


def build_w8_save_kernel_a(group_size=24, pack12=False, use_ef_stg=False,
                           max_warps=2048, u32_coal=False, c_ef_ldg=False, mul_4ch=False,
                           fast_loop=False):
    """
    Build w=8 (BS=256, .regcount 255) Producer KernelA for RTX 5090 with 12 SaveRegs + Compact-C!
    Knobs:
      - max_warps: 2048 (0.66 MB InvBase) or 4096 (1.16 MB InvBase)
      - u32_coal:  coalesced 128-byte 1x STG.E.NA (jmpB | (jmpA << 16)) instead of 2x STG.E.NA.U16!
      - c_ef_ldg:  LDG.E.NA.EFL2.256 on dead C reads in Calc_NewPoints!
      - mul_4ch:   4-op IMAD.WIDE chunks (96 .reuse hits vs 64 -> RF power diet at 600W!)
    """
    assert group_size in (24, 28), "Supports GS=24 or GS=28!"
    assert max_warps in (2048, 4096)
    gen_2way_mulmod = _gen_2way_mulmod_4ch if mul_4ch else _gen_2way_mulmod_2ch
    MAX_WARPS_L      = max_warps
    OFF_QUEUE_L      = 0x2400 if max_warps == 2048 else 0x4400
    OFF_MBOX_OUT_L   = OFF_QUEUE_L + 4 * 32768
    OFF_MBOX_IN_L    = OFF_MBOX_OUT_L + max_warps * 128
    OFF_READY_FLAG_L = OFF_MBOX_IN_L  + max_warps * 128
    c_ldg_op = "LDG.E.NA.EFL2.256.STRONG.GPU" if c_ef_ldg else "LDG.E.EL.ELL2.256.STRONG.GPU"
    global MAX_WARPS, OFF_QUEUE, OFF_MBOX_OUT, OFF_MBOX_IN, OFF_READY_FLAG
    MAX_WARPS, OFF_QUEUE, OFF_MBOX_OUT, OFF_MBOX_IN, OFF_READY_FLAG = (
        MAX_WARPS_L, OFF_QUEUE_L, OFF_MBOX_OUT_L, OFF_MBOX_IN_L, OFF_READY_FLAG_L
    )
    block_size = 256
    half_group = group_size // 2     # 12 or 14
    pair_cnt   = half_group // 2     # 6 or 7
    half_c     = half_group - 2      # 10 or 12
    # Compact-C offset arithmetic!
    # In Half 0 (P6 == True in NP):
    #   xOfs for pair p is at X[2p+1] = gID*32 + (2p+1)*gr.
    #   C_H0 for pair p (p >= 1) is at C_H0[2p-2, 2p-1] = gID*32 + 2*Part + (2p-2)*gr, (2p-1)*gr!
    #   Check difference `C_H0[2p-2] - xOfs`:
    #     (2*Part + (2p-2)*gr) - (2p+1)*gr = 2*Part - 3*gr !! (CONSTANT FOR ALL p!!)
    #   And for next pair (p-1, in fb_r7 BEFORE xOfs decrements by 2*gr):
    #     C_H0[2(p-1)-2] - xOfs = 2*Part - 5*gr !!
    #     C_H0[2(p-1)-1] - xOfs = 2*Part - 4*gr !!
    # In Half 1 (P6 == False in NP):
    #   xOfs for pair p is at X[HALF + 2p+1] = gID*32 + (HALF + 2p + 1)*gr.
    #   C_H1 for pair p (p >= 1) is at C_H1[2p-2, 2p-1] = gID*32 + 2*Part + HALF_C*gr + (2p-2)*gr!
    #   Since HALF_C = HALF - 2:
    #     C_H1[2p-2] - xOfs = 2*Part + (HALF - 2 + 2p - 2 - HALF - 2p - 1)*gr = 2*Part - 5*gr !!
    #   And for next pair (p-1, in fb_r7):
    #     C_H1[2(p-1)-2] - xOfs = 2*Part - 7*gr !!
    #     C_H1[2(p-1)-1] - xOfs = 2*Part - 6*gr !!
    # WHOA!! SO CLEAN!! In BOTH Half 0 and Half 1, `C - xOfs` is a PURE UNIFORM CONSTANT!
    # We just set `uCPrev4Ofs` and `uCPrev3Ofs` right before `.np_pair_loop`:
    #   - Half 0 (UP1 == False, i.e., P6 == True):  uCPrev4Ofs = 2*Part - 5*gr, uCPrev3Ofs = 2*Part - 4*gr
    #   - Half 1 (UP1 == True,  i.e., P6 == False): uCPrev4Ofs = 2*Part - 7*gr, uCPrev3Ofs = 2*Part - 6*gr
    # AND in `rs3_r7` (initial C pair for p = pair_cnt - 1):
    #   - Half 0 (P6 == True):  C_H0[HALF_C-2] = xOfs + (2*Part - 3*gr), C_H0[HALF_C-1] = xOfs + (2*Part - 2*gr)
    #   - Half 1 (P6 == False): C_H1[HALF_C-2] = xOfs + (2*Part - 5*gr), C_H1[HALF_C-1] = xOfs + (2*Part - 4*gr)
    # ZERO EXTRA REGISTERS NEEDED!!

    cold = []
    lines = []
    emit = lines.append

    emit(".entry KernelA")
    emit("    .reg R0-R252")
    emit("    .regcount 255")
    emit("    .param b8[192] p0 offset=0x0")

    # ======================== PROLOGUE ========================
    tThr, tBlk = V_xA[0], V_xA[1]
    emit(f"    [B------:R-:W0:Y:S01] S2R {tThr}, SR_TID.X ;")
    emit(f"    [B------:R-:W0:Y:S01] S2R {tBlk}, SR_CTAID.X ;")
    emit(f"    [B------:R-:W0:Y:S01] S2UR {uBlockID}, SR_CTAID.X ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {CPolicy}, c[0x0][0x358] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {L2Base}, c[0x0][0x380] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {j12Base}, c[0x0][0x388] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {DPTableBase}, c[0x0][0x390] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {JumpsListBase}, c[0x0][0x3a0] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {LastPntsBase}, c[0x0][0x3a8] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {DbgBase}, c[0x0][0x3b0] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {L1S2Base}, c[0x0][0x3b8] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {InvBase}, c[0x0][0x3c0] ;")  # TKparams.Reserved2
    emit(f"    [B------:R-:W0:Y:S01] LDCU {IterCnt}, c[0x0][0x3c8] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU {uIterCntOrig}, c[0x0][0x3c8] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU {BlockCnt}, c[0x0][0x3cc] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU {uStopThr}, c[0x0][0x3d0] ;")
    emit(f"    [B------:R-:W0:Y:S02] LDCU {uDP_Mask}, c[0x0][0x3d4] ;")

    emit(f"    [B0-----:R-:W-:-:S04] IMAD {gID}, {tBlk}, 0x100, {tThr} ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uThrCnt}, {BlockCnt}, 0x100, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uTwoThrCnt}, {uThrCnt}, 0x2, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uKangCnt}, {uThrCnt}, {hex(group_size)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uGrStride}, {BlockCnt}, {hex(256*32)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uTwoGrStride}, {uGrStride}, 0x2, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uLastGrOfs}, {uGrStride}, {hex(half_group-1)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uPartStride}, {uGrStride}, {hex(group_size)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uPartStrideDbl}, {uGrStride}, {hex(2*group_size)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uHalfPartStride}, {uGrStride}, {hex(half_group)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uHalfCStride}, {uGrStride}, {hex(half_c)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uYPrevOfs}, UPT, UPT, {uPartStride}, -{uGrStride}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uYPrev2Ofs}, UPT, UPT, {uYPrevOfs}, -{uGrStride}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uTmpTmp0}, {uGrStride}, {hex(half_c - 2)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uCLastPairOfs}, UPT, UPT, {uPartStrideDbl}, {uTmpTmp0}, URZ ;")
    # Precompute Compact-C base deltas: uCDeltaH0 = 2*Part - 5*gr, uCDeltaH1 = 2*Part - 7*gr!
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uTmpTmp0}, {uGrStride}, 0x5, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uCDeltaH0}, UPT, UPT, {uPartStrideDbl}, -{uTmpTmp0}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uCDeltaH1}, UPT, UPT, {uCDeltaH0}, -{uTwoGrStride}, URZ ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uOne}, 0x1 ;")
    emit(f"    [B------:R-:W-:-:S06] UIADD3 {uTmpTmp1}, UPT, UPT, {IterCnt}, {hex(MD_LEN)}, URZ ;")
    if pack12:
        pair_bytes_blk      = (block_size // 4) * 3 * 4           # 768 bytes
        half_step_bytes_blk = pair_cnt * pair_bytes_blk
        step_bytes_blk      = 2 * half_step_bytes_blk
        emit(f"    [B------:R-:W-:-:S04] UIMAD {uTmpTmp0}, {uTmpTmp1}, {hex(step_bytes_blk)}, URZ ;")
    else:
        step_bytes_blk      = group_size * 256 * 2
        half_step_bytes_blk = half_group * 256 * 2
        emit(f"    [B------:R-:W-:-:S04] UIMAD {uTmpTmp0}, {uTmpTmp1}, {hex(step_bytes_blk)}, URZ ;")
    emit(f"    [B------:R-:W-:Y:S01] UIMAD.WIDE {DPTableBaseB}, {uKangCnt}, 0x4, {DPTableBase} ;")
    emit(f"    [B------:R-:W-:Y:S02] UIMAD.WIDE {JumpsListBase}, {uBlockID}, {uTmpTmp0}, {JumpsListBase} ;")

    # ---- Copy 96 KB Jumps12 into LDS ----
    emit(f"    [B------:R-:W-:Y:S01] MOV {TmpA}, 0xb ;")
    emit(f"    [B------:R-:W-:Y:S01] IMAD {xOfs}, {tThr}, 0x20, RZ ;")
    emit(f"    [B------:R-:W-:-:S03] IMAD {dOfs}, {tThr}, 0x2, RZ ;")
    emit(".label_lds_loop:")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P0, PT, {TmpA}, 0x0, PT ;")
    emit(f"    [B------:R4:W0:Y:S02] LDG.E.NA.EFL2.256.STRONG.GPU {V_xB[4]}, {V_xB[0]}, [{xOfs}.U32+{j12Base}], 0xff ;")
    emit(f"    [B------:R-:W-:Y:S01] IADD3 {TmpA}, PT, PT, {TmpA}, -0x1, RZ ;")
    emit(f"    [B----4-:R-:W-:Y:S02] IADD3 {xOfs}, PT, PT, {xOfs}, 0x2000, RZ ;")
    emit(f"    [B0-----:R5:W-:Y:S02] STS.128 [{dOfs}.X16], {V_xB[0]} ;")
    emit(f"    [B------:R5:W-:Y:S02] STS.128 [{dOfs}.X16+0x10], {V_xB[4]} ;")
    emit(f"    [B-----5:R-:W-:-:S03] IADD3 {dOfs}, PT, PT, {dOfs}, 0x200, RZ ;")
    emit(f"    [B------:R-:W-:-:S01] @!P0 BRA.U .label_lds_loop ;")

    if pack12:
        # Precompute loop-invariant pack12 table in free 2 KB LDS at 0x18000..0x187FF:
        #   LDS[0x18000 + tid*8 + 0] = tid_off = ((tid>>5)*24 + ((tid&31)>>2)*3 + (tid&3))*4
        #   LDS[0x18000 + tid*8 + 4] = sh_r    = (tid & 3) * 8
        emit(f"    [B------:R-:W-:-:S05] SHF.R.U32.HI {Rt1[0]}, RZ, 0x5, {tThr} ;")
        emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {Rt1[1]}, {tThr}, 0x5 ;")
        emit(f"    [B------:R-:W-:-:S05] SHF.R.U32.HI {Rt1[2]}, RZ, 0x2, {Rt1[1]} ;")
        emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {Rt1[3]}, {Rt1[1]}, 0x2 ;")
        emit(f"    [B------:R-:W-:-:S05] IMAD {Rt1[4]}, {Rt1[0]}, 0x18, {Rt1[3]} ;")
        emit(f"    [B------:R-:W-:-:S05] IMAD {Rt1[4]}, {Rt1[2]}, 0x3, {Rt1[4]} ;")
        emit(f"    [B------:R-:W-:-:S05] SHF.L.U32 {Rt1[4]}, {Rt1[4]}, 0x2, RZ ;")
        emit(f"    [B------:R-:W-:-:S05] SHF.L.U32 {Rt1[5]}, {Rt1[3]}, 0x3, RZ ;")
        emit(f"    [B------:R-:W-:-:S05] SHF.L.U32 {Rt1[0]}, {tThr}, 0x3, RZ ;")
        emit(f"    [B------:R4:W-:Y:S02] STS.64 [{Rt1[0]}+0x18000], {Rt1[4]} ;")
        emit(f"    [B----4-:R-:W-:-:S02] NOP ;")

    emit(f"    [B------:R-:W-:-:S05] IMAD {yOfs}, {gID}, 0x4, RZ ;")
    emit(f"    [B------:R-:W0:Y:S02] LDG.E.STRONG.GPU {LS}, [{yOfs}.U32+{L1S2Base}] ;")
    emit(f"    [B------:R-:W-:-:S06] BAR.SYNC.DEFER_BLOCKING 0x0 ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uRetB1}, 0xffffffff ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uCallB1}, 0x0 ;")
    emit(f"    [B------:R-:W-:Y:S01] MOV {NT_A[1]}, 0x0 ;")
    emit(f"    [B------:R-:W-:Y:S01] MOV {NT_B[1]}, 0x0 ;")

    # ---- Load first 12 X points (X[0..11]) into SaveRegs[0..11] ----
    emit(f"    [B------:R-:W-:-:S05] IMAD {xOfs}, {gID}, 0x20, RZ ;")
    for k in range(12):
        emit(f"    [B------:R4:W0:Y:S02] LDG.E.NA.ELL2.256.STRONG.GPU {SaveRegs[8*k+4]}, {SaveRegs[8*k]}, [{xOfs}.U32+{L2Base}], 0xff ;")
        if k < 11:
            emit(f"    [B----4-:R-:W-:-:S05] IADD3 {xOfs}, PT, PT, {xOfs}, {uGrStride}, RZ ;")
    emit(f"    [B0-----:R-:W-:-:S03] NOP ;")

    # ---- Prolog: CTI_Save (Half 0) + Send_ToInv_prolog ----
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uPrologFlag}, 0x1 ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {xOfs}, {gID}, 0x20, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IADD3 {cOfs}, PT, PT, {xOfs}, {uPartStrideDbl}, RZ ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.NE.AND P6, PT, RZ, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .Calc_ToInv_save ;")

    emit(".after_prolog:")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uPrologFlag}, 0x0 ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uLastPntInd}, UPT, UPT, -{IterCnt}, {hex(MD_LEN)}, URZ ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uItLoopInd}, 0x0 ;")
    emit(f"    [B------:R-:W-:-:S05] UIMAD {IterCnt}, {IterCnt}, 0x2, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {IterCnt}, UPT, UPT, {IterCnt}, -0x1, URZ ;")

    # ======================== MAIN ITERATION LOOP ========================
    emit(".iter_loop_beg:")
    emit(f"    [B------:R-:W-:Y:S01] PLOP3.LUT P6, PT, P6, PT, PT, 0x0F, 0x0 ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {xOfs}, {gID}, 0x20, RZ ;")
    emit(f"    [B------:R-:W-:-:S08] IADD3 {cOfs}, PT, PT, {xOfs}, {uPartStrideDbl}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] @P6 IADD3 {xOfs}, PT, PT, {xOfs}, {uHalfPartStride}, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] @P6 IADD3 {cOfs}, PT, PT, {cOfs}, {uHalfCStride}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.CONV P6, ~URZ, .Calc_ToInv_L2 ;")

    # Shared ctis_last/ctil_last post_plop_lines (hides S13 + Recv_Inv address setup + drains R4!)
    cti_last_plop = [
        f"[B------:R-:W-:Y:S01] SGXT.U32 {jmpA}, {gID}, 0x5 ;",
        f"[B------:R-:W-:Y:S01] SGXT.U32 {jmpB}, {gID}, 0x8 ;",
        f"[B------:R-:W-:Y:S01] MOV {V_yA[4]}, 0x100 ;",
        f"[B------:R-:W-:-:S04] SHF.R.U32.HI {V_yA[2]}, RZ, 0x5, {gID} ;",
        f"[B------:R-:W-:Y:S01] SGXT.U32 {TmpA}, {jmpA}, 0x3 ;",
        f"[B------:R-:W-:Y:S01] IMAD {V_yA[6]}, {V_yA[2]}, 0x4, RZ ;",
        f"[B----4-:R-:W-:-:S04] IMAD {V_yA[5]}, {V_yA[2]}, 0x80, RZ ;",
    ]

    # ================ 1A. PAIR-TREE 2-WAY SaveRegs Calc_ToInv (Row-0 corr_pair Steps 1..6!) ================
    emit(".Calc_ToInv_save:")
    emit(f"    [B------:R-:W-:-:S04] IADD3 {dOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;")   # C_H0[1]
    lines.extend("    " + s for s in gen_lds_pair_jX(SaveRegs[0], SaveRegs[8], 0, 1, V_xA, V_xB, "W3", "R5"))
    lines.extend("    " + s for s in gen_lds_pair_jX(SaveRegs[16], SaveRegs[24], 2, 3, V_lamA, V_lamB, "W2", "R-", wait_src="B-----5"))
    sub_b, corr_b, _ = emit_2way_submod_ops(V_xB, SaveRegs[8:16], V_xB, V_lamB, SaveRegs[24:32], V_lamB, ("P2", "P1"), ("P5", "P4"))
    sub_a, _, cp_a   = emit_2way_submod_ops(V_xA, SaveRegs[0:8], V_xA, V_lamA, SaveRegs[16:24], V_lamA, ("P0", "P1"), ("P3", "P4"))
    sch_s1pre, _ = exact_schedule(sub_b + sub_a + corr_b, apply_reuse=False, tail_stall=1)
    sch_s1pre[0] = sch_s1pre[0].replace("[B------:", "[B--23--:")
    lines.extend("    " + s for s in sch_s1pre)

    r7_s1 = gen_lds_pair_jX(SaveRegs[32], SaveRegs[40], 4, 5, V_yA, V_yB, "W3")
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_xA, V_xB, V_a, Rt1, V_lamA, V_lamB, V_b, Rt2, "ctis1", cold,
        corr_pair=cp_a, post_row7_lines=r7_s1
    ))
    emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{L2Base}], {V_a[0]}, {V_a[4]}, 0xff ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {V_b[0]}, {V_b[4]}, 0xff ;")

    last_cp_s, last_p_s = V_a, V_b
    for s in range(2, pair_cnt):
        srcCP, srcP = (V_a, V_b) if (s % 2 == 0) else (V_inv, V_lamB)
        dstCP, dstP = (V_inv, V_lamB) if (s % 2 == 0) else (V_a, V_b)
        last_cp_s, last_p_s = dstCP, dstP
        k0, k1 = 2 * s, 2 * s + 1

        if k0 < 12:
            sub_s2, _, (c_a2, c_b2) = emit_2way_submod_ops(
                V_yA, SaveRegs[8*k0:8*k0+8], V_xA, V_yB, SaveRegs[8*k1:8*k1+8], V_xB, ("P3", "P4"), ("P0", "P1")
            )
            sch_sub, _ = exact_schedule(sub_s2 + c_b2, apply_reuse=False, tail_stall=1)
            sch_sub[0] = sch_sub[0].replace("[B------:", "[B---3--:")
            lines.extend("    " + l for l in sch_sub)
        else:
            # s == 6 (GS=28): X[12], X[13] prefetched from L2 into V_yA, V_yB; jPntX[12..13] into V_xA, V_xB (W3)!
            sub_s2, _, (c_a2, c_b2) = emit_2way_submod_ops(
                V_xA, V_yA, V_xA, V_xB, V_yB, V_xB, ("P3", "P4"), ("P0", "P1")
            )
            sch_sub, _ = exact_schedule(sub_s2 + c_b2, apply_reuse=False, tail_stall=1)
            sch_sub[0] = sch_sub[0].replace("[B------:", "[B---3--:")
            lines.extend("    " + l for l in sch_sub)

        # If next step is s+1 == 6 (k0+2 == 12, GS=28!), prefetch X[12], X[13] from L2 into V_yA, V_yB (W0) RIGHT BEFORE Mul2!
        if s < pair_cnt - 1:
            if k0 + 2 < 12:
                r7 = gen_lds_pair_jX(SaveRegs[8*(k0+2)], SaveRegs[8*(k1+2)], k0+2, k1+2, V_yA, V_yB, "W3")
            else:
                emit(f"    [B------:R-:W-:-:S05] IADD3 {xOfs}, PT, PT, {xOfs}, {uLastGrOfs}, RZ ;")    # X[13]
                emit(f"    [B------:R-:W-:-:S05] IADD3 {TmpA}, PT, PT, {xOfs}, -{uGrStride}, RZ ;")    # X[12]
                emit(f"    [B------:R5:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_yA[4]}, {V_yA[0]}, [{TmpA}.U32+{L2Base}], 0xff ;")
                emit(f"    [B------:R5:W0:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_yB[4]}, {V_yB[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
                r7 = gen_lds_pair_jX(V_yA[0], V_yB[0], 12, 13, V_xA, V_xB, "W3", wait_src="B0-----")
        else:
            r7 = None

        plop = [
            f"[B----4-:R-:W-:-:S04] IADD3 {cOfs}, PT, PT, {cOfs}, {uTwoGrStride}, RZ ;",
            f"[B------:R-:W-:-:S04] IADD3 {dOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;",
        ]
        lines.extend("    " + l for l in gen_2way_mulmod(
            srcCP, srcP, dstCP, Rt1, V_xA, V_xB, dstP, Rt2, f"ctis{s}", cold,
            corr_pair=(None, c_a2), post_row7_lines=r7, post_plop_lines=plop
        ))
        emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{L2Base}], {dstCP[0]}, {dstCP[4]}, 0xff ;")
        emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {dstP[0]}, {dstP[4]}, 0xff ;")

    lines.extend("    " + l for l in gen_single_mulmod_v4(last_cp_s, last_p_s, V_lamA, Rt1, "ctis_last", cold, post_plop_lines=cti_last_plop))
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .cti_done ;")

    # ================ 1B. PAIR-TREE 2-WAY ZERO-STALL L2 Calc_ToInv (Row-0 corr_pair Steps 1..6!) ================
    emit(".Calc_ToInv_L2:")
    emit(f"    [B------:R-:W-:Y:S01] IADD3 {TmpA}, PT, PT, {xOfs}.reuse, {uGrStride}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] IADD3 {idxXA}, PT, PT, {xOfs}, {uTwoGrStride}, RZ ;")
    emit(f"    [B------:R-:W-:-:S04] IADD3 {dOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IADD3 {idxXB}, PT, PT, {idxXA}, {uGrStride}, RZ ;")
    emit(f"    [B------:R5:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_xA[4]}, {V_xA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
    emit(f"    [B------:R5:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_xB[4]}, {V_xB[0]}, [{TmpA}.U32+{L2Base}], 0xff ;")
    emit(f"    [B------:R5:W1:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_lamA[4]}, {V_lamA[0]}, [{idxXA}.U32+{L2Base}], 0xff ;")
    emit(f"    [B------:R5:W1:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_lamB[4]}, {V_lamB[0]}, [{idxXB}.U32+{L2Base}], 0xff ;")
    emit(f"    [B-----5:R-:W-:-:S04] IADD3 {xOfs}, PT, PT, {idxXA}, {uTwoGrStride}, RZ ;")
    lines.extend("    " + s for s in gen_lds_pair_jX(V_xA[0], V_xB[0], half_group+0, half_group+1, Rt1[0:8], Rt2[0:8], "W3", "R4", wait_src="B0-----"))
    lines.extend("    " + s for s in gen_lds_pair_jX(V_lamA[0], V_lamB[0], half_group+2, half_group+3, V_yA, V_yB, "W2", "R-", wait_src="B-1--4-"))
    sub_lb, corr_lb, _ = emit_2way_submod_ops(Rt2[0:8], V_xB, V_xB, V_yB, V_lamB, V_lamB, ("P2", "P1"), ("P5", "P4"))
    sub_la, _, cp_la   = emit_2way_submod_ops(Rt1[0:8], V_xA, V_xA, V_yA, V_lamA, V_lamA, ("P0", "P1"), ("P3", "P4"))
    sch_l1pre, _ = exact_schedule(sub_lb + sub_la + corr_lb, apply_reuse=False, tail_stall=4)
    sch_l1pre[0] = sch_l1pre[0].replace("[B------:", "[B--23--:")
    lines.extend("    " + s for s in sch_l1pre)
    emit(f"    [B-----5:R-:W-:-:S05] IADD3 {TmpA}, PT, PT, {xOfs}, {uGrStride}, RZ ;")
    emit(f"    [B------:R5:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_yA[4]}, {V_yA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
    emit(f"    [B------:R5:W0:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_yB[4]}, {V_yB[0]}, [{TmpA}.U32+{L2Base}], 0xff ;")
    emit(f"    [B-----5:R-:W-:-:S04] IADD3 {xOfs}, PT, PT, {xOfs}, {uTwoGrStride}, RZ ;")

    r7_l1 = gen_lds_pair_jX(V_yA[0], V_yB[0], half_group+4, half_group+5, V_xA, V_xB, "W3", wait_src="B0-----")
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_xA, V_xB, V_a, Rt1, V_lamA, V_lamB, V_b, Rt2, "ctil1", cold,
        corr_pair=cp_la, post_row7_lines=r7_l1
    ))
    emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{L2Base}], {V_a[0]}, {V_a[4]}, 0xff ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {V_b[0]}, {V_b[4]}, 0xff ;")

    last_cp_l, last_p_l = V_a, V_b
    for s in range(2, pair_cnt):
        srcCP, srcP = (V_a, V_b) if (s % 2 == 0) else (V_inv, V_lamB)
        dstCP, dstP = (V_inv, V_lamB) if (s % 2 == 0) else (V_a, V_b)
        last_cp_l, last_p_l = dstCP, dstP
        k0, k1 = 2 * s, 2 * s + 1
        sub_l2, _, (cl_a2, cl_b2) = emit_2way_submod_ops(
            V_xA, V_yA, V_xA, V_xB, V_yB, V_xB, ("P3", "P4"), ("P0", "P1")
        )
        sch_sub, _ = exact_schedule(sub_l2 + cl_b2, apply_reuse=False, tail_stall=1)
        sch_sub[0] = sch_sub[0].replace("[B------:", "[B---3--:")
        lines.extend("    " + l for l in sch_sub)
        if s < pair_cnt - 1:
            emit(f"    [B-----5:R-:W-:-:S05] IADD3 {TmpA}, PT, PT, {xOfs}, {uGrStride}, RZ ;")
            emit(f"    [B------:R5:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_yA[4]}, {V_yA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
            emit(f"    [B------:R5:W0:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_yB[4]}, {V_yB[0]}, [{TmpA}.U32+{L2Base}], 0xff ;")
            if s < pair_cnt - 2:
                emit(f"    [B-----5:R-:W-:-:S04] IADD3 {xOfs}, PT, PT, {xOfs}, {uTwoGrStride}, RZ ;")
        r7 = gen_lds_pair_jX(V_yA[0], V_yB[0], half_group+k0+2, half_group+k1+2, V_xA, V_xB, "W3", wait_src="B0-----") if s < pair_cnt - 1 else None
        plop = [
            f"[B----4-:R-:W-:-:S04] IADD3 {cOfs}, PT, PT, {cOfs}, {uTwoGrStride}, RZ ;",
            f"[B------:R-:W-:-:S04] IADD3 {dOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;",
        ]
        lines.extend("    " + l for l in gen_2way_mulmod(
            srcCP, srcP, dstCP, Rt1, V_xA, V_xB, dstP, Rt2, f"ctil{s}", cold,
            corr_pair=(None, cl_a2), post_row7_lines=r7, post_plop_lines=plop
        ))
        emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{L2Base}], {dstCP[0]}, {dstCP[4]}, 0xff ;")
        emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {dstP[0]}, {dstP[4]}, 0xff ;")

    lines.extend("    " + l for l in gen_single_mulmod_v4(last_cp_l, last_p_l, V_lamA, Rt1, "ctil_last", cold, post_plop_lines=cti_last_plop))

    emit(".cti_done:")
    emit(f"    [B------:R-:W-:-:S13] UISETP.NE.AND UP0, UPT, {uPrologFlag}, URZ, UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U UP0, .Send_ToInv_prolog ;")

    # ================ 2+3. ZERO-BUBBLE FUSED 2-WAY Recv_Inv || Send_ToInv (MAX_WARPS = 4096) ================
    emit(".Recv_Inv_begin:")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P0, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P1, PT, {TmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P2, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] IMAD {V_yA[5]}, {jmpA}, 0x4, {V_yA[5]} ;")
    for k in range(8):
        s_sh = "02" if k == 7 else "01"
        emit(f"    [B------:R-:W1:Y:S{s_sh}] SHFL.BFLY PT, {V_yB[k]}, {V_lamA[k]}, 0x1, 0x1f ;")
    emit(".wait_rf_loop:")
    emit(f"    [B------:R-:W0:Y:S02] @P0 LDG.E.EL.STRONG.GPU {V_yA[7]}, [{V_yA[6]}.U32+{InvBase}+{hex(OFF_READY_FLAG)}] ;")
    emit(f"    [B0-----:R-:W-:-:S13] ISETP.EQ.AND P0, PT, {V_yA[7]}, RZ, P0 ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, .wait_rf_end ;")
    emit(f"    [B------:R-:W-:-:S01] BRA.U .wait_rf_loop ;")
    emit(".wait_rf_end:")
    emit(f"    [B------:R-:W0:Y:S02] SHFL.IDX PT, {V_yA[7]}, {V_yA[7]}, RZ, 0x1f ;")
    emit(f"    [B0-----:R-:W-:-:S04] ISETP.GE.U32.AND P0, PT, {V_yA[7]}, 0x100, PT ;")
    emit(f"    [B------:R4:W-:Y:S02] @P2 REDG.E.AND.EL.STRONG.GPU [{V_yA[6]}.U32+{InvBase}+{hex(OFF_READY_FLAG)}], {V_yA[4]} ;")
    emit(f"    [B------:R-:W-:-:S07] LOP3.LUT {TmpA}, {jmpB}, 0x18, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:-:S05] @!P0 IADD3 {V_yA[5]}, PT, PT, {V_yA[5]}, {hex(MAX_WARPS*128)}, RZ ;")
    emit(f"    [B------:R-:W0:Y:S02] @P1 LDG.E.EL.ELL2.256.STRONG.GPU {V_xA[4]}, {V_xA[0]}, [{V_yA[5]}.U32+{InvBase}+{hex(OFF_MBOX_OUT)}], 0xff ;")
    emit(f"    [B------:R-:W-:-:S02] BRA.CONV P0, ~URZ, .label_local_inv ;")
    emit(".label_local_inv_ret:")

    # ---- Pair 1: rx3 || tx1 ----
    for k in range(8):
        wb = "B0-----" if k == 0 else "B------"
        emit(f"    [{wb}:R-:W0:Y:S0{'2' if k==7 else '1'}] SHFL.IDX PT, {V_xA[k]}, {V_xA[k]}, {TmpA}, 0x1f ;")
    rs1_plop = [
        f"[B------:R-:W-:Y:S01] SGXT.U32 {jmpA}, {gID}, 0x5 ;",
        f"[B------:R-:W-:Y:S01] MOV {V_yA[1]}, 0x1 ;",
        f"[B------:R-:W-:-:S04] LOP3.LUT {TmpA}, {jmpB}, 0x1c, RZ, 0xc0, !PT ;",
    ]
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_xA, EightSaveA, V_a, Rt1, V_yB, V_lamA, V_xB, Rt2, "rs1", cold,
        post_plop_lines=rs1_plop, first_wait="B01----"
    ))

    # ---- Pair 2: rx2 || tx2 (+ fire ATOMG on W3) ----
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P5, PT, {jmpA}, RZ, PT ;")
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S01] SHFL.IDX PT, {V_a[k]}, {V_a[k]}, {TmpA}, 0x1f ;")
        emit(f"    [B------:R-:W0:Y:S01] SHFL.BFLY PT, {V_xA[k]}, {V_xB[k]}, 0x2, 0x1f ;")
    emit(f"    [B------:R-:W3:Y:S02] @P5 ATOMG.E.ADD.EL.STRONG.GPU PT, {V_yA[0]}, [RZ.U32+{InvBase}+0x80], {V_yA[1]} ;")
    rs2_plop = copy8(EightSaveB, V_xA, tail_stall=1) + [
        f"[B------:R-:W-:-:S04] LOP3.LUT {TmpA}, {jmpB}, 0x1e, RZ, 0xc0, !PT ;",
    ]
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_a, EightSaveB, V_b, Rt1, V_xA, V_xB, V_lamB, Rt2, "rs2", cold,
        post_plop_lines=rs2_plop, first_wait="B0-----"
    ))

    # ---- Pair 3: rx1 || tx3 (Row 7 sets xOfs, Compact-C first pair prefetch!) ----
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S01] SHFL.IDX PT, {V_b[k]}, {V_b[k]}, {TmpA}, 0x1f ;")
        emit(f"    [B------:R-:W0:Y:S0{'2' if k==7 else '1'}] SHFL.BFLY PT, {EightSaveA[k]}, {V_lamB[k]}, 0x4, 0x1f ;")

    rs3_r7 = [
        f"[B------:R-:W-:-:S05] IMAD {xOfs}, {gID}, 0x20, RZ ;",
        f"[B------:R-:W-:-:S04] IADD3 {cOfs}, PT, PT, {xOfs}, {uCLastPairOfs}, RZ ;",
        f"[B------:R-:W-:-:S04] @!P6 IADD3 {xOfs}, PT, PT, {xOfs}, {uHalfPartStride}, RZ ;",
        f"[B------:R-:W-:-:S04] @!P6 IADD3 {cOfs}, PT, PT, {cOfs}, {uHalfCStride}, RZ ;",
        f"[B------:R-:W-:Y:S01] IADD3 {xOfs}, PT, PT, {xOfs}, {uLastGrOfs}, RZ ;",
        f"[B------:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;",
        f"[B------:R4:W1:Y:S01] {c_ldg_op} {V_a[4]}, {V_a[0]}, [{cOfs}.U32+{L2Base}], 0xff ;",
        f"[B------:R4:W2:Y:S02] {c_ldg_op} {V_b[4]}, {V_b[0]}, [{dOfs}.U32+{L2Base}], 0xff ;",
    ]
    c8_ec = copy8(EightSaveC, V_yB, tail_stall=1)
    rs3_plop = [
        f"[B---3--:R-:W-:Y:S01] SHF.R.U32.HI {V_yA[1]}, RZ, 0xf, {V_yA[0]} ;",
        f"[B------:R-:W-:Y:S01] SGXT.U32 {V_yA[0]}, {V_yA[0]}, 0xf ;",
        f"[B------:R-:W-:Y:S01] SGXT.U32 {Rt1[0]}, {jmpA}, 0x3 ;",
        f"[B------:R-:W-:Y:S01] SHF.R.U32.HI {V_yA[2]}, RZ, 0x5, {gID} ;",
        c8_ec[0], c8_ec[1],
        f"[B------:R-:W-:Y:S01] IMAD {V_yA[0]}, {V_yA[0]}, 0x4, RZ ;",
        f"[B------:R-:W-:Y:S01] SHF.L.U32 {V_yA[3]}, {V_yA[1]}, 0xc, RZ ;",
        f"[B------:R-:W-:Y:S01] IMAD {V_yA[5]}, {V_yA[2]}, 0x80, RZ ;",
        c8_ec[2], c8_ec[3], c8_ec[4], c8_ec[5],
        f"[B------:R-:W-:Y:S01] IADD3 {V_yA[3]}, PT, PT, {V_yA[3]}, 0x1, {V_yA[2]} ;",
        f"[B------:R-:W-:Y:S01] IMAD {V_yA[5]}, {jmpA}, 0x4, {V_yA[5]} ;",
        c8_ec[6], c8_ec[7],
    ]
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_b, EightSaveC, V_inv, Rt1, EightSaveA, V_lamB, V_lamA, Rt2, "rs3", cold,
        post_row7_lines=rs3_r7, post_plop_lines=rs3_plop, first_wait="B0-----"
    ))

    # ---- Finish Send_ToInv overlapped with NP init + MEMBAR.ALL.GPU ----
    emit(".Send_ToInv_tail:")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P1, PT, {Rt1[0]}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P5, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ULOP3.LUT UP1, {uScratch}, {uItLoopInd}, 0x1, URZ, 0xc0, !UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.GE.AND UP4, UPT, {uLastPntInd}, URZ, UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uCPrev4Ofs}, {uCDeltaH0} ;")
    emit(f"    [B------:R-:W-:Y:S01] UIMAD {uKangGrInd}, {uThrCnt}, {hex(half_group - 1)}, URZ ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uGrLoopCnt}, {hex(pair_cnt - 1)} ;")
    if pack12:
        emit(f"    [B------:R-:W-:Y:S01] UMOV {uGrInd}, {hex((pair_cnt - 1) * pair_bytes_blk)} ;")
    elif u32_coal:
        emit(f"    [B------:R-:W-:Y:S01] UMOV {uGrInd}, {hex((pair_cnt - 1) * 4 * 256)} ;")
    else:
        emit(f"    [B------:R-:W-:Y:S01] UMOV {uGrInd}, {hex((half_group - 1) * 2 * 256)} ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uMaskA}, {hex(1 << (half_group - 1))} ;")
    emit(f"    [B------:R-:W-:-:S05] MOV {NT_B[1]}, 0x0 ;")
    emit(f"    [B------:R5:W-:Y:S02] @P1 STG.E.EL.ELL2.256.STRONG.GPU [{V_yA[5]}.U32+{InvBase}+{hex(OFF_MBOX_OUT)}], {V_lamA[0]}, {V_lamA[4]}, 0xff ;")
    emit(f"    [B------:R-:W-:Y:S01] @UP1 UMOV {uCPrev4Ofs}, {uCDeltaH1} ;")
    emit(f"    [B------:R-:W-:Y:S01] @UP1 UMOV {uMaskA}, {hex(1 << (group_size - 1))} ;")
    emit(f"    [B------:R-:W-:Y:S01] @UP1 UIMAD {uKangGrInd}, {uThrCnt}, {hex(half_group)}, {uKangGrInd} ;")
    emit(f"    [B------:R-:W-:-:S04] @UP4 UIMAD {uTmpTmp0}, {uLastPntInd}, {uPartStrideDbl}, URZ ;")
    emit(f"    [B------:R-:W-:Y:S01] UIADD3 {uCPrev3Ofs}, UPT, UPT, {uCPrev4Ofs}, {uGrStride}, URZ ;")
    if group_size == 28:
        # Pair p=6 (X[12..13] / X[26..27]): BOTH are in L2 -> overlap L2 fetch BEFORE MEMBAR.ALL.GPU!
        emit(f"    [B----4-:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, -{uGrStride}, RZ ;")
        emit(f"    [B------:R4:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_xA[4]}, {V_xA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
        emit(f"    [B------:R4:W0:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_xB[4]}, {V_xB[0]}, [{dOfs}.U32+{L2Base}], 0xff ;")
        emit(f"    [B-----5:R-:W-:-:S06] MEMBAR.ALL.GPU ;")
        emit(f"    [B------:R5:W-:Y:S02] @P5 STG.E.EL.STRONG.GPU [{V_yA[0]}.U32+{InvBase}+{hex(OFF_QUEUE)}], {V_yA[3]} ;")
    else:
        lines.extend("    " + s for s in copy16_interleaved(V_xA, SaveRegs[11*8:12*8], V_xB, SaveRegs[10*8:11*8], guard="@P6", tail_stall=1))
        if fast_loop:
            emit(f"    [B------:R-:W-:Y:S01] UISETP.NE.AND UP0, UPT, {uGrLoopCnt}, URZ, UPT ;")
            emit(f"    [B------:R-:W-:Y:S01] UISETP.GT.AND UP3, UPT, {uGrLoopCnt}, 0x1, UPT ;")
            emit(f"    [B------:R-:W-:Y:S01] USHF.R.U32.HI {uMaskB}, URZ, 0x1, {uMaskA} ;")
        emit(f"    [B-----5:R-:W-:-:S06] MEMBAR.ALL.GPU ;")
        emit(f"    [B------:R5:W-:Y:S02] @P5 STG.E.EL.STRONG.GPU [{V_yA[0]}.U32+{InvBase}+{hex(OFF_QUEUE)}], {V_yA[3]} ;")
        emit(f"    [B----4-:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, -{uGrStride}, RZ ;")
        emit(f"    [B------:R4:W0:Y:S01] @!P6 LDG.E.EL.ELL2.256.STRONG.GPU {V_xA[4]}, {V_xA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
        emit(f"    [B------:R4:W0:Y:S02] @!P6 LDG.E.EL.ELL2.256.STRONG.GPU {V_xB[4]}, {V_xB[0]}, [{dOfs}.U32+{L2Base}], 0xff ;")

    # ======================== PAIR-TREE LOOP (p = pair_cnt-1 .. 0) ========================
    # Note: for GS=28, `p == 6` uses L2 EVEN WHEN P6==True (because SaveRegs only holds p=0..5)!
    # Use UP4 = (p < 6) & (!UP1) -> `in_save_reg`!
    #   - SaveX: `@UP4` (i.e. `p < 6` AND Half 0) uses BRXU.U .SaveX_AB; `@!UP4` uses STG to L2!
    #   - LoadX (next pair p-1, where uGrLoopCnt was ALREADY decremented to p-1!):
    #     Since next pair is `p-1 <= 5` ALWAYS (even from p=6 -> p-1=5!!), ALL next-pair loads in Half 0 ARE IN SaveRegs (`@P6`)!!
    #     WAIT A SECOND!! CHECK THAT!!
    #     - When `p=6` finishes and decrements `uGrLoopCnt` to `5`: `5 < 6` -> next pair (X[10..11]) IS IN `SaveRegs` (`@P6`)!!
    #     - When `p=5..1` finishes and decrements `uGrLoopCnt` to `4..0`: ALL ARE IN `SaveRegs` (`@P6`)!!
    #     - So `fc_r7` (next-pair LDG `@!P6`) AND `Post` (`@P6 BRXU.U .LoadX_AB`) NEED **ZERO CHANGE** FOR `GS=28`!!
    #     - ONLY `Step 7` (storing current pair `p`'s `newX`) needs to check `UP4 = (!UP1) & (p < 6)` (1 uniform instruction)!!
    #       On `p=6` (even in Half 0), `!UP4` is True -> writes `X[12], X[13]` to L2!
    #       On `p=5..0` in Half 0, `UP4` is True -> writes to `SaveRegs` via `BRXU.U .SaveX_AB`!
    # **OH!! MY!! GOD!! THAT IS SO CLEAN!!**
    emit(".np_pair_loop:")
    if not fast_loop:
        emit(f"    [B------:R-:W-:Y:S01] UISETP.NE.AND UP0, UPT, {uGrLoopCnt}, URZ, UPT ;") # UP0 = (p > 0)
        emit(f"    [B------:R-:W-:Y:S01] UISETP.GT.AND UP3, UPT, {uGrLoopCnt}, 0x1, UPT ;")  # UP3 = (p > 1)
        if group_size == 28:
            emit(f"    [B------:R-:W-:Y:S01] UISETP.LT.AND UP5, UPT, {uGrLoopCnt}, 0x6, !UP1 ;") # UP5 = Half0 & (p < 6) (UP4 = cold LastPnts!)
        emit(f"    [B------:R-:W-:-:S11] USHF.R.U32.HI {uMaskB}, URZ, 0x1, {uMaskA} ;")

    # 1. Step A1 (p > 0)
    emit(f"    [B------:R-:W-:Y:S01] BRA.U !UP0, .np_last_fa1 ;")
    fa1_r7 = [
        f"[B----4-:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, {uPartStride}, RZ ;",
        f"[B------:R4:W1:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_a[4]}, {V_a[0]}, [{dOfs}.U32+{L2Base}], 0xff ;",
    ]
    fa1_plop = copy8(V_inv, V_yB, tail_stall=5)
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_inv, V_a, V_yA, Rt1, V_inv, V_b, V_yB, Rt2, "np_fa1", cold,
        post_row7_lines=fa1_r7, post_plop_lines=fa1_plop, rare_ro=(V_yA, V_inv), first_wait="B-12-45"
    ))
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .np_after_fa1 ;")

    emit(".np_last_fa1:")
    c8_last = copy8(V_yA, V_inv, tail_stall=5)
    c8_last[0] = c8_last[0].replace("[B------:", "[B----45:")
    lines.extend("    " + s for s in c8_last)

    emit(".np_after_fa1:")
    # 2. Slimmed Prep (LOP3 P0/P1 before B0 + LS.reuse)
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P0, RZ, {LS}.reuse, {uMaskA}, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P1, RZ, {LS}, {uMaskB}, RZ, 0xc0, !PT ;")
    emit(f"    [B0-----:R-:W-:Y:S01] SGXT.U32 {jmpA}, {V_xA[0]}, 0x9 ;")
    emit(f"    [B------:R-:W-:-:S04] SGXT.U32 {jmpB}, {V_xB[0]}, 0x9 ;")
    emit(f"    [B------:R-:W-:Y:S01] MOV {idxXA}, {jmpA} ;")
    emit(f"    [B------:R-:W-:-:S05] MOV {idxXB}, {jmpB} ;")
    emit(f"    [B------:R-:W-:Y:S01] @P0 IADD3 {idxXA}, PT, PT, {idxXA}, {hex((48*1024)//16)}, RZ ;")
    emit(f"    [B------:R-:W-:-:S04] @P1 IADD3 {idxXB}, PT, PT, {idxXB}, {hex((48*1024)//16)}, RZ ;")
    lines.extend("    " + s for s in lds_jX_unpred(idxXA, idxXB, Rt1[0:8], Rt2[0:8], "W3"))
    sub_dx, corr_dx, _ = emit_2way_submod_ops(Rt1[0:8], V_xA, V_lamA, Rt2[0:8], V_xB, V_lamB, ("P0","P1"), ("P3","P4"))
    sub2_add = emit_2way_2p_sub2_ops(V_xA, Rt1[0:8], V_xA, NT_A[0], V_xB, Rt2[0:8], V_xB, NT_B[0], ("P1","P2"), ("P4","P5"))
    sch_prep, _ = exact_schedule(sub_dx + sub2_add + corr_dx, apply_reuse=True, tail_stall=5)
    sch_prep[0] = sch_prep[0].replace("[B------:", "[B---3--:")
    lines.extend("    " + s for s in sch_prep)

    # 3. Step A2
    fa2_r7 = [
        f"[B----4-:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, {uYPrevOfs}, RZ ;",
        f"[B------:R4:W2:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_lamA[4]}, {V_lamA[0]}, [{dOfs}.U32+{L2Base}], 0xff ;",
    ]
    fa2_plop = [
        f"[B-1----:R-:W-:Y:S01] LOP3.LUT P3, RZ, {V_a[0]}, 0x1, RZ, 0xc0, !PT ;",
        f"[B------:R-:W-:Y:S01] MOV {TmpA}, {idxXA} ;",
        f"[B----4-:R-:W-:-:S05] MOV {dOfs}, {idxXB} ;",
    ]
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_yA, V_lamB, V_yB, Rt1, V_yA, V_lamA, V_b, Rt2, "np_fa2", cold,
        post_row7_lines=fa2_r7, post_plop_lines=fa2_plop
    ))
    assert cold[-1].endswith("BRA.U .ret_ov2_np_fa2 ;")
    cold.insert(-1, f"    [B------:R-:W-:-:S13] LOP3.LUT P3, RZ, {V_a[0]}, 0x1, RZ, 0xc0, !PT ;")

    # 4. Slimmed LDS jPntY (LOP3 P2 hoisted above @P3 + LDS V_lamB -> crushes S13!)
    emit(f"    [B--2---:R-:W-:Y:S01] LOP3.LUT P2, RZ, {V_lamA[0]}, 0x1, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] @P3 IADD3 {TmpA}, PT, PT, {TmpA}, {hex(32*JMP_CNT//16)}, RZ ;")
    emit(f"    [B------:R-:W-:-:S04] @P3 IADD3 {jmpA}, PT, PT, {jmpA}, {hex(INV_FLAG)}, RZ ;")
    emit(f"    [B------:R-:W3:Y:S01] LDS.128 {V_lamB[0]}, [{TmpA}.X16+{hex(32*JMP_CNT)}] ;")
    emit(f"    [B------:R-:W3:-:S06] LDS.128 {V_lamB[4]}, [{TmpA}.X16+{hex(48*JMP_CNT)}] ;")
    emit(f"    [B------:R-:W-:Y:S01] @P2 IADD3 {dOfs}, PT, PT, {dOfs}, {hex(32*JMP_CNT//16)}, RZ ;")
    emit(f"    [B------:R-:W-:-:S04] @P2 IADD3 {jmpB}, PT, PT, {jmpB}, {hex(INV_FLAG)}, RZ ;")
    emit(f"    [B------:R-:W3:Y:S01] LDS.128 {V_yA[0]}, [{dOfs}.X16+{hex(32*JMP_CNT)}] ;")
    emit(f"    [B------:R-:W3:Y:S02] LDS.128 {V_yA[4]}, [{dOfs}.X16+{hex(48*JMP_CNT)}] ;")

    # 5. Fused SubMod dy + FusedB (Row 7 uses Compact-C uCPrev4Ofs / uCPrev3Ofs + xOfs.reuse!)
    sub_dy, _, cp_dy = emit_2way_submod_ops(V_lamB, V_a, V_a, V_yA, V_lamA, V_yA)
    fb_r7 = [
        f"[B------:R-:W-:Y:S01] BRA.U !UP0, .sk_fb_pfx ;",
        f"[B------:R-:W-:Y:S01] BRA.U !UP3, .fb_pfx_y1 ;",
        f"[B----4-:R-:W-:Y:S01] IADD3 {dOfs}, PT, PT, {xOfs}.reuse, {uCPrev4Ofs}, RZ ;",
        f"[B------:R-:W-:-:S05] IADD3 {TmpA}, PT, PT, {xOfs}, {uCPrev3Ofs}, RZ ;",
        f"[B------:R4:W1:Y:S01] {c_ldg_op} {V_a[4]}, {V_a[0]}, [{dOfs}.U32+{L2Base}], 0xff ;",
        f"[B------:R4:W2:Y:S02] {c_ldg_op} {V_b[4]}, {V_b[0]}, [{TmpA}.U32+{L2Base}], 0xff ;",
        f"[B------:R-:W-:Y:S01] BRA.U .sk_fb_pfx ;",
        ".fb_pfx_y1:",
        f"[B----4-:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, {uYPrev2Ofs}, RZ ;",
        f"[B------:R4:W1:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_a[4]}, {V_a[0]}, [{dOfs}.U32+{L2Base}], 0xff ;",
        ".sk_fb_pfx:",
    ]
    fb_plop = [
        f"[B------:R-:W-:Y:S01] UIMAD {uCallB0}, {uGrLoopCnt}, 0x110, URZ ;",
        f"[B----4-:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, -{uGrStride}, RZ ;",
        f"[B------:R-:W-:-:S06] UIADD3 {uRetB0}, UPT, UPT, -{uCallB0}, __REL__(.after_sx_ab, .SaveX_AB), URZ ;",
    ]
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_a, V_yB, V_lamB, Rt1, V_yA, V_b, V_lamA, Rt2, "np_fb", cold,
        pre_ops=sub_dy, corr_pair=cp_dy, post_row7_lines=fb_r7, post_plop_lines=fb_plop,
        first_wait="B---3--"
    ))

    # 6. 2-Way Fast-Fold SqrAddMod256
    sqr_plop = lds_jX_unpred(idxXA, idxXB, V_xA, V_xB, "W3") + [
        f"[B------:R-:W-:Y:S01] IADD3 {Rt1[0]}, PT, PT, {gID}, {uKangGrInd}, RZ ;",
    ]
    lines.extend("    " + s for s in gen_2way_sqraddmod(
        V_lamB, V_yA, Rt1, V_xA, NT_A, V_lamA, V_yB, Rt2, V_xB, NT_B, "np_sqr", cold,
        post_plop_lines=sqr_plop
    ))

    # 7. Store newX (GS=28: p=6 writes L2 via !UP5, p=5..0 Half 0 writes SaveRegs via UP5!) + Cold LastPnts X + Cold DP Skip
    if group_size == 28:
        emit(f"    [B------:R-:W-:Y:S01] BRA.U !UP5, .do_stgx_28 ;")
        emit(f"    [B------:R-:W-:-:S01] BRXU.U {uCallB}, .SaveX_AB ;")
        emit(".do_stgx_28:")
        emit(f"    [B------:R5:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{xOfs}.U32+{L2Base}], {V_yA[0]}, {V_yA[4]}, 0xff ;")
        emit(f"    [B------:R5:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {V_yB[0]}, {V_yB[4]}, 0xff ;")
        emit(".after_sx_ab:")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P4, RZ, {V_yA[7]}, {uDP_Mask}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P5, RZ, {V_yB[7]}, {uDP_Mask}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P2, RZ, {jmpA}, {hex(INV_FLAG)}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P3, RZ, {jmpB}, {hex(INV_FLAG)}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {TmpB}, {V_yA[0]} ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {TmpE}, {V_yB[0]} ;")
        emit(f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P4, P5, PT, 0xC0, 0x0 ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {TmpA}, {idxXA} ;")
        emit(f"    [B------:R-:W-:-:S07] MOV {Rt1[6]}, {idxXB} ;")
    elif fast_loop:
        # Zero-stall Step 7: hoist LOP3 P4/P5/P2/P3 + MOVs + PLOP3 P0 BEFORE STG / SaveX_AB!
        # Guard latencies on BOTH @P6 (SaveX_AB = 17 insts) and @!P6 (1+2+4+1+1+4 = 13 cy) >= 13 cy!
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P4, RZ, {V_yA[7]}, {uDP_Mask}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P5, RZ, {V_yB[7]}, {uDP_Mask}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P2, RZ, {jmpA}, {hex(INV_FLAG)}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P3, RZ, {jmpB}, {hex(INV_FLAG)}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {TmpB}, {V_yA[0]} ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {TmpE}, {V_yB[0]} ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {TmpA}, {idxXA} ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {Rt1[6]}, {idxXB} ;")
        emit(f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P4, P5, PT, 0xC0, 0x0 ;")
        emit(f"    [B------:R5:W-:Y:S01] @!P6 STG.E.EL.ELL2.256.STRONG.GPU [{xOfs}.U32+{L2Base}], {V_yA[0]}, {V_yA[4]}, 0xff ;")
        emit(f"    [B------:R5:W-:Y:S02] @!P6 STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {V_yB[0]}, {V_yB[4]}, 0xff ;")
        emit(f"    [B------:R-:W-:-:S04] @P6 BRXU.U {uCallB}, .SaveX_AB ;")
        emit(".after_sx_ab:")
    else:
        emit(f"    [B------:R5:W-:Y:S01] @!P6 STG.E.EL.ELL2.256.STRONG.GPU [{xOfs}.U32+{L2Base}], {V_yA[0]}, {V_yA[4]}, 0xff ;")
        emit(f"    [B------:R5:W-:Y:S01] @!P6 STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {V_yB[0]}, {V_yB[4]}, 0xff ;")
        emit(f"    [B------:R-:W-:-:S01] @P6 BRXU.U {uCallB}, .SaveX_AB ;")
        emit(".after_sx_ab:")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P4, RZ, {V_yA[7]}, {uDP_Mask}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P5, RZ, {V_yB[7]}, {uDP_Mask}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P2, RZ, {jmpA}, {hex(INV_FLAG)}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P3, RZ, {jmpB}, {hex(INV_FLAG)}, RZ, 0xc0, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {TmpB}, {V_yA[0]} ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {TmpE}, {V_yB[0]} ;")
        emit(f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P4, P5, PT, 0xC0, 0x0 ;")
        emit(f"    [B------:R-:W-:Y:S01] MOV {TmpA}, {idxXA} ;")
        emit(f"    [B------:R-:W-:-:S07] MOV {Rt1[6]}, {idxXB} ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U UP4, .cold_lpx ;")
    emit(".ret_lpx:")
    emit(f"    [B---3--:R-:W-:Y:S01] @!P2 IADD3 {TmpA}, PT, PT, {TmpA}, {hex(32*JMP_CNT//16)}, RZ ;")
    emit(f"    [B------:R-:W-:-:S04] @!P3 IADD3 {Rt1[6]}, PT, PT, {Rt1[6]}, {hex(32*JMP_CNT//16)}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.CONV P0, ~URZ, .after_dp ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .cold_dp_handler ;")
    emit(".after_dp:")

    cold.extend([
        ".cold_lpx:",
        f"    [B----45:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, -{uGrStride}, RZ ;",
        f"    [B------:R-:W-:Y:S01] IADD3 {Rt1[2]}, PT, PT, {xOfs}, {uTmpTmp0}, RZ ;",
        f"    [B------:R-:W-:-:S05] IADD3 {Rt1[3]}, PT, PT, {dOfs}, {uTmpTmp0}, RZ ;",
        f"    [B------:R5:W-:Y:S01] STG.E.NA.EFL2.256.STRONG.GPU [{Rt1[2]}.U32+{LastPntsBase}], {V_yA[0]}, {V_yA[4]}, 0xff ;",
        f"    [B------:R5:W-:Y:S02] STG.E.NA.EFL2.256.STRONG.GPU [{Rt1[3]}.U32+{LastPntsBase}], {V_yB[0]}, {V_yB[4]}, 0xff ;",
        f"    [B------:R-:W-:Y:S01] BRA.U .ret_lpx ;",
        ".cold_dp_handler:",
        f"    [B------:R-:W-:-:S04] IADD3 {Rt1[1]}, PT, PT, {Rt1[0]}, -{uThrCnt}, RZ ;",
        f"    [B------:R-:W-:Y:S01] IMAD {Rt1[4]}, {Rt1[0]}, 0x4, RZ ;",
        f"    [B------:R-:W-:-:S04] IMAD {Rt1[5]}, {Rt1[1]}, 0x4, RZ ;",
        f"    [B------:R-:W-:-:S04] MOV {Rt1[7]}, 0x1 ;",
        f"    [B------:R-:W0:Y:S01] @!P4 ATOMG.E.ADD.EL.STRONG.GPU PT, {Rt1[4]}, [{Rt1[4]}.U32+{DPTableBase}], {Rt1[7]} ;",
        f"    [B------:R-:W0:Y:S02] @!P5 ATOMG.E.ADD.EL.STRONG.GPU PT, {Rt1[5]}, [{Rt1[5]}.U32+{DPTableBase}], {Rt1[7]} ;",
        f"    [B0-----:R-:W-:-:S05] @!P4 VIMNMX.U32 {Rt1[4]}, {Rt1[4]}, {hex(DPTABLE_MAX_CNT-1)}, PT ;",
        f"    [B------:R-:W-:-:S05] @!P5 VIMNMX.U32 {Rt1[5]}, {Rt1[5]}, {hex(DPTABLE_MAX_CNT-1)}, PT ;",
        f"    [B------:R-:W-:-:S05] @!P4 IMAD {Rt1[0]}, {Rt1[0]}, {hex(DPTABLE_MAX_CNT)}, {Rt1[4]} ;",
        f"    [B------:R-:W-:-:S05] @!P5 IMAD {Rt1[1]}, {Rt1[1]}, {hex(DPTABLE_MAX_CNT)}, {Rt1[5]} ;",
        f"    [B------:R-:W-:-:S05] @!P4 IMAD {Rt1[0]}, {Rt1[0]}, 0x10, RZ ;",
        f"    [B------:R-:W-:-:S05] @!P5 IMAD {Rt1[1]}, {Rt1[1]}, 0x10, RZ ;",
        f"    [B------:R5:W-:Y:S01] @!P4 STG.E.NA.128.STRONG.GPU [{Rt1[0]}.U32+{DPTableBaseB}], {V_yA[0]} ;",
        f"    [B------:R5:W-:Y:S02] @!P5 STG.E.NA.128.STRONG.GPU [{Rt1[1]}.U32+{DPTableBaseB}], {V_yB[0]} ;",
        f"    [B------:R-:W-:Y:S01] @!P4 IADD3 {jmpA}, PT, PT, {jmpA}, {hex(DP_FLAG)}, RZ ;",
        f"    [B------:R-:W-:-:S04] @!P5 IADD3 {jmpB}, PT, PT, {jmpB}, {hex(DP_FLAG)}, RZ ;",
        f"    [B------:R-:W-:Y:S01] BRA.U .after_dp ;",
    ])

    # 8. LDS -jPntY + slimmed sub_fc + FusedC
    emit(f"    [B------:R-:W3:Y:S01] LDS.128 {Rt1[12]}, [{TmpA}.X16+{hex(32*JMP_CNT)}] ;")
    emit(f"    [B------:R-:W3:Y:S01] LDS.128 {Rt1[16]}, [{TmpA}.X16+{hex(48*JMP_CNT)}] ;")
    emit(f"    [B------:R-:W3:Y:S01] LDS.128 {Rt2[12]}, [{Rt1[6]}.X16+{hex(32*JMP_CNT)}] ;")
    emit(f"    [B------:R-:W3:Y:S02] LDS.128 {Rt2[16]}, [{Rt1[6]}.X16+{hex(48*JMP_CNT)}] ;")
    sub_fc, _, cp_fc = emit_2way_submod_ops(V_xA, V_yA, V_xA, V_xB, V_yB, V_xB, ("P1","P2"), ("P4","P5"))
    sch_sub_fc, _ = exact_schedule(sub_fc, apply_reuse=False, tail_stall=1)
    lines.extend("    " + s for s in sch_sub_fc)
    emit(f"    [B------:R-:W-:Y:S01] MOV {idxXA}, 0xff000000 ;")
    emit(f"    [B------:R-:W-:Y:S01] MOV {idxXB}, 0xff000000 ;")
    emit(f"    [B------:R-:W-:-:S10] UIADD3 {uGrLoopCnt}, UPT, UPT, {uGrLoopCnt}, -0x1, URZ ;")

    fc_r7 = [
        f"[B----4-:R-:W-:-:S04] IADD3 {xOfs}, PT, PT, {xOfs}, -{uTwoGrStride}, RZ ;",
        f"[B------:R-:W-:Y:S01] BRA.U !UP0, .sk_fc_pfx ;",
        f"[B------:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, -{uGrStride}, RZ ;",
        f"[B------:R4:W0:Y:S01] @!P6 LDG.E.EL.ELL2.256.STRONG.GPU {V_xA[4]}, {V_xA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;",
        f"[B------:R4:W0:Y:S02] @!P6 LDG.E.EL.ELL2.256.STRONG.GPU {V_xB[4]}, {V_xB[0]}, [{dOfs}.U32+{L2Base}], 0xff ;",
        ".sk_fc_pfx:",
    ]
    fc_plop = [
        f"[B----4-:R-:W-:Y:S01] IADD3 {Rt1[4]}, PT, PT, {xOfs}, {uTwoGrStride}, RZ ;",
        f"[B------:R-:W-:Y:S01] SGXT.U32 {Rt1[0]}, {jmpA}, 0xa ;",
        f"[B------:R-:W-:Y:S01] SGXT.U32 {Rt1[1]}, {jmpB}, 0xa ;",
        f"[B------:R-:W-:Y:S01] SGXT.U32 {TmpA}, {gID}, 0x8 ;",
        f"[B------:R-:W-:-:S04] IADD3 {Rt1[4]}, PT, PT, {Rt1[4]}, {uPartStride}, RZ ;",
        f"[B------:R-:W-:-:S04] IADD3 {dOfs}, PT, PT, {Rt1[4]}, -{uGrStride}, RZ ;",
    ]
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_xA, V_lamB, V_yA, Rt1, V_xB, V_lamA, V_yB, Rt2, "np_fc", cold,
        add1=Rt1[12:20], add2=Rt2[12:20], corr_pair=cp_fc,
        post_row7_lines=fc_r7, post_plop_lines=fc_plop, first_wait="B---3-5"
    ))

    # 9. Zero-Bubble Interleaved 2-Way Post (with cold LastPnts Y + optional zero-bubble STG.E.EF.U16!)
    emit(f"    [B------:R5:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{Rt1[4]}.U32+{L2Base}], {V_yA[0]}, {V_yA[4]}, 0xff ;")
    emit(f"    [B------:R5:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {V_yB[0]}, {V_yB[4]}, 0xff ;")
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P0, RZ, {LS}.reuse, {uMaskA}, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P4, RZ, {LS}, {uMaskB}, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P2, RZ, {V_yA[0]}, 0x1, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P5, RZ, {V_yB[0]}, 0x1, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.GE.AND {'UP2' if fast_loop else 'UP0'}, UPT, {uGrLoopCnt}, URZ, UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] UIMAD {uCallB0}, {uGrLoopCnt}, 0x110, URZ ;")
    if u32_coal:
        # Coalesced 128-byte 32-bit JumpsList: offset = uGrInd + tid * 4 (1 single IADD3/SHF!)
        emit(f"    [B------:R-:W-:-:S04] SHF.L.U32 {TmpA}, {TmpA}, 0x2, RZ ;")
        emit(f"    [B------:R-:W-:-:S04] IADD3 {TmpA}, PT, PT, {TmpA}, {uGrInd}, RZ ;")
    elif not pack12:
        emit(f"    [B------:R-:W-:-:S05] IADD3 {TmpA}, PT, PT, {TmpA}, {uGrInd}, {TmpA} ;")
        if use_ef_stg:
            emit(f"    [B------:R-:W-:-:S04] IADD3 {TmpA}, PT, PT, {TmpA}, -0x200, RZ ;")
        else:
            emit(f"    [B------:R-:W-:-:S04] IADD3 {Rt1[7]}, PT, PT, {TmpA}, -0x200, RZ ;")
    else:
        # Hoisted zero-stall pack12: fire LDS.64 (tid_off -> Rt1[6], sh_r -> Rt1[7]) 15+ cy early on W2!
        emit(f"    [B------:R-:W-:-:S04] SHF.L.U32 {TmpA}, {TmpA}, 0x3, RZ ;")
        emit(f"    [B------:R-:W2:Y:S01] LDS.64 {Rt1[6]}, [{TmpA}+0x18000] ;")
    emit(f"    [B------:R-:W-:Y:S01] @!P0 SGXT.U32 {idxXA}, {TmpB}, 0x9 ;")
    emit(f"    [B------:R-:W-:-:S04] @!P4 SGXT.U32 {idxXB}, {TmpE}, 0x9 ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U UP4, .cold_lpy ;")
    emit(".ret_lpy:")
    emit(f"    [B------:R-:W-:Y:S01] @!P2 IADD3 {idxXA}, PT, PT, {idxXA}, {hex(INV_FLAG)}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] @!P5 IADD3 {idxXB}, PT, PT, {idxXB}, {hex(INV_FLAG)}, RZ ;")
    if (not pack12) and use_ef_stg:
        # Interleave 64-bit JumpsList addr calc (P1 is 100% free!) into existing S01 ops -> ZERO extra cycles!
        emit(f"    [B------:R-:W-:Y:S01] IADD3 {Rt1[6]}, P1, PT, {TmpA}, UR42, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] @P0 LOP3.LUT {LS}, {LS}, {uMaskA}, RZ, 0x30, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] @P0 IADD3 {jmpA}, PT, PT, {jmpA}, {hex(JMP2_FLAG)}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] @P4 IADD3 {jmpB}, PT, PT, {jmpB}, {hex(JMP2_FLAG)}, RZ ;")
    if (not pack12) and use_ef_stg:
        emit(f"    [B------:R-:W-:Y:S01] IADD3.X {Rt1[7]}, PT, PT, RZ, UR43, RZ, P1, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P2, PT, {idxXA}, {Rt1[0]}, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P3, PT, {idxXB}, {Rt1[1]}, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] @P4 LOP3.LUT {LS}, {LS}, {uMaskB}, RZ, 0x30, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] UIADD3 {uKangGrInd}, UPT, UPT, {uKangGrInd}, -{uTwoThrCnt}, URZ ;")

    if u32_coal:
        # Pack (jmpB | (jmpA << 16)) -> 1x coalesced 128-byte STG.E.NA!
        # Guard latencies verified: ISETP P2 -> @P2 LOP3 = 1+1+1+1+1+7+1 = 13 cy >= 13!
        # LOP3 Rt1[5] -> STG = 1+3+1+1 = 6 cy >= 5!
        emit(f"    [B------:R-:W-:Y:S01] SHF.L.U32 {Rt1[5]}, {jmpA}, 0x10, RZ ;")
        emit(f"    [B------:R-:W-:Y:S01] UIADD3 {uGrInd}, UPT, UPT, {uGrInd}, -{hex(4*256)}, URZ ;")
        emit(f"    [B------:R-:W-:-:S07] UIADD3 {uRetB0}, UPT, UPT, -{uCallB0}, __REL__(.np_pair_loop, .LoadX_AB), URZ ;")
        emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT {Rt1[5]}, {Rt1[5]}, {jmpB}, RZ, 0xfc, !PT ;")
        if use_ef_stg:
            emit(f"    [B------:R-:W-:Y:S01] IADD3 {Rt1[6]}, P1, PT, {TmpA}, UR42, RZ ;")
        emit(f"    [B------:R-:W-:-:S03] @P2 LOP3.LUT {LS}, {LS}, {uMaskA}, RZ, 0xfc, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] USHF.R.U32.HI {uMaskA}, URZ, 0x2, {uMaskA} ;")
        emit(f"    [B------:R-:W-:Y:S01] @P3 LOP3.LUT {LS}, {LS}, {uMaskB}, RZ, 0xfc, !PT ;")
        if use_ef_stg:
            emit(f"    [B------:R-:W-:-:S05] IADD3.X {Rt1[7]}, PT, PT, RZ, UR43, RZ, P1, !PT ;")
            emit(f"    [B------:R4:W-:Y:S02] STG.E.EF desc[UR0][{Rt1[6]}.64], {Rt1[5]} ;")
        else:
            emit(f"    [B------:R4:W-:Y:S02] STG.E.NA [{TmpA}.U32+{JumpsListBase}], {Rt1[5]} ;")
    elif not pack12:
        if use_ef_stg:
            emit(f"    [B------:R4:W-:Y:S01] STG.E.EF.U16 desc[UR0][{Rt1[6]}.64+0x200], {jmpA} ;")
            emit(f"    [B------:R4:W-:Y:S01] STG.E.EF.U16 desc[UR0][{Rt1[6]}.64], {jmpB} ;")
        else:
            emit(f"    [B------:R4:W-:Y:S01] STG.E.NA.U16.STRONG.GPU [{TmpA}.U32+{JumpsListBase}], {jmpA} ;")
            emit(f"    [B------:R4:W-:Y:S01] STG.E.NA.U16.STRONG.GPU [{Rt1[7]}.U32+{JumpsListBase}], {jmpB} ;")
        emit(f"    [B------:R-:W-:Y:S01] UIADD3 {uGrInd}, UPT, UPT, {uGrInd}, -{hex(2*2*256)}, URZ ;")
        if fast_loop:
            emit(f"    [B------:R-:W-:Y:S01] UIADD3 {uRetB0}, UPT, UPT, -{uCallB0}, __REL__(.np_pair_loop, .LoadX_AB), URZ ;")
            emit(f"    [B------:R-:W-:Y:S01] UISETP.NE.AND UP0, UPT, {uGrLoopCnt}, URZ, UPT ;")
            emit(f"    [B------:R-:W-:-:S05] UISETP.GT.AND UP3, UPT, {uGrLoopCnt}, 0x1, UPT ;")
            emit(f"    [B------:R-:W-:-:S03] @P2 LOP3.LUT {LS}, {LS}, {uMaskA}, RZ, 0xfc, !PT ;")
            emit(f"    [B------:R-:W-:Y:S01] USHF.R.U32.HI {uMaskA}, URZ, 0x2, {uMaskA} ;")
            emit(f"    [B------:R-:W-:-:S03] @P3 LOP3.LUT {LS}, {LS}, {uMaskB}, RZ, 0xfc, !PT ;")
            emit(f"    [B------:R-:W-:Y:S02] USHF.R.U32.HI {uMaskB}, URZ, 0x1, {uMaskA} ;")
        else:
            emit(f"    [B------:R-:W-:-:S07] UIADD3 {uRetB0}, UPT, UPT, -{uCallB0}, __REL__(.np_pair_loop, .LoadX_AB), URZ ;")
            emit(f"    [B------:R-:W-:-:S03] @P2 LOP3.LUT {LS}, {LS}, {uMaskA}, RZ, 0xfc, !PT ;")
            emit(f"    [B------:R-:W-:Y:S01] USHF.R.U32.HI {uMaskA}, URZ, 0x2, {uMaskA} ;")
            emit(f"    [B------:R-:W-:Y:S02] @P3 LOP3.LUT {LS}, {LS}, {uMaskB}, RZ, 0xfc, !PT ;")
    else:
        # Zero-bubble pipelined pack12: hide SHFL.DOWN (W3) behind LS/UIADD3/addr/shift ops!
        # jmpB & jmpA were written >= 4 cy ago -> SHF.L immediately!
        emit(f"    [B------:R-:W-:-:S04] SHF.L.U32 {Rt1[5]}, {jmpB}, 0xc, RZ ;")
        emit(f"    [B------:R-:W-:-:S04] LOP3.LUT {Rt1[5]}, {Rt1[5]}, {jmpA}, RZ, 0xfc, !PT ;")
        emit(f"    [B------:R-:W3:Y:S01] SHFL.DOWN PT, {Rt1[3]}, {Rt1[5]}, 0x1, 0x1f ;")
        # Hide SHFL.DOWN latency (~20 cy) behind independent LS/UR/addr/shift work!
        emit(f"    [B--2---:R-:W-:Y:S01] IADD3 {TmpA}, PT, PT, {Rt1[6]}, {uGrInd}, RZ ;")
        emit(f"    [B------:R-:W-:Y:S01] IADD3 {Rt1[6]}, PT, PT, -{Rt1[7]}, 0x18, RZ ;")
        emit(f"    [B------:R-:W-:Y:S01] ISETP.NE.AND P0, PT, {Rt1[7]}, 0x18, PT ;")
        emit(f"    [B------:R-:W-:Y:S01] SHF.R.U32.HI {Rt1[5]}, RZ, {Rt1[7]}, {Rt1[5]} ;")
        emit(f"    [B------:R-:W-:Y:S01] UIADD3 {uGrInd}, UPT, UPT, {uGrInd}, -{hex(pair_bytes_blk)}, URZ ;")
        emit(f"    [B------:R-:W-:Y:S01] UIADD3 {uRetB0}, UPT, UPT, -{uCallB0}, __REL__(.np_pair_loop, .LoadX_AB), URZ ;")
        emit(f"    [B------:R-:W-:Y:S01] @P2 LOP3.LUT {LS}, {LS}, {uMaskA}, RZ, 0xfc, !PT ;")
        emit(f"    [B------:R-:W-:Y:S01] USHF.R.U32.HI {uMaskA}, URZ, 0x2, {uMaskA} ;")
        emit(f"    [B------:R-:W-:Y:S01] @P3 LOP3.LUT {LS}, {LS}, {uMaskB}, RZ, 0xfc, !PT ;")
        emit(f"    [B---3--:R-:W-:-:S04] SHF.L.U32 {Rt1[3]}, {Rt1[3]}, {Rt1[6]}, RZ ;")
        emit(f"    [B------:R-:W-:-:S05] LOP3.LUT {Rt1[5]}, {Rt1[5]}, {Rt1[3]}, RZ, 0xfc, !PT ;")
        if use_ef_stg:
            emit(f"    [B------:R-:W-:Y:S01] IADD3 {Rt1[6]}, P1, PT, {TmpA}, UR42, RZ ;")
            emit(f"    [B------:R-:W-:-:S05] IADD3.X {Rt1[7]}, PT, PT, RZ, UR43, RZ, P1, !PT ;")
            emit(f"    [B------:R4:W-:Y:S02] @P0 STG.E.EF desc[UR0][{Rt1[6]}.64], {Rt1[5]} ;")
        else:
            emit(f"    [B------:R4:W-:Y:S02] @P0 STG.E.NA [{TmpA}.U32+{JumpsListBase}], {Rt1[5]} ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U !{'UP2' if fast_loop else 'UP0'}, .np_done ;")
    emit(f"    [B------:R-:W-:Y:S01] @P6 BRXU.U {uCallB}, .LoadX_AB ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .np_pair_loop ;")

    cold.extend([
        ".cold_lpy:",
        f"    [B------:R-:W-:Y:S01] IADD3 {Rt1[2]}, PT, PT, {Rt1[4]}, {uTmpTmp0}, RZ ;",
        f"    [B------:R-:W-:-:S05] IADD3 {Rt1[3]}, PT, PT, {dOfs}, {uTmpTmp0}, RZ ;",
        f"    [B------:R5:W-:Y:S01] STG.E.NA.EFL2.256.STRONG.GPU [{Rt1[2]}.U32+{LastPntsBase}], {V_yA[0]}, {V_yA[4]}, 0xff ;",
        f"    [B------:R5:W-:Y:S02] STG.E.NA.EFL2.256.STRONG.GPU [{Rt1[3]}.U32+{LastPntsBase}], {V_yB[0]}, {V_yB[4]}, 0xff ;",
        f"    [B------:R-:W-:Y:S01] BRA.U .ret_lpy ;",
    ])

    # Put LoadX_AB & SaveX_AB RIGHT NEXT TO .np_done (hot I-cache!)
    emit(".LoadX_AB:")
    for p in range(6):
        lines.extend("    " + s for s in copy16_interleaved(
            V_xA, SaveRegs[8*(2*p+1):8*(2*p+2)], V_xB, SaveRegs[8*(2*p):8*(2*p+1)], tail_stall=1
        ))
        emit(f"    [B------:R-:W-:Y:S01] BRXU.U {uRetB} ;")

    emit(".SaveX_AB:")
    for p in range(6):
        lines.extend("    " + s for s in copy16_interleaved(
            SaveRegs[8*(2*p+1):8*(2*p+2)], V_yA, SaveRegs[8*(2*p):8*(2*p+1)], V_yB, tail_stall=1
        ))
        emit(f"    [B------:R-:W-:Y:S01] BRXU.U {uRetB} ;")

    emit(".np_done:")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.LT.AND UP0, UPT, {uItLoopInd}, {IterCnt}, UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] ULOP3.LUT UP1, {uScratch}, {uItLoopInd}, 0x1, URZ, 0xc0, !UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] UIMAD.WIDE {JumpsListBase}, {uOne}, {hex(half_step_bytes_blk)}, {JumpsListBase} ;")
    emit(f"    [B------:R-:W-:-:S08] UIADD3 {uItLoopInd}, UPT, UPT, {uItLoopInd}, 0x1, URZ ;")
    emit(f"    [B----45:R-:W-:Y:S01] @UP1 UIADD3 {uLastPntInd}, UPT, UPT, {uLastPntInd}, 0x1, URZ ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U UP0, .iter_loop_beg ;")

    # ---- Producer epilogue ----
    emit(f"    [B------:R-:W-:-:S06] SGXT.U32 {jmpA}, {gID}, 0x5 ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P0, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:-:S05] MOV {TmpA}, 0x1 ;")
    emit(f"    [B------:R4:W-:Y:S02] @P0 REDG.E.ADD.EL.STRONG.GPU [RZ.U32+{InvBase}+0x100], {TmpA} ;")
    emit(f"    [B----4-:R-:W-:-:S02] NOP ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {xOfs}, {gID}, 0x20, RZ ;")
    for k in range(12):
        emit(f"    [B------:R4:W-:Y:S02] STG.E.NA.ELL2.256.STRONG.GPU [{xOfs}.U32+{L2Base}], {SaveRegs[8*k]}, {SaveRegs[8*k+4]}, 0xff ;")
        if k < 11:
            emit(f"    [B----4-:R-:W-:-:S05] IADD3 {xOfs}, PT, PT, {xOfs}, {uGrStride}, RZ ;")
    emit(f"    [B----4-:R-:W-:-:S05] IMAD {yOfs}, {gID}, 0x4, RZ ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E [{yOfs}.U32+{L1S2Base}], {LS} ;")
    emit(f"    [B----4-:R-:W-:-:S05] EXIT ;")

    # ---- Prolog-only Send_ToInv ----
    emit(".Send_ToInv_prolog:")
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S0{'2' if k==7 else '1'}] SHFL.BFLY PT, {EightSaveC[k]}, {V_lamA[k]}, 0x1, 0x1f ;")
    lines.extend("    " + s for s in gen_single_mulmod_v4(EightSaveC, V_lamA, V_xB, Rt1, "ptx1", cold, first_wait="B0-----"))
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S0{'2' if k==7 else '1'}] SHFL.BFLY PT, {EightSaveB[k]}, {V_xB[k]}, 0x2, 0x1f ;")
    lines.extend("    " + s for s in gen_single_mulmod_v4(EightSaveB, V_xB, V_lamB, Rt1, "ptx2", cold, first_wait="B0-----"))
    emit(f"    [B------:R-:W-:-:S06] SGXT.U32 {jmpA}, {gID}, 0x5 ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P5, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:-:S05] MOV {TmpA}, 0x1 ;")
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S0{'2' if k==7 else '1'}] SHFL.BFLY PT, {EightSaveA[k]}, {V_lamB[k]}, 0x4, 0x1f ;")
    emit(f"    [B------:R-:W2:Y:S02] @P5 ATOMG.E.ADD.EL.STRONG.GPU PT, {V_yA[0]}, [RZ.U32+{InvBase}+0x80], {TmpA} ;")
    lines.extend("    " + s for s in gen_single_mulmod_v4(EightSaveA, V_lamB, V_lamA, Rt1, "ptx3", cold, first_wait="B0-----"))
    emit(f"    [B------:R-:W-:Y:S01] SGXT.U32 {Rt1[0]}, {jmpA}, 0x3 ;")
    emit(f"    [B------:R-:W-:-:S05] SHF.R.U32.HI {V_yA[2]}, RZ, 0x5, {gID} ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P1, PT, {Rt1[0]}, RZ, PT ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {V_yA[5]}, {V_yA[2]}, 0x80, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {V_yA[5]}, {jmpA}, 0x4, {V_yA[5]} ;")
    emit(f"    [B------:R4:W-:Y:S02] @P1 STG.E.EL.ELL2.256.STRONG.GPU [{V_yA[5]}.U32+{InvBase}+{hex(OFF_MBOX_OUT)}], {V_lamA[0]}, {V_lamA[4]}, 0xff ;")
    emit(f"    [B----4-:R-:W-:-:S03] NOP ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P5, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B--2---:R-:W-:-:S05] @P5 SHF.R.U32.HI {V_yA[1]}, RZ, 0xf, {V_yA[0]} ;")
    emit(f"    [B------:R-:W-:-:S05] @P5 SGXT.U32 {V_yA[0]}, {V_yA[0]}, 0xf ;")
    emit(f"    [B------:R-:W-:-:S04] @P5 IMAD {V_yA[0]}, {V_yA[0]}, 0x4, RZ ;")
    emit(f"    [B------:R-:W-:-:S04] @P5 SHF.L.U32 {V_yA[3]}, {V_yA[1]}, 0xc, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] @P5 IADD3 {V_yA[3]}, PT, PT, {V_yA[3]}, 0x1, {V_yA[2]} ;")
    emit(f"    [B------:R-:W-:-:S06] MEMBAR.ALL.GPU ;")
    emit(f"    [B------:R4:W-:Y:S02] @P5 STG.E.EL.STRONG.GPU [{V_yA[0]}.U32+{InvBase}+{hex(OFF_QUEUE)}], {V_yA[3]} ;")
    emit(f"    [B----4-:R-:W-:Y:S01] BRA.U .after_prolog ;")

    # ---- Cold local InvMod256 fallback ----
    emit(".label_local_inv:")
    lines.extend("    " + s for s in copy8(TotalReg, V_lamA, tail_stall=1))
    c_li = copy8(V_inv, V_xA, tail_stall=5)
    c_li[0] = c_li[0].replace("[B------:", "[B0-----:")
    lines.extend("    " + s for s in c_li)
    lines.extend(build_opt_invmod256("standalone"))
    lines.extend("    " + s for s in copy8(V_lamA, TotalReg, tail_stall=5))
    emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {jmpB}, {gID}, 0x8 ;")
    emit(f"    [B------:R-:W-:-:S05] LOP3.LUT {TmpA}, {jmpB}, 0x18, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .label_local_inv_ret ;")

    lines.extend(cold)
    emit(".endentry")

    # ---- Resolve __REL__ and BRXU.U offsets ----
    lbl_addr = {}
    pc = 0
    for l in lines:
        s = l.strip()
        if not s or (s.startswith(".") and not s.endswith(":")): continue
        if s.endswith(":"): lbl_addr[s[:-1]] = pc; continue
        m = re.match(r"^([A-Za-z0-9_.]+):\s+(.*)", s)
        if m: lbl_addr[m.group(1)] = pc
        pc += 16

    resolved = []
    pc = 0
    for l in lines:
        s = l.strip()
        if not s or (s.startswith(".") and not s.endswith(":")):
            resolved.append(l); continue
        if s.endswith(":"):
            resolved.append(l); continue
        def repl_rel(m):
            tgt, base = m.group(1).strip(), m.group(2).strip()
            diff = lbl_addr[tgt] - lbl_addr[base] - 0x110
            return f"-{hex(-diff)}" if diff < 0 else hex(diff)
        l2 = re.sub(r"__REL__\(([^,]+),([^)]+)\)", repl_rel, l)
        m_brx = re.search(r"BRXU\.U\s+(UR\d+),\s*(\.[A-Za-z0-9_]+)\s*;", l2)
        if m_brx:
            ur, lbl = m_brx.group(1), m_brx.group(2)
            diff = lbl_addr[lbl] - (pc + 16)
            dstr = f"-{hex(-diff)}" if diff < 0 else hex(diff)
            l2 = re.sub(r"BRXU\.U\s+UR\d+,\s*\.[A-Za-z0-9_]+\s*;", f"BRXU.U {ur} {dstr} ;", l2)
        resolved.append(l2)
        pc += 16
    return resolved, 2 * half_c


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gs", type=int, default=24)
    ap.add_argument("--pack12", action="store_true")
    ap.add_argument("--ef", action="store_true")
    ap.add_argument("--max_warps", type=int, default=2048)
    ap.add_argument("--u32", action="store_true")
    ap.add_argument("--c_ef", action="store_true")
    ap.add_argument("--mul4ch", action="store_true")
    ap.add_argument("--fast_loop", action="store_true")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()

    out_cubin = args.out
    ka_lines, c_slots = build_w8_save_kernel_a(
        group_size=args.gs, pack12=args.pack12, use_ef_stg=args.ef,
        max_warps=args.max_warps, u32_coal=args.u32, c_ef_ldg=args.c_ef,
        mul_4ch=args.mul4ch, fast_loop=args.fast_loop
    )
    _, opex = assemble_cubin(ka_lines, out_cubin, keep_sass=bool(os.environ.get("KEEP_SASS")))
    print(f"Built {out_cubin} (KernelA_5090 GS={args.gs}, cSlots={c_slots}, mw={args.max_warps}, .reuse={sum(l.count('.reuse') for l in ka_lines)}, lines={len(ka_lines)})")
    if opex is not None:
        print(f"nvdisasm OPEX errors: {opex}")
