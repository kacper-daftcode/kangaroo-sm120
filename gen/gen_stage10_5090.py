#!/usr/bin/env python3
"""
Stage 10 RTX 5090 Drop-in World-Record Generator (kernel_sm120_stage10_5090.cubin).
100% drop-in replacement for unmodified ./rckangaroo v4.0 (BS=256, GS=24, inv=7, 0 OPEX, bit-exact parity).

Key Stage 10 Track A upgrades over Stage 9 v3:
  1. Inverter SM Spin-Convoy Elimination (w6_7sm + LDG stop + StopThr=92.6% + early InvOut0/1 STG):
     - Caps active Inverter warps to 6 warps/InvSM (tid < 192 -> 42 active warps vs 40.75 batches/half-iter),
       completely eliminating the 15-warp SMSP spin-convoy storm on RTX 5090 inv=7 (drops Recv_w from ~3,360 -> ~550 SM cy!).
     - Replaces ATOMG.E.OR [InvBase+0x100] polling with LDG.E.STRONG.GPU.
     - Raises effective uStopThr to BlockCnt*8 - 96 (safely < WarpCnt - 32), eliminating ~80% of tail .label_local_inv calls.
     - Fires STG InvOut0/1 immediately after iu_p2 to overlap drain with iu_p3, and hides IMAD yOfs in iu_p3 post_plop_lines.
  2. A1 Power/RF/OptInv Upgrades:
     - Extended exact_schedule() in fused_blocks.py for legal .reuse on IMAD.WIDE (incl. predicated), IMAD, IADD3, LOP3, SHF, SEL.
     - opt_inv.py: 60 .reuse hits (mulA, zeros, 2-IMAD.WIDE pairs with 1:1 IADD3 interleaving) + Class-S SGXT.U32 masks.
     - Legal .reuse on LS and Rt1[4] in hand-scheduled KernelA hot paths.
  3. A2 Overhead Elimination (~1,700 SM cy cut per half-iteration):
     - CTI_Save & CTI_L2: weaves SubMod corr_pair into Row 0 for ALL Steps 1..5 (with R5/R4 read-barrier-safe LDS pairing).
     - Cold LastPnts offloading via uniform predicate UP4 = (uLastPntInd >= 0): removes 24 STG.256 + 24 IADD3 + 12 ISETP + 6 UIMAD
       per half-iter from the 99% hot path.
     - Zero-bubble Recv||Send & SendTail: hides Recv_Inv address setup in ctis6/ctil6 post_plop_lines, eliminates blocking
       B----4- NOP after REDG.AND and B0 NOP after LDG V_xA, overlaps ATOMG slot decode with EightSaveC copy in rs3_plop,
       interleaves NP init between STG V_lamA and MEMBAR.ALL.GPU, and deletes blocking B-----5 NOP after STG flag.
     - Slimmed NP (Prep, LDS jPntY, DP, sub_fc, fc_plop, Post): crushes S13 guard stalls and serial LS stalls.
     - Deletes dead debug REDG.E.ADD [InvBase+0x400] (2.6M wasted L2 atomics/call) and flips P6 with 1-op PLOP3.
  4. Drop-in KernelB_turbo (BlockCnt CTAs, GS=24, .regcount 128, 0 BRXU.U, 0 OPEX):
     - 32-bit fast-path loop filter (8 ISETP instead of 16) forwarding 100% of true 64-bit loops + rare 1.8e-9 low-32 collisions
       to RC's untouched exact 64-bit .slow_k handler -> 100% bit-exact DPs & Loops.
     - Sign-extended 192-bit distance via 1-cycle Class-S SHF.R.S32.HI (eliminates BOTH LDS.64 loads; 32 KB LDS instead of 48 KB).
     - Evict-First STG.E.EF.64 for LoopTable & dists writes (preserves KernelA's hot L2 kangaroo state across iterations).
"""
import os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opt_inv import build_opt_invmod256
from fused_blocks import exact_schedule
from twostream_blocks import (
    emit_2way_submod_ops,
    emit_2way_2p_sub2_ops,
    gen_single_mulmod_v4,
    gen_2way_mulmod,
    gen_2way_sqraddmod,
)

from toolchain import DIST_DIR, KERNEL_B_BASE, assemble_cubin

GROUP_SIZE = 24
HALF_GROUP = GROUP_SIZE // 2   # 12
PAIR_CNT   = HALF_GROUP // 2   # 6 pairs
JMP_CNT = 512
DPTABLE_MAX_CNT = 16
DP_FLAG = 0x0800
INV_FLAG = 0x0200
JMP2_FLAG = 0x0400
MD_LEN = 10

R = lambda base, n=8: [f"R{base+i}" for i in range(n)]

# ---- 253-Register Map (R0..R252 ONLY -> zero BUG-040!) ----
V_inv      = R(0, 8)      # R0..R7:   running inverse (also InvMod256 input!)
jmpB       = "R8"
jmpA       = "R9"
idxXA      = "R10"
idxXB      = "R11"
V_xA       = R(12, 8)     # R12..R19
NT_A       = R(20, 2)     # R20=nt0_A/TmpB, R21=0 on producers / InvLaneID on InvSM
TmpB       = "R20"
InvLaneID  = "R21"
gID        = "R22"
TmpA       = "R23"
xOfs       = "R24"
dOfs       = "R25"
yOfs       = "R25"
cOfs       = "R26"        # outside NP loop; inside NP loop R26=NT_B[0]=TmpE
NT_B       = R(26, 2)
TmpE       = "R26"
V_xB       = R(28, 8)     # R28..R35
V_a        = R(36, 8)     # R36..R43
V_b        = R(44, 8)     # R44..R51
V_lamA     = R(52, 8)     # R52..R59
V_lamB     = R(60, 8)     # R60..R67
V_yA       = R(68, 8)     # R68..R75
Rt1        = R(76, 24)    # R76..R99
Rt2        = R(100, 24)   # R100..R123
TotalReg   = R(116, 8)    # R116..R123 (cold local_inv backup ONLY)
EightSaveA = R(124, 8)
EightSaveB = R(132, 8)
EightSaveC = R(140, 8)
SaveRegs   = R(148, 96)   # R148..R243
EightD     = R(148, 8)
EightE     = R(156, 8)
EightF     = R(164, 8)
EightG     = R(172, 8)
EightH     = R(180, 8)
InvOut0    = R(188, 8)
InvOut1    = R(196, 8)
InvOut2    = R(204, 8)
InvOut3    = R(212, 8)
V_yB       = R(244, 8)    # R244..R251
LS         = "R252"

# ---- Uniform Registers (URZ = permanently 0! NEVER write URZ!; RD7 #024 128-bit aligned quad UR[4k:4k+3], UR >> 2) ----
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
uElevenGrStride = "UR14"
uGrLoopCnt      = "UR15"
uMaskA          = "UR16"
uMaskB          = "UR17"
InvBase         = "UR20"
uStopThr        = "UR22"
uHalfPartStride = "UR23"
uRetB           = "UR26"
uRetB0, uRetB1  = "UR26", "UR27"
uCallB          = "UR28"
uCallB0, uCallB1= "UR28", "UR29"
uYPrevOfs       = "UR30"
uScratch        = "UR31"
uCPrev3Ofs      = "UR32"
uCPrev4Ofs      = "UR33"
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
uBlockID        = "UR50"
uGrInd          = "UR51"
uPartStrideDbl  = "UR53"
uIterCntOrig    = "UR54"
uLastPntInd     = "UR55"
uTmpTmp0        = "UR56"
uTmpTmp1        = "UR57"
uPrologFlag     = "UR58"
uCPrev1Ofs      = "UR59"
uCPrev2Ofs      = "UR60"
uYPrev2Ofs      = "UR61"

COLD_HANDLERS = []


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
    """Unpredicated 4x LDS.128 using ONLY P0 & P3 (SAFE inside post_row7_lines where P1,P2,P4,P5 are live!)."""
    wb = wait_src if wait_src else "B------"
    return [
        f"[B------:R-:W-:Y:S01] LOP3.LUT P0, RZ, {LS}.reuse, {hex(1<<bitA)}, RZ, 0xc0, !PT ;",
        f"[B------:R-:W-:Y:S01] LOP3.LUT P3, RZ, {LS}, {hex(1<<bitB)}, RZ, 0xc0, !PT ;",
        f"[{wb}:R-:W-:Y:S01] SGXT.U32 {idxXA}, {srcA0}, 0x9 ;",
        f"[B------:R-:W-:-:S11] SGXT.U32 {idxXB}, {srcB0}, 0x9 ;",
        f"[B------:R-:W-:Y:S01] @P0 IADD3 {idxXA}, PT, PT, {idxXA}, {hex((48*1024)//16)}, RZ ;",
        f"[B------:R-:W-:-:S04] @P3 IADD3 {idxXB}, PT, PT, {idxXB}, {hex((48*1024)//16)}, RZ ;",
    ] + lds_jX_unpred(idxXA, idxXB, dstA, dstB, wbar, rbar)


def build_dropin_turbo_kernel_b(regcount=128, use_ef64=True):
    """100% drop-in KernelB_turbo for unmodified ./rckangaroo (BlockCnt CTAs, GS=24, .regcount 128, 0 BRXU, 0 OPEX)."""
    step_bytes = GROUP_SIZE * 256 * 2  # 0x3000 for GS=24
    with open(KERNEL_B_BASE) as f:
        lines = [l.rstrip() for l in f]

    # Remap R200..R223 -> R88..R103 so max reg is R113 <= R125 (.regcount 128!)
    def remap_regs(line):
        def repl(m):
            r = int(m.group(1))
            if 200 <= r <= 207: return f"R{88 + (r - 200)}"
            if 208 <= r <= 223: return f"R{88 + (r - 208)}"
            return m.group(0)
        return re.sub(r"\bR(\d+)\b", repl, line)

    lines = [remap_regs(l) for l in lines]
    lines[1] = "    .reg R0-R113"
    lines[2] = f"    .regcount {regcount}"

    # Only copy 32 KB (4 iters: MOV R3, 0x3) since upper 64b are sign-extended via SHF.R.S32.HI!
    assert "MOV R3, 0x5" in lines[24], lines[24]
    lines[24] = lines[24].replace("0x5", "0x3")

    # Replace both BRXU.U loop jumps cleanly with BRA.U (preserving RC's exact BlockCnt-CTA outer loop!)
    # RD7 #024 128-bit aligned quad Q7 {UR28..31}: reclaim dead BRXU target UR30 for IterCnt-1 (was UR35)
    # so hot step-loop UISETP.GE.AND UP0, UPT, UR29, UR30, UPT reads 100% from single quad Q7 (2q -> 1q!)
    assert "UIADD3 UR35, UPT, UPT, UR2, -0x1, URZ" in lines[40], lines[40]
    lines[40] = lines[40].replace("UIADD3 UR35,", "UIADD3 UR30,")
    assert "IMAD.U32 R3, R1, 0x78000, RZ" in lines[49], lines[49]
    lines[49] = ".main_loop_beg:\n" + lines[49]
    assert "UMOV UR30, 0x0" in lines[109], lines[109]
    lines[109] = "    [B------:R-:W-:Y:S01] NOP ;"
    assert "DEPBAR.LE SB0, 0x9" in lines[112], lines[112]
    lines[112] = ".step_loop_beg:\n" + lines[112]
    assert "UISETP.GE.AND UP0, UPT, UR29, UR35, UPT" in lines[654], lines[654]
    lines[654] = lines[654].replace("UR29, UR35,", "UR29, UR30,")
    assert "UMOV UR30, UR32" in lines[655] and "BRXU.U UR30 -0x2210" in lines[656], (lines[655], lines[656])
    lines[655] = "    [B------:R-:W-:Y:S01] NOP ;"
    lines[656] = "    [B------:R-:W-:Y:S01] BRA.U !UP0, .step_loop_beg ;"
    assert "UMOV UR22, UR24" in lines[812] and "UIADD3 UR19" in lines[813] and "BRXU.U UR22 -0x2fe0" in lines[814], lines[812:815]
    lines[812] = "    [B------:R-:W-:Y:S01] UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ ;"
    lines[813] = "    [B------:R-:W-:Y:S01] BRA.U !UP0, .main_loop_beg ;"
    lines[814] = "    [B------:R-:W-:Y:S01] NOP ;"

    flat = []
    for l in lines:
        flat.extend(l.split("\n"))

    # Transform all 10 FastPath blocks: 48 -> 35 insts, 4 LDS -> 2 LDS, 16 ISETP -> 8 ISETP!
    out = []
    i = 0
    fp_cnt = 0
    while i < len(flat):
        l = flat[i]
        if "DEPBAR.LE SB0, 0x9" in l:
            block = flat[i:i+48]
            assert "BRA.DIV P0, ~URZ," in block[-1], f"Unexpected end at {i}: {block[-1]}"
            fp_cnt += 1
            lbl_prefix = ""
            if ":" in block[0].split("[B")[0]:
                lbl_prefix = block[0].split("[B")[0].strip() + "  "
            jreg = re.search(r"MOV R71, (R\d+)", block[1]).group(1)
            slow_lbl = re.search(r"BRA\.DIV P0, ~URZ, (\S+)", block[47]).group(1)
            get_rv = lambda line: re.search(r"ISETP\.EQ\.U32\.AND P\d+, PT, (R\d+),", line).group(1)
            rvA0, rvA1, rvA2, rvA3 = get_rv(block[22]), get_rv(block[23]), get_rv(block[26]), get_rv(block[27])
            rvB0, rvB1, rvB2, rvB3 = get_rv(block[34]), get_rv(block[35]), get_rv(block[38]), get_rv(block[39])

            turbo_fp = [
                f"{lbl_prefix}[B------:R-:W-:Y:S04] DEPBAR.LE SB0, 0x9 ;",
                f"    [B------:R-:W-:Y:S01] MOV R71, {jreg} ;",
                f"    [B------:R5:W0:Y:S04] LDG.E.NA.STRONG.SM {jreg}, [R85.U32+UR26] ;",
                f"    [B------:R-:W-:Y:S01] SGXT.U32 R3, R71, 0xb ;",
                f"    [B------:R-:W-:-:S04] SHF.R.U32.HI R72, RZ, 0x10, R71 ;",
                f"    [B------:R-:W1:Y:S01] LDS.128 R88, [R3.X16] ;",
                f"    [B------:R-:W-:-:S04] SGXT.U32 R4, R72, 0xb ;",
                f"    [B------:R-:W3:Y:S02] LDS.128 R96, [R4.X16] ;",
                f"    [B-1----:R-:W-:Y:S01] @P5 IADD3.X R52, P0, PT, R52, R88, RZ, !PT, !PT ;",
                f"    [B---3--:R-:W-:Y:S01] @P6 IADD3.X R60, P1, PT, R60, R96, RZ, !PT, !PT ;",
                f"    [B------:R-:W-:Y:S01] SHF.R.S32.HI R92, RZ, 0x1f, R91 ;",
                f"    [B------:R-:W-:Y:S01] SHF.R.S32.HI R100, RZ, 0x1f, R99 ;",
                f"    [B------:R-:W-:Y:S01] @P5 IADD3.X R53, P0, PT, R53, R89, RZ, P0, !PT ;",
                f"    [B------:R-:W-:Y:S01] @P6 IADD3.X R61, P1, PT, R61, R97, RZ, P1, !PT ;",
                f"    [B------:R-:W-:Y:S01] @P5 IADD3.X R54, P0, PT, R54, R90, RZ, P0, !PT ;",
                f"    [B------:R-:W-:Y:S01] @P6 IADD3.X R62, P1, PT, R62, R98, RZ, P1, !PT ;",
                f"    [B------:R-:W-:Y:S01] @P5 IADD3.X R55, P0, PT, R55, R91, RZ, P0, !PT ;",
                f"    [B------:R-:W-:Y:S01] @P6 IADD3.X R63, P1, PT, R63, R99, RZ, P1, !PT ;",
                f"    [B------:R-:W-:Y:S01] @P5 IADD3.X R56, P0, PT, R56, R92, RZ, P0, !PT ;",
                f"    [B------:R-:W-:Y:S01] @P6 IADD3.X R64, P1, PT, R64, R100, RZ, P1, !PT ;",
                f"    [B------:R-:W-:Y:S01] @P5 IADD3.X R57, PT, PT, R57, R92, RZ, P0, !PT ;",
                f"    [B------:R-:W-:Y:S01] @P6 IADD3.X R65, PT, PT, R65, R100, RZ, P1, !PT ;",
                f"    [B------:R-:W-:Y:S01] LOP3.LUT.PAND P0, RZ, R71, 0x800, RZ, 0xc0, P5 ;",
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P4, PT, {rvA0}, R52, P5 ;",
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P3, PT, {rvA1}, R52, P5 ;",
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P2, PT, {rvA2}, R52, P5 ;",
                f"    [B------:R-:W-:-:S03] ISETP.EQ.U32.AND P1, PT, {rvA3}, R52, P5 ;",
                f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P0, P4, P3, 0xfe, 0x0 ;",
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P4, PT, {rvB0}, R60, P6 ;",
                f"    [B------:R-:W-:Y:S02] ISETP.EQ.U32.AND P3, PT, {rvB1}, R60, P6 ;",
                f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P0, P2, P1, 0xfe, 0x0 ;",
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P2, PT, {rvB2}, R60, P6 ;",
                f"    [B------:R-:W-:Y:S02] ISETP.EQ.U32.AND P1, PT, {rvB3}, R60, P6 ;",
                f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P0, P4, P3, 0xfe, 0x0 ;",
                f"    [B------:R-:W-:-:S03] LOP3.LUT.PAND P4, RZ, R72, 0x800, RZ, 0xc0, P6 ;",
                f"    [B------:R-:W-:Y:S02] PLOP3.LUT P0, PT, P0, P2, P1, 0xfe, 0x0 ;",
                f"    [B-----5:R-:W-:Y:S02] IADD3 R85, PT, PT, R85, {hex(step_bytes)}, RZ ;",
                f"    [B------:R-:W-:-:S13] PLOP3.LUT P0, PT, P0, P4, PT, 0xfc, 0x0 ;",
                f"    [B------:R-:W-:Y:S01] BRA.DIV P0, ~URZ, {slow_lbl} ;",
            ]
            out.extend(turbo_fp)
            i += 48
            continue
        if use_ef64 and "STG.E.64 " in l:
            l = l.replace("STG.E.64 ", "STG.E.EF.64 ")
        out.append(l)
        i += 1
    assert fp_cnt == 10
    return out


def build_stage10_5090_kernel_a(max_inv_warps_per_sm=6, stop_thr_margin=0x60):
    COLD_HANDLERS.clear()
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
    emit(f"    [B------:R-:W0:Y:S01] LDCU {IterCnt}, c[0x0][0x3c8] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU {uIterCntOrig}, c[0x0][0x3c8] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU {BlockCnt}, c[0x0][0x3cc] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU {uStopThr}, c[0x0][0x3d0] ;")
    emit(f"    [B------:R-:W0:Y:S02] LDCU {uDP_Mask}, c[0x0][0x3d4] ;")

    emit(f"    [B0-----:R-:W-:-:S04] IMAD {gID}, {tBlk}, 0x100, {tThr} ;")
    # Raise uStopThr to BlockCnt*8 - stop_thr_margin (safely < WarpCnt - 32) to prevent early InvSM shutdown!
    emit(f"    [B------:R-:W-:-:S05] UIMAD {uStopThr}, {BlockCnt}, 0x8, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uStopThr}, UPT, UPT, {uStopThr}, -{hex(stop_thr_margin)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uThrCnt}, {BlockCnt}, 0x100, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uTwoThrCnt}, {uThrCnt}, 0x2, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uKangCnt}, {uThrCnt}, {hex(GROUP_SIZE)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uGrStride}, {BlockCnt}, {hex(256*32)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uTwoGrStride}, {uGrStride}, 0x2, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uElevenGrStride}, {uGrStride}, {hex(HALF_GROUP-1)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uPartStride}, {uGrStride}, {hex(GROUP_SIZE)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uPartStrideDbl}, {uGrStride}, {hex(2*GROUP_SIZE)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uHalfPartStride}, {uGrStride}, {hex(HALF_GROUP)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uYPrevOfs}, UPT, UPT, {uPartStride}, -{uGrStride}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uYPrev2Ofs}, UPT, UPT, {uYPrevOfs}, -{uGrStride}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uCPrev1Ofs}, UPT, UPT, {uPartStrideDbl}, -{uGrStride}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uCPrev2Ofs}, UPT, UPT, {uPartStrideDbl}, -{uTwoGrStride}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uCPrev3Ofs}, UPT, UPT, {uCPrev2Ofs}, -{uGrStride}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIADD3 {uCPrev4Ofs}, UPT, UPT, {uCPrev3Ofs}, -{uGrStride}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD.WIDE.U32 {InvBase}, {uPartStride}, 0x3, {L2Base} ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uOne}, 0x1 ;")
    emit(f"    [B------:R-:W-:-:S06] UIADD3 {uTmpTmp1}, UPT, UPT, {IterCnt}, {hex(MD_LEN)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S04] UIMAD {uTmpTmp0}, {uTmpTmp1}, {hex(GROUP_SIZE*256*2)}, URZ ;")
    emit(f"    [B------:R-:W-:Y:S01] UIMAD.WIDE {DPTableBaseB}, {uKangCnt}, 0x4, {DPTableBase} ;")
    emit(f"    [B------:R-:W-:Y:S02] UIMAD.WIDE {JumpsListBase}, {uBlockID}, {uTmpTmp0}, {JumpsListBase} ;")

    emit(f"    [B------:R-:W-:-:S13] ISETP.GE.AND P0, PT, {tBlk}, {BlockCnt}, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] @P0 BRA.CONV .inv_sm_begin ;")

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

    emit(f"    [B------:R-:W-:-:S05] IMAD {yOfs}, {gID}, 0x4, RZ ;")
    emit(f"    [B------:R-:W0:Y:S02] LDG.E.STRONG.GPU {LS}, [{yOfs}.U32+{L1S2Base}] ;")
    emit(f"    [B------:R-:W-:-:S06] BAR.SYNC.DEFER_BLOCKING 0x0 ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uRetB1}, 0xffffffff ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uCallB1}, 0x0 ;")
    emit(f"    [B------:R-:W-:Y:S01] MOV {NT_A[1]}, 0x0 ;")
    emit(f"    [B------:R-:W-:Y:S01] MOV {NT_B[1]}, 0x0 ;")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.NE.AND UP2, UPT, URZ, URZ, UPT ;")

    # ---- Load first half-group X into SaveRegs[0..11] ----
    emit(f"    [B------:R-:W-:-:S05] IMAD {xOfs}, {gID}, 0x20, RZ ;")
    for k in range(HALF_GROUP):
        emit(f"    [B------:R4:W0:Y:S02] LDG.E.NA.ELL2.256.STRONG.GPU {SaveRegs[8*k+4]}, {SaveRegs[8*k]}, [{xOfs}.U32+{L2Base}], 0xff ;")
        if k < HALF_GROUP - 1:
            emit(f"    [B----4-:R-:W-:-:S05] IADD3 {xOfs}, PT, PT, {xOfs}, {uGrStride}, RZ ;")
    emit(f"    [B0-----:R-:W-:-:S03] NOP ;")

    # ---- Prolog (starts with P6 = False; first iter flips False -> True!) ----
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
    emit(f"    [B------:R-:W-:-:S12] IMAD {xOfs}, {gID}, 0x20, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] @P6 IADD3 {xOfs}, PT, PT, {xOfs}, {uHalfPartStride}, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IADD3 {cOfs}, PT, PT, {xOfs}, {uPartStrideDbl}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.CONV P6, ~URZ, .Calc_ToInv_L2 ;")

    # Shared ctis6/ctil6 post_plop_lines (hides S13 + Recv_Inv address setup!)
    cti6_plop = [
        f"[B------:R-:W-:Y:S01] SGXT.U32 {jmpA}, {gID}, 0x5 ;",
        f"[B------:R-:W-:Y:S01] SGXT.U32 {jmpB}, {gID}, 0x8 ;",
        f"[B------:R-:W-:Y:S01] MOV {V_yA[4]}, 0x100 ;",
        f"[B------:R-:W-:-:S04] SHF.R.U32.HI {V_yA[2]}, RZ, 0x5, {gID} ;",
        f"[B------:R-:W-:Y:S01] SGXT.U32 {TmpA}, {jmpA}, 0x3 ;",
        f"[B------:R-:W-:Y:S01] IMAD {V_yA[6]}, {V_yA[2]}, 0x4, RZ ;",
        f"[B----4-:R-:W-:-:S04] IMAD {V_yA[5]}, {V_yA[2]}, 0x80, RZ ;",
    ]

    # ================ 1A. PAIR-TREE 2-WAY SaveRegs Calc_ToInv (Row-0 corr_pair Steps 1..5!) ================
    emit(".Calc_ToInv_save:")
    emit(f"    [B------:R-:W-:-:S04] IADD3 {cOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;")
    emit(f"    [B------:R-:W-:-:S04] IADD3 {dOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;")
    lines.extend("    " + s for s in gen_lds_pair_jX(SaveRegs[0], SaveRegs[8], 0, 1, V_xA, V_xB, "W3", "R5"))
    lines.extend("    " + s for s in gen_lds_pair_jX(SaveRegs[16], SaveRegs[24], 2, 3, V_lamA, V_lamB, "W2", "R-", wait_src="B-----5"))
    sub_b, corr_b, _ = emit_2way_submod_ops(V_xB, SaveRegs[8:16], V_xB, V_lamB, SaveRegs[24:32], V_lamB, ("P2", "P1"), ("P5", "P4"))
    sub_a, _, cp_a   = emit_2way_submod_ops(V_xA, SaveRegs[0:8], V_xA, V_lamA, SaveRegs[16:24], V_lamA, ("P0", "P1"), ("P3", "P4"))
    sch_s1pre, _ = exact_schedule(sub_b + sub_a + corr_b, apply_reuse=False, tail_stall=1)
    sch_s1pre[0] = sch_s1pre[0].replace("[B------:", "[B--23--:")
    lines.extend("    " + s for s in sch_s1pre)

    r7_s1 = gen_lds_pair_jX(SaveRegs[32], SaveRegs[40], 4, 5, V_yA, V_yB, "W3")
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_xA, V_xB, V_a, Rt1, V_lamA, V_lamB, V_b, Rt2, "ctis1", COLD_HANDLERS,
        corr_pair=cp_a, post_row7_lines=r7_s1
    ))
    emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{L2Base}], {V_a[0]}, {V_a[4]}, 0xff ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {V_b[0]}, {V_b[4]}, 0xff ;")

    for s in range(2, 6):
        srcCP, srcP = (V_a, V_b) if (s % 2 == 0) else (V_inv, V_lamB)
        dstCP, dstP = (V_inv, V_lamB) if (s % 2 == 0) else (V_a, V_b)
        k0, k1 = 2 * s, 2 * s + 1
        sub_s2, _, (c_a2, c_b2) = emit_2way_submod_ops(
            V_yA, SaveRegs[8*k0:8*k0+8], V_xA, V_yB, SaveRegs[8*k1:8*k1+8], V_xB, ("P3", "P4"), ("P0", "P1")
        )
        sch_s2, _ = exact_schedule(sub_s2 + c_b2, apply_reuse=False, tail_stall=1)
        sch_s2[0] = sch_s2[0].replace("[B------:", "[B---3--:")
        lines.extend("    " + l for l in sch_s2)
        r7 = gen_lds_pair_jX(SaveRegs[8*(k0+2)], SaveRegs[8*(k1+2)], k0+2, k1+2, V_yA, V_yB, "W3") if s < 5 else None
        plop = [
            f"[B----4-:R-:W-:-:S04] IADD3 {cOfs}, PT, PT, {cOfs}, {uTwoGrStride}, RZ ;",
            f"[B------:R-:W-:-:S04] IADD3 {dOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;",
        ]
        lines.extend("    " + l for l in gen_2way_mulmod(
            srcCP, srcP, dstCP, Rt1, V_xA, V_xB, dstP, Rt2, f"ctis{s}", COLD_HANDLERS,
            corr_pair=(None, c_a2), post_row7_lines=r7, post_plop_lines=plop
        ))
        emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{L2Base}], {dstCP[0]}, {dstCP[4]}, 0xff ;")
        emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {dstP[0]}, {dstP[4]}, 0xff ;")

    lines.extend("    " + l for l in gen_single_mulmod_v4(V_a, V_b, V_lamA, Rt1, "ctis6", COLD_HANDLERS, post_plop_lines=cti6_plop))
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .cti_done ;")

    # ================ 1B. PAIR-TREE 2-WAY ZERO-STALL L2 Calc_ToInv (Row-0 corr_pair Steps 1..5!) ================
    emit(".Calc_ToInv_L2:")
    emit(f"    [B------:R-:W-:Y:S01] IADD3 {cOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] IADD3 {TmpA}, PT, PT, {xOfs}.reuse, {uGrStride}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S02] IADD3 {idxXA}, PT, PT, {xOfs}, {uTwoGrStride}, RZ ;")
    emit(f"    [B------:R-:W-:-:S04] IADD3 {dOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IADD3 {idxXB}, PT, PT, {idxXA}, {uGrStride}, RZ ;")
    emit(f"    [B------:R5:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_xA[4]}, {V_xA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
    emit(f"    [B------:R5:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_xB[4]}, {V_xB[0]}, [{TmpA}.U32+{L2Base}], 0xff ;")
    emit(f"    [B------:R5:W1:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_lamA[4]}, {V_lamA[0]}, [{idxXA}.U32+{L2Base}], 0xff ;")
    emit(f"    [B------:R5:W1:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_lamB[4]}, {V_lamB[0]}, [{idxXB}.U32+{L2Base}], 0xff ;")
    emit(f"    [B-----5:R-:W-:-:S04] IADD3 {xOfs}, PT, PT, {idxXA}, {uTwoGrStride}, RZ ;")
    lines.extend("    " + s for s in gen_lds_pair_jX(V_xA[0], V_xB[0], HALF_GROUP+0, HALF_GROUP+1, Rt1[0:8], Rt2[0:8], "W3", "R4", wait_src="B0-----"))
    lines.extend("    " + s for s in gen_lds_pair_jX(V_lamA[0], V_lamB[0], HALF_GROUP+2, HALF_GROUP+3, V_yA, V_yB, "W2", "R-", wait_src="B-1--4-"))
    sub_lb, corr_lb, _ = emit_2way_submod_ops(Rt2[0:8], V_xB, V_xB, V_yB, V_lamB, V_lamB, ("P2", "P1"), ("P5", "P4"))
    sub_la, _, cp_la   = emit_2way_submod_ops(Rt1[0:8], V_xA, V_xA, V_yA, V_lamA, V_lamA, ("P0", "P1"), ("P3", "P4"))
    sch_l1pre, _ = exact_schedule(sub_lb + sub_la + corr_lb, apply_reuse=False, tail_stall=4)
    sch_l1pre[0] = sch_l1pre[0].replace("[B------:", "[B--23--:")
    lines.extend("    " + s for s in sch_l1pre)
    emit(f"    [B-----5:R-:W-:-:S05] IADD3 {TmpA}, PT, PT, {xOfs}, {uGrStride}, RZ ;")
    emit(f"    [B------:R5:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_yA[4]}, {V_yA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
    emit(f"    [B------:R5:W0:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_yB[4]}, {V_yB[0]}, [{TmpA}.U32+{L2Base}], 0xff ;")
    emit(f"    [B-----5:R-:W-:-:S04] IADD3 {xOfs}, PT, PT, {xOfs}, {uTwoGrStride}, RZ ;")

    r7_l1 = gen_lds_pair_jX(V_yA[0], V_yB[0], HALF_GROUP+4, HALF_GROUP+5, V_xA, V_xB, "W3", wait_src="B0-----")
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_xA, V_xB, V_a, Rt1, V_lamA, V_lamB, V_b, Rt2, "ctil1", COLD_HANDLERS,
        corr_pair=cp_la, post_row7_lines=r7_l1
    ))
    emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{L2Base}], {V_a[0]}, {V_a[4]}, 0xff ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {V_b[0]}, {V_b[4]}, 0xff ;")

    for s in range(2, 6):
        srcCP, srcP = (V_a, V_b) if (s % 2 == 0) else (V_inv, V_lamB)
        dstCP, dstP = (V_inv, V_lamB) if (s % 2 == 0) else (V_a, V_b)
        k0, k1 = 2 * s, 2 * s + 1
        sub_l2, _, (cl_a2, cl_b2) = emit_2way_submod_ops(
            V_xA, V_yA, V_xA, V_xB, V_yB, V_xB, ("P3", "P4"), ("P0", "P1")
        )
        sch_l2, _ = exact_schedule(sub_l2 + cl_b2, apply_reuse=False, tail_stall=1)
        sch_l2[0] = sch_l2[0].replace("[B------:", "[B---3--:")
        lines.extend("    " + l for l in sch_l2)
        if s < 5:
            emit(f"    [B-----5:R-:W-:-:S05] IADD3 {TmpA}, PT, PT, {xOfs}, {uGrStride}, RZ ;")
            emit(f"    [B------:R5:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_yA[4]}, {V_yA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
            emit(f"    [B------:R5:W0:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_yB[4]}, {V_yB[0]}, [{TmpA}.U32+{L2Base}], 0xff ;")
            if s < 4:
                emit(f"    [B-----5:R-:W-:-:S04] IADD3 {xOfs}, PT, PT, {xOfs}, {uTwoGrStride}, RZ ;")
        r7 = gen_lds_pair_jX(V_yA[0], V_yB[0], HALF_GROUP+k0+2, HALF_GROUP+k1+2, V_xA, V_xB, "W3", wait_src="B0-----") if s < 5 else None
        plop = [
            f"[B----4-:R-:W-:-:S04] IADD3 {cOfs}, PT, PT, {cOfs}, {uTwoGrStride}, RZ ;",
            f"[B------:R-:W-:-:S04] IADD3 {dOfs}, PT, PT, {cOfs}, {uGrStride}, RZ ;",
        ]
        lines.extend("    " + l for l in gen_2way_mulmod(
            srcCP, srcP, dstCP, Rt1, V_xA, V_xB, dstP, Rt2, f"ctil{s}", COLD_HANDLERS,
            corr_pair=(None, cl_a2), post_row7_lines=r7, post_plop_lines=plop
        ))
        emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{L2Base}], {dstCP[0]}, {dstCP[4]}, 0xff ;")
        emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {dstP[0]}, {dstP[4]}, 0xff ;")

    lines.extend("    " + l for l in gen_single_mulmod_v4(V_a, V_b, V_lamA, Rt1, "ctil6", COLD_HANDLERS, post_plop_lines=cti6_plop))

    emit(".cti_done:")
    emit(f"    [B------:R-:W-:-:S13] UISETP.NE.AND UP0, UPT, {uPrologFlag}, URZ, UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U UP0, .Send_ToInv_prolog ;")

    # ================ 2+3. ZERO-BUBBLE FUSED 2-WAY Recv_Inv || Send_ToInv ================
    emit(".Recv_Inv_begin:")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P0, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P1, PT, {TmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P2, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] IMAD {V_yA[5]}, {jmpA}, 0x4, {V_yA[5]} ;")
    for k in range(8):
        s_sh = "02" if k == 7 else "01"
        emit(f"    [B------:R-:W1:Y:S{s_sh}] SHFL.BFLY PT, {V_yB[k]}, {V_lamA[k]}, 0x1, 0x1f ;")
    emit(".wait_rf_loop:")
    emit(f"    [B------:R-:W0:Y:S02] @P0 LDG.E.EL.STRONG.GPU {V_yA[7]}, [{V_yA[6]}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 2*2048*128)}] ;")
    emit(f"    [B0-----:R-:W-:-:S13] ISETP.EQ.AND P0, PT, {V_yA[7]}, RZ, P0 ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, .wait_rf_end ;")
    emit(f"    [B------:R-:W-:-:S01] BRA.U .wait_rf_loop ;")
    emit(".wait_rf_end:")
    emit(f"    [B------:R-:W0:Y:S02] SHFL.IDX PT, {V_yA[7]}, {V_yA[7]}, RZ, 0x1f ;")
    emit(f"    [B0-----:R-:W-:-:S04] ISETP.GE.U32.AND P0, PT, {V_yA[7]}, 0x100, PT ;")
    emit(f"    [B------:R4:W-:Y:S02] @P2 REDG.E.AND.EL.STRONG.GPU [{V_yA[6]}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 2*2048*128)}], {V_yA[4]} ;")
    emit(f"    [B------:R-:W-:-:S07] LOP3.LUT {TmpA}, {jmpB}, 0x18, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:-:S05] @!P0 IADD3 {V_yA[5]}, PT, PT, {V_yA[5]}, {hex(2048*128)}, RZ ;")
    emit(f"    [B------:R-:W0:Y:S02] @P1 LDG.E.EL.ELL2.256.STRONG.GPU {V_xA[4]}, {V_xA[0]}, [{V_yA[5]}.U32+{InvBase}+{hex(0x2400 + 4*32768)}], 0xff ;")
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
        V_xA, EightSaveA, V_a, Rt1, V_yB, V_lamA, V_xB, Rt2, "rs1", COLD_HANDLERS,
        post_plop_lines=rs1_plop, first_wait="B01----"
    ))

    # ---- Pair 2: rx2 || tx2 (+ fire ATOMG on W3 = 2600+ cy early!) ----
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P5, PT, {jmpA}, RZ, PT ;")
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S01] SHFL.IDX PT, {V_a[k]}, {V_a[k]}, {TmpA}, 0x1f ;")
        emit(f"    [B------:R-:W0:Y:S01] SHFL.BFLY PT, {V_xA[k]}, {V_xB[k]}, 0x2, 0x1f ;")
    emit(f"    [B------:R-:W3:Y:S02] @P5 ATOMG.E.ADD.EL.STRONG.GPU PT, {V_yA[0]}, [RZ.U32+{InvBase}+0x80], {V_yA[1]} ;")
    rs2_plop = copy8(EightSaveB, V_xA, tail_stall=1) + [
        f"[B------:R-:W-:-:S04] LOP3.LUT {TmpA}, {jmpB}, 0x1e, RZ, 0xc0, !PT ;",
    ]
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_a, EightSaveB, V_b, Rt1, V_xA, V_xB, V_lamB, Rt2, "rs2", COLD_HANDLERS,
        post_plop_lines=rs2_plop, first_wait="B0-----"
    ))

    # ---- Pair 3: rx1 || tx3 ----
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S01] SHFL.IDX PT, {V_b[k]}, {V_b[k]}, {TmpA}, 0x1f ;")
        emit(f"    [B------:R-:W0:Y:S0{'2' if k==7 else '1'}] SHFL.BFLY PT, {EightSaveA[k]}, {V_lamB[k]}, 0x4, 0x1f ;")

    rs3_r7 = [
        f"[B------:R-:W-:-:S05] IMAD {xOfs}, {gID}, 0x20, RZ ;",
        f"[B------:R-:W-:-:S04] @!P6 IADD3 {xOfs}, PT, PT, {xOfs}, {uHalfPartStride}, RZ ;",
        f"[B------:R-:W-:-:S04] IADD3 {xOfs}, PT, PT, {xOfs}, {uElevenGrStride}, RZ ;",
        f"[B------:R-:W-:Y:S01] IADD3 {cOfs}, PT, PT, {xOfs}.reuse, {uCPrev2Ofs}, RZ ;",
        f"[B------:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, {uCPrev1Ofs}, RZ ;",
        f"[B------:R4:W1:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_a[4]}, {V_a[0]}, [{cOfs}.U32+{L2Base}], 0xff ;",
        f"[B------:R4:W2:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_b[4]}, {V_b[0]}, [{dOfs}.U32+{L2Base}], 0xff ;",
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
        V_b, EightSaveC, V_inv, Rt1, EightSaveA, V_lamB, V_lamA, Rt2, "rs3", COLD_HANDLERS,
        post_row7_lines=rs3_r7, post_plop_lines=rs3_plop, first_wait="B0-----"
    ))

    # ---- Finish Send_ToInv overlapped with NP init + MEMBAR.ALL.GPU ----
    emit(".Send_ToInv_tail:")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P1, PT, {Rt1[0]}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P5, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ULOP3.LUT UP1, {uScratch}, {uItLoopInd}, 0x1, URZ, 0xc0, !UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.GE.AND UP4, UPT, {uLastPntInd}, URZ, UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] UIMAD {uKangGrInd}, {uThrCnt}, {hex(HALF_GROUP - 1)}, URZ ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uGrLoopCnt}, {hex(PAIR_CNT - 1)} ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uGrInd}, {hex((HALF_GROUP - 1) * 2 * 256)} ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uMaskA}, {hex(1 << (HALF_GROUP - 1))} ;")
    emit(f"    [B------:R-:W-:-:S05] MOV {NT_B[1]}, 0x0 ;")
    emit(f"    [B------:R5:W-:Y:S02] @P1 STG.E.EL.ELL2.256.STRONG.GPU [{V_yA[5]}.U32+{InvBase}+{hex(0x2400 + 4*32768)}], {V_lamA[0]}, {V_lamA[4]}, 0xff ;")
    emit(f"    [B------:R-:W-:Y:S01] @UP1 UMOV {uMaskA}, {hex(1 << (GROUP_SIZE - 1))} ;")
    emit(f"    [B------:R-:W-:Y:S01] @UP1 UIMAD {uKangGrInd}, {uThrCnt}, {hex(HALF_GROUP)}, {uKangGrInd} ;")
    emit(f"    [B------:R-:W-:Y:S01] @UP4 UIMAD {uTmpTmp0}, {uLastPntInd}, {uPartStrideDbl}, URZ ;")
    lines.extend("    " + s for s in copy16_interleaved(V_xA, SaveRegs[11*8:12*8], V_xB, SaveRegs[10*8:11*8], guard="@P6", tail_stall=1))
    emit(f"    [B-----5:R-:W-:-:S06] MEMBAR.ALL.GPU ;")
    emit(f"    [B------:R5:W-:Y:S02] @P5 STG.E.EL.STRONG.GPU [{V_yA[0]}.U32+{InvBase}+0x2400], {V_yA[3]} ;")

    # ================ 4. COMPACT ZERO-STALL PAIR-TREE Calc_NewPoints (cold LastPnts!) ================
    emit(f"    [B----4-:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, -{uGrStride}, RZ ;")
    emit(f"    [B------:R4:W0:Y:S01] @!P6 LDG.E.EL.ELL2.256.STRONG.GPU {V_xA[4]}, {V_xA[0]}, [{xOfs}.U32+{L2Base}], 0xff ;")
    emit(f"    [B------:R4:W0:Y:S02] @!P6 LDG.E.EL.ELL2.256.STRONG.GPU {V_xB[4]}, {V_xB[0]}, [{dOfs}.U32+{L2Base}], 0xff ;")

    emit(".np_pair_loop:")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.NE.AND UP0, UPT, {uGrLoopCnt}, URZ, UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.GT.AND UP3, UPT, {uGrLoopCnt}, 0x1, UPT ;")
    emit(f"    [B------:R-:W-:-:S11] USHF.R.U32.HI {uMaskB}, URZ, 0x1, {uMaskA} ;")

    # 1. Step A1 (p > 0)
    emit(f"    [B------:R-:W-:Y:S01] BRA.U !UP0, .np_last_fa1 ;")
    fa1_r7 = [
        f"[B----4-:R-:W-:-:S05] IADD3 {dOfs}, PT, PT, {xOfs}, {uPartStride}, RZ ;",
        f"[B------:R4:W1:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_a[4]}, {V_a[0]}, [{dOfs}.U32+{L2Base}], 0xff ;",
    ]
    fa1_plop = copy8(V_inv, V_yB, tail_stall=5)
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_inv, V_a, V_yA, Rt1, V_inv, V_b, V_yB, Rt2, "np_fa1", COLD_HANDLERS,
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
    sub_dx, corr_dx, _ = emit_2way_submod_ops(Rt1[0:8], V_xA, V_lamA, Rt2[0:8], V_xB, V_lamB, ("P0", "P1"), ("P3", "P4"))
    sub2_add = emit_2way_2p_sub2_ops(V_xA, Rt1[0:8], V_xA, NT_A[0], V_xB, Rt2[0:8], V_xB, NT_B[0], ("P1", "P2"), ("P4", "P5"))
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
        V_yA, V_lamB, V_yB, Rt1, V_yA, V_lamA, V_b, Rt2, "np_fa2", COLD_HANDLERS,
        post_row7_lines=fa2_r7, post_plop_lines=fa2_plop
    ))
    assert COLD_HANDLERS[-1].endswith("BRA.U .ret_ov2_np_fa2 ;")
    COLD_HANDLERS.insert(-1, f"    [B------:R-:W-:-:S13] LOP3.LUT P3, RZ, {V_a[0]}, 0x1, RZ, 0xc0, !PT ;")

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

    # 5. Fused SubMod dy + 2-Way FusedB
    sub_dy, _, cp_dy = emit_2way_submod_ops(V_lamB, V_a, V_a, V_yA, V_lamA, V_yA)
    fb_r7 = [
        f"[B------:R-:W-:Y:S01] BRA.U !UP0, .sk_fb_pfx ;",
        f"[B------:R-:W-:Y:S01] BRA.U !UP3, .fb_pfx_y1 ;",
        f"[B----4-:R-:W-:Y:S01] IADD3 {dOfs}, PT, PT, {xOfs}.reuse, {uCPrev4Ofs}, RZ ;",
        f"[B------:R-:W-:-:S05] IADD3 {TmpA}, PT, PT, {xOfs}, {uCPrev3Ofs}, RZ ;",
        f"[B------:R4:W1:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V_a[4]}, {V_a[0]}, [{dOfs}.U32+{L2Base}], 0xff ;",
        f"[B------:R4:W2:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V_b[4]}, {V_b[0]}, [{TmpA}.U32+{L2Base}], 0xff ;",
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
        V_a, V_yB, V_lamB, Rt1, V_yA, V_b, V_lamA, Rt2, "np_fb", COLD_HANDLERS,
        pre_ops=sub_dy, corr_pair=cp_dy, post_row7_lines=fb_r7, post_plop_lines=fb_plop,
        first_wait="B---3--"
    ))

    # 6. 2-Way Zero-Bank-Clash Fast-Fold SqrAddMod256
    sqr_plop = lds_jX_unpred(idxXA, idxXB, V_xA, V_xB, "W3") + [
        f"[B------:R-:W-:Y:S01] IADD3 {Rt1[0]}, PT, PT, {gID}, {uKangGrInd}, RZ ;",
    ]
    lines.extend("    " + s for s in gen_2way_sqraddmod(
        V_lamB, V_yA, Rt1, V_xA, NT_A, V_lamA, V_yB, Rt2, V_xB, NT_B, "np_sqr", COLD_HANDLERS,
        post_plop_lines=sqr_plop
    ))

    # 7. Store newX + SaveX + Cold LastPnts X (99% skipped!) + Cold DP Skip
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

    COLD_HANDLERS.extend([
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
    sub_fc, _, cp_fc = emit_2way_submod_ops(V_xA, V_yA, V_xA, V_xB, V_yB, V_xB, ("P1", "P2"), ("P4", "P5"))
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
        V_xA, V_lamB, V_yA, Rt1, V_xB, V_lamA, V_yB, Rt2, "np_fc", COLD_HANDLERS,
        add1=Rt1[12:20], add2=Rt2[12:20], corr_pair=cp_fc, post_row7_lines=fc_r7, post_plop_lines=fc_plop,
        first_wait="B---3-5"
    ))

    # 9. Zero-Bubble Interleaved 2-Way Post (with cold LastPnts Y!)
    emit(f"    [B------:R5:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{Rt1[4]}.U32+{L2Base}], {V_yA[0]}, {V_yA[4]}, 0xff ;")
    emit(f"    [B------:R5:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{dOfs}.U32+{L2Base}], {V_yB[0]}, {V_yB[4]}, 0xff ;")
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P0, RZ, {LS}.reuse, {uMaskA}, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P4, RZ, {LS}, {uMaskB}, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P2, RZ, {V_yA[0]}, 0x1, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] LOP3.LUT P5, RZ, {V_yB[0]}, 0x1, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.GE.AND UP0, UPT, {uGrLoopCnt}, URZ, UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] UIMAD {uCallB0}, {uGrLoopCnt}, 0x110, URZ ;")
    emit(f"    [B------:R-:W-:-:S05] IADD3 {TmpA}, PT, PT, {TmpA}, {uGrInd}, {TmpA} ;")
    emit(f"    [B------:R-:W-:-:S04] IADD3 {Rt1[7]}, PT, PT, {TmpA}, -0x200, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] @!P0 SGXT.U32 {idxXA}, {TmpB}, 0x9 ;")
    emit(f"    [B------:R-:W-:-:S04] @!P4 SGXT.U32 {idxXB}, {TmpE}, 0x9 ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U UP4, .cold_lpy ;")
    emit(".ret_lpy:")
    emit(f"    [B------:R-:W-:Y:S01] @!P2 IADD3 {idxXA}, PT, PT, {idxXA}, {hex(INV_FLAG)}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] @!P5 IADD3 {idxXB}, PT, PT, {idxXB}, {hex(INV_FLAG)}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] @P0 LOP3.LUT {LS}, {LS}, {uMaskA}, RZ, 0x30, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] @P0 IADD3 {jmpA}, PT, PT, {jmpA}, {hex(JMP2_FLAG)}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] @P4 IADD3 {jmpB}, PT, PT, {jmpB}, {hex(JMP2_FLAG)}, RZ ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P2, PT, {idxXA}, {Rt1[0]}, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P3, PT, {idxXB}, {Rt1[1]}, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] @P4 LOP3.LUT {LS}, {LS}, {uMaskB}, RZ, 0x30, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] UIADD3 {uKangGrInd}, UPT, UPT, {uKangGrInd}, -{uTwoThrCnt}, URZ ;")
    emit(f"    [B------:R4:W-:Y:S01] STG.E.NA.U16.STRONG.GPU [{TmpA}.U32+{JumpsListBase}], {jmpA} ;")
    emit(f"    [B------:R4:W-:Y:S01] STG.E.NA.U16.STRONG.GPU [{Rt1[7]}.U32+{JumpsListBase}], {jmpB} ;")
    emit(f"    [B------:R-:W-:Y:S01] UIADD3 {uGrInd}, UPT, UPT, {uGrInd}, -{hex(2*2*256)}, URZ ;")
    emit(f"    [B------:R-:W-:-:S07] UIADD3 {uRetB0}, UPT, UPT, -{uCallB0}, __REL__(.np_pair_loop, .LoadX_AB), URZ ;")
    emit(f"    [B------:R-:W-:-:S03] @P2 LOP3.LUT {LS}, {LS}, {uMaskA}, RZ, 0xfc, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] USHF.R.U32.HI {uMaskA}, URZ, 0x2, {uMaskA} ;")
    emit(f"    [B------:R-:W-:Y:S02] @P3 LOP3.LUT {LS}, {LS}, {uMaskB}, RZ, 0xfc, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U !UP0, .np_done ;")
    emit(f"    [B------:R-:W-:Y:S01] @P6 BRXU.U {uCallB}, .LoadX_AB ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .np_pair_loop ;")

    COLD_HANDLERS.extend([
        ".cold_lpy:",
        f"    [B------:R-:W-:Y:S01] IADD3 {Rt1[2]}, PT, PT, {Rt1[4]}, {uTmpTmp0}, RZ ;",
        f"    [B------:R-:W-:-:S05] IADD3 {Rt1[3]}, PT, PT, {dOfs}, {uTmpTmp0}, RZ ;",
        f"    [B------:R5:W-:Y:S01] STG.E.NA.EFL2.256.STRONG.GPU [{Rt1[2]}.U32+{LastPntsBase}], {V_yA[0]}, {V_yA[4]}, 0xff ;",
        f"    [B------:R5:W-:Y:S02] STG.E.NA.EFL2.256.STRONG.GPU [{Rt1[3]}.U32+{LastPntsBase}], {V_yB[0]}, {V_yB[4]}, 0xff ;",
        f"    [B------:R-:W-:Y:S01] BRA.U .ret_lpy ;",
    ])

    # ---- Slim outer iter loop control (dead REDG [InvBase+0x400] removed!) ----
    emit(".np_done:")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.LT.AND UP0, UPT, {uItLoopInd}, {IterCnt}, UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] ULOP3.LUT UP1, {uScratch}, {uItLoopInd}, 0x1, URZ, 0xc0, !UPT ;")
    emit(f"    [B------:R-:W-:Y:S01] UIMAD.WIDE {JumpsListBase}, {uOne}, {hex(HALF_GROUP*256*2)}, {JumpsListBase} ;")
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
    for k in range(HALF_GROUP):
        emit(f"    [B------:R4:W-:Y:S02] STG.E.NA.ELL2.256.STRONG.GPU [{xOfs}.U32+{L2Base}], {SaveRegs[8*k]}, {SaveRegs[8*k+4]}, 0xff ;")
        if k < HALF_GROUP - 1:
            emit(f"    [B----4-:R-:W-:-:S05] IADD3 {xOfs}, PT, PT, {xOfs}, {uGrStride}, RZ ;")
    emit(f"    [B----4-:R-:W-:-:S05] IMAD {yOfs}, {gID}, 0x4, RZ ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E [{yOfs}.U32+{L1S2Base}], {LS} ;")
    emit(f"    [B----4-:R-:W-:-:S05] EXIT ;")

    # ---- Prolog-only Send_ToInv ----
    emit(".Send_ToInv_prolog:")
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S0{'2' if k==7 else '1'}] SHFL.BFLY PT, {EightSaveC[k]}, {V_lamA[k]}, 0x1, 0x1f ;")
    lines.extend("    " + s for s in gen_single_mulmod_v4(EightSaveC, V_lamA, V_xB, Rt1, "ptx1", COLD_HANDLERS, first_wait="B0-----"))
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S0{'2' if k==7 else '1'}] SHFL.BFLY PT, {EightSaveB[k]}, {V_xB[k]}, 0x2, 0x1f ;")
    lines.extend("    " + s for s in gen_single_mulmod_v4(EightSaveB, V_xB, V_lamB, Rt1, "ptx2", COLD_HANDLERS, first_wait="B0-----"))
    emit(f"    [B------:R-:W-:-:S06] SGXT.U32 {jmpA}, {gID}, 0x5 ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P5, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B------:R-:W-:-:S05] MOV {TmpA}, 0x1 ;")
    for k in range(8):
        emit(f"    [B------:R-:W0:Y:S0{'2' if k==7 else '1'}] SHFL.BFLY PT, {EightSaveA[k]}, {V_lamB[k]}, 0x4, 0x1f ;")
    emit(f"    [B------:R-:W2:Y:S02] @P5 ATOMG.E.ADD.EL.STRONG.GPU PT, {V_yA[0]}, [RZ.U32+{InvBase}+0x80], {TmpA} ;")
    lines.extend("    " + s for s in gen_single_mulmod_v4(EightSaveA, V_lamB, V_lamA, Rt1, "ptx3", COLD_HANDLERS, first_wait="B0-----"))
    emit(f"    [B------:R-:W-:Y:S01] SGXT.U32 {Rt1[0]}, {jmpA}, 0x3 ;")
    emit(f"    [B------:R-:W-:-:S05] SHF.R.U32.HI {V_yA[2]}, RZ, 0x5, {gID} ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P1, PT, {Rt1[0]}, RZ, PT ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {V_yA[5]}, {V_yA[2]}, 0x80, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {V_yA[5]}, {jmpA}, 0x4, {V_yA[5]} ;")
    emit(f"    [B------:R4:W-:Y:S02] @P1 STG.E.EL.ELL2.256.STRONG.GPU [{V_yA[5]}.U32+{InvBase}+{hex(0x2400 + 4*32768)}], {V_lamA[0]}, {V_lamA[4]}, 0xff ;")
    emit(f"    [B----4-:R-:W-:-:S03] NOP ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P5, PT, {jmpA}, RZ, PT ;")
    emit(f"    [B--2---:R-:W-:-:S05] @P5 SHF.R.U32.HI {V_yA[1]}, RZ, 0xf, {V_yA[0]} ;")
    emit(f"    [B------:R-:W-:-:S05] @P5 SGXT.U32 {V_yA[0]}, {V_yA[0]}, 0xf ;")
    emit(f"    [B------:R-:W-:-:S04] @P5 IMAD {V_yA[0]}, {V_yA[0]}, 0x4, RZ ;")
    emit(f"    [B------:R-:W-:-:S04] @P5 SHF.L.U32 {V_yA[3]}, {V_yA[1]}, 0xc, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] @P5 IADD3 {V_yA[3]}, PT, PT, {V_yA[3]}, 0x1, {V_yA[2]} ;")
    emit(f"    [B------:R-:W-:-:S06] MEMBAR.ALL.GPU ;")
    emit(f"    [B------:R4:W-:Y:S02] @P5 STG.E.EL.STRONG.GPU [{V_yA[0]}.U32+{InvBase}+0x2400], {V_yA[3]} ;")
    emit(f"    [B----4-:R-:W-:Y:S01] BRA.U .after_prolog ;")

    # ---- Cold local InvMod256 fallback ----
    emit(".label_local_inv:")
    lines.extend("    " + s for s in copy8(TotalReg, V_lamA, tail_stall=1))
    c_li = copy8(V_inv, V_xA, tail_stall=5)
    c_li[0] = c_li[0].replace("[B------:", "[B0-----:")
    lines.extend("    " + s for s in c_li)
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .InvMod256_begin ;")
    emit(".after_local_inv:")
    lines.extend("    " + s for s in copy8(V_lamA, TotalReg, tail_stall=5))
    emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {jmpB}, {gID}, 0x8 ;")
    emit(f"    [B------:R-:W-:-:S05] LOP3.LUT {TmpA}, {jmpB}, 0x18, RZ, 0xc0, !PT ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.U .label_local_inv_ret ;")

    # ---- Paired LoadX_AB / SaveX_AB tables ----
    emit(".LoadX_AB:")
    for p in range(PAIR_CNT):
        lines.extend("    " + s for s in copy16_interleaved(
            V_xA, SaveRegs[8*(2*p+1):8*(2*p+2)], V_xB, SaveRegs[8*(2*p):8*(2*p+1)], tail_stall=1
        ))
        emit(f"    [B------:R-:W-:Y:S01] BRXU.U {uRetB} ;")

    emit(".SaveX_AB:")
    for p in range(PAIR_CNT):
        lines.extend("    " + s for s in copy16_interleaved(
            SaveRegs[8*(2*p+1):8*(2*p+2)], V_yA, SaveRegs[8*(2*p):8*(2*p+1)], V_yB, tail_stall=1
        ))
        emit(f"    [B------:R-:W-:Y:S01] BRXU.U {uRetB} ;")

    # ======================== INVERTER SMs (w6_7sm: 6 warps/InvSM = 42 active warps!) ========================
    emit(".inv_sm_begin:")
    if max_inv_warps_per_sm < 8:
        emit(f"    [B------:R-:W-:-:S06] SGXT.U32 R20, {gID}, 0x8 ;")
        emit(f"    [B------:R-:W-:-:S13] ISETP.GE.AND P5, PT, R20, {hex(max_inv_warps_per_sm*32)}, PT ;")
        emit(f"    [B------:R-:W-:Y:S01] @P5 EXIT ;")
    emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {InvLaneID}, {gID}, 0x5 ;")
    emit(f"    [B------:R-:W-:Y:S01] UISETP.EQ.AND UP2, UPT, URZ, URZ, UPT ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P6, PT, {InvLaneID}, RZ, PT ;")
    emit(f"    [B------:R-:W-:-:S05] MOV {TmpA}, 0x1 ;")
    emit(".inv_main_loop:")
    emit(f"    [B------:R-:W0:Y:S02] @P6 ATOMG.E.ADD.EL.STRONG.GPU PT, {xOfs}, [RZ.U32+{InvBase}], {TmpA} ;")
    emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P0, PT, RZ, RZ, PT ;")
    emit(f"    [B0-----:R-:W0:Y:S03] SHFL.IDX PT, {xOfs}, {xOfs}, RZ, 0x1f ;")
    emit(f"    [B0-----:R-:W-:-:S05] SHF.R.U32.HI {yOfs}, RZ, 0xa, {xOfs} ;")
    emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {xOfs}, {xOfs}, 0xa ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {xOfs}, {xOfs}, {hex(4*32)}, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {xOfs}, {InvLaneID}, 0x4, {xOfs} ;")

    emit(".inv_wait32_loop:")
    emit(f"    [B------:R-:W0:Y:S02] @P0 LDG.E.EL.STRONG.GPU {EightSaveA[0]}, [{xOfs}.U32+{InvBase}+0x2400] ;")
    emit(f"    [B0-----:R-:W-:-:S05] SHF.R.U32.HI {EightSaveA[1]}, RZ, 0xc, {EightSaveA[0]} ;")
    emit(f"    [B------:R-:W-:-:S06] SGXT.U32 {EightSaveA[2]}, {EightSaveA[0]}, 0xc ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.NE.AND P1, PT, {EightSaveA[2]}, RZ, PT ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P1, PT, {EightSaveA[1]}, {yOfs}, P1 ;")
    emit(f"    [B------:R-:W-:-:S13] PLOP3.LUT P0, PT, P0, P1, PT, 0x20, 0x0 ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, .inv_wait32_end ;")
    emit(f"    [B------:R-:W0:Y:S02] @P6 LDG.E.STRONG.GPU {cOfs}, [RZ.U32+{InvBase}+0x100] ;")
    emit(f"    [B0-----:R-:W0:Y:S03] SHFL.IDX PT, {cOfs}, {cOfs}, RZ, 0x1f ;")
    emit(f"    [B0-----:R-:W-:-:S13] ISETP.GT.AND P1, PT, {cOfs}, {uStopThr}, PT ;")
    emit(f"    [B------:R-:W-:Y:S01] BRA.CONV P1, ~URZ, .inv_end ;")
    emit(f"    [B------:R-:W-:-:S01] BRA.U .inv_wait32_loop ;")

    emit(".inv_wait32_end:")
    emit(f"    [B------:R-:W-:-:S05] IADD3 {yOfs}, PT, PT, {yOfs}, 0x1, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] SHF.L.U32 {yOfs}, {yOfs}, 0xc, RZ ;")
    emit(f"    [B----4-:R-:W-:-:S05] IADD3 {EightSaveA[2]}, PT, PT, {EightSaveA[2]}, -0x1, RZ ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {cOfs}, {EightSaveA[2]}, {hex(4*32)}, RZ ;")
    emit(f"    [B------:R-:W0:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {EightSaveB[4]}, {EightSaveB[0]}, [{cOfs}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 0x00)}], 0xff ;")
    emit(f"    [B------:R-:W0:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {EightSaveC[4]}, {EightSaveC[0]}, [{cOfs}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 0x20)}], 0xff ;")
    emit(f"    [B------:R-:W1:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {EightD[4]}, {EightD[0]}, [{cOfs}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 0x40)}], 0xff ;")
    emit(f"    [B------:R-:W2:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {EightE[4]}, {EightE[0]}, [{cOfs}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 0x60)}], 0xff ;")
    emit(f"    [B012---:R-:W-:Y:S01] NOP ;")

    lines.extend("    " + s for s in gen_2way_mulmod(EightSaveB, EightSaveC, EightF, Rt1, EightD, EightE, EightH, Rt2, "im_pair", COLD_HANDLERS))
    lines.extend("    " + s for s in gen_single_mulmod_v4(EightF, EightH, V_inv, Rt1, "im_comb", COLD_HANDLERS))

    emit(f"    [B------:R-:W-:Y:S01] BRA.U .InvMod256_begin ;")
    emit(".after_inv_call:")

    lines.extend("    " + s for s in gen_2way_mulmod(V_xA, EightH, V_xB, Rt1, V_xA, EightF, V_a, Rt2, "iu_p1", COLD_HANDLERS))
    lines.extend("    " + s for s in gen_2way_mulmod(V_xB, EightSaveC, InvOut0, Rt1, V_xB, EightSaveB, InvOut1, Rt2, "iu_p2", COLD_HANDLERS))
    emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 2048*128 + 0x00)}], {InvOut0[0]}, {InvOut0[4]}, 0xff ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 2048*128 + 0x20)}], {InvOut1[0]}, {InvOut1[4]}, 0xff ;")
    lines.extend("    " + s for s in gen_2way_mulmod(
        V_a, EightE, InvOut2, Rt1, V_a, EightD, InvOut3, Rt2, "iu_p3", COLD_HANDLERS,
        post_plop_lines=[f"[B------:R-:W-:Y:S01] IMAD {yOfs}, {EightSaveA[2]}, 0x4, RZ ;"]
    ))
    emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 2048*128 + 0x40)}], {InvOut2[0]}, {InvOut2[4]}, 0xff ;")
    emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 2048*128 + 0x60)}], {InvOut3[0]}, {InvOut3[4]}, 0xff ;")
    emit(f"    [B----4-:R-:W-:-:S06] MEMBAR.ALL.GPU ;")
    emit(f"    [B------:R4:W-:Y:S02] REDG.E.OR.EL.STRONG.GPU [{yOfs}.U32+{InvBase}+{hex(0x2400 + 4*32768 + 2*2048*128)}], {TmpA} ;")
    emit(f"    [B----4-:R-:W-:Y:S01] BRA.U .inv_main_loop ;")

    emit(".inv_end:")
    emit(f"    [B------:R-:W-:Y:S01] MOV {cOfs}, {hex(0x2400 + 4*32768 + 2*2048*128)} ;")
    for k in range(4):
        emit(f"    [B------:R-:W-:Y:S01] MOV {V_b[k]}, 0x100 ;")
    emit(f"    [B------:R-:W-:-:S05] IMAD {cOfs}, {InvLaneID}, 0x20, {cOfs} ;")
    for off in range(0, 0x2000, 0x400):
        s = "02" if off == 0x1C00 else "01"
        emit(f"    [B------:R4:W-:Y:S{s}] STG.E.EL.ELL2.256.STRONG.GPU [{cOfs}.U32+{InvBase}+{hex(off)}], {V_b[0]}, {V_b[0]}, 0xff ;")
    emit(f"    [B----4-:R-:W-:-:S05] EXIT ;")

    lines.extend(COLD_HANDLERS)
    lines.extend(build_opt_invmod256("kernelA"))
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
    return resolved


if __name__ == "__main__":
    default_out = os.path.join(DIST_DIR, "kernel_sm120_stage10_5090.cubin")
    out_cubin = sys.argv[1] if len(sys.argv) > 1 else default_out
    max_w = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    margin = int(sys.argv[3], 0) if len(sys.argv) > 3 else 0x60

    ka = build_stage10_5090_kernel_a(max_inv_warps_per_sm=max_w, stop_thr_margin=margin)
    kb = build_dropin_turbo_kernel_b(regcount=128, use_ef64=True)
    stdout, opex = assemble_cubin(kb + [""] + ka, out_cubin, keep_sass=bool(os.environ.get("KEEP_SASS")))
    print(f"Built {out_cubin} (KernelA: {len(ka)} lines, KernelB: {len(kb)} lines, .reuse={sum(l.count('.reuse') for l in ka)})")
    print(stdout.strip())
    if opex is not None:
        print(f"nvdisasm OPEX errors: {opex} (vs RetiredCoder's 171)")
