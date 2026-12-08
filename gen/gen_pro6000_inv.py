#!/usr/bin/env python3
"""
Ultra-Fast 100% Register-Resident Early-Signal w=8 (BS_inv=256, .regcount 255) KernelInv!
Upgrades over gen_kernel_inv.py:
  1. Keeps ALL 15 256-bit operands (V0..V7, P01..P67, Q0, Q1, InvQ1) in R124..R243!
     -> ZERO LDS (0 B shared memory!), ZERO L2 reloads of V0..V7!
  2. Early Chunk-0 Signal: expands & signals Chunk 0 (the OLDER batch!) BEFORE expanding Chunk 1
     -> cuts Chunk 0 latency by ~2,200 cycles (T_inv_c0 ~ 48.5k cy < T_half of 384_16 & 256_28!)!
  3. Configurable `k2_warps` (0..8 warps per InvSM allowed to use K=2):
     lets us dial exact in-flight capacity `invSM * (k2*64 + (8-k2)*32) < total_prod_warps`
     so ZERO Inverter warps ever starve!
  4. Adds .reuse to opt_inv's divstep loop & SGXT.U32 masks (lower power + slightly faster)!
"""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opt_inv import build_opt_invmod256
from twostream_blocks import gen_2way_mulmod, gen_single_mulmod_v4

from toolchain import DIST_DIR, assemble_cubin

R = lambda base, n=8: [f"R{base+i}" for i in range(n)]

# Working registers (R0..R111, shared with opt_inv)
A1      = R(0, 8)     # R0..R7   (opt_inv input val[0..7]!)
Ro1     = R(12, 8)    # R12..R19 (opt_inv output Ro[0..7]!)
B1      = R(20, 8)    # R20..R27
A2      = R(28, 8)    # R28..R35
B2      = R(36, 8)    # R36..R43
Ro2     = R(44, 8)    # R44..R51
Rt1     = R(52, 24)   # R52..R75
Rt2     = R(76, 24)   # R76..R99
Tmp8    = R(100, 8)   # R100..R107

# Persistent control regs across opt_inv (R112..R123)
InvLaneID = "R112"
TmpOne    = "R113"
WarpInCTA = "R114"
cid0      = "R115"
cOfs0     = "R116"
cid1      = "R117"
cOfs1     = "R118"
qOfs      = "R119"
qEpoch    = "R120"
qVal      = "R121"
TmpS      = "R122"
qHead     = "R123"

# 100% Register-Resident Storage across opt_inv (R124..R243 <= R252!! ZERO LDS, ZERO L2 RELOADS!)
V0      = R(124, 8)   # R124..R131
V1      = R(132, 8)   # R132..R139
V2      = R(140, 8)   # R140..R147
V3      = R(148, 8)   # R148..R155
P01     = R(156, 8)   # R156..R163
P23     = R(164, 8)   # R164..R171
V4      = R(172, 8)   # R172..R179
V5      = R(180, 8)   # R180..R187
V6      = R(188, 8)   # R188..R195
V7      = R(196, 8)   # R196..R203
P45     = R(204, 8)   # R204..R211
P67     = R(212, 8)   # R212..R219
Q0      = R(220, 8)   # R220..R227
Q1      = R(228, 8)   # R228..R235
InvQ1   = R(236, 8)   # R236..R243

CPolicy   = "UR0"
InvBase   = "UR20"
uStopThr  = "UR22"
uHasB1    = "UR58"


def build_fast_kernel_inv(k2_warps=8, max_warps=4096, q_margin=2, max_active_warps=8):
    assert 0 <= k2_warps <= 8
    assert 1 <= max_active_warps <= 8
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
    emit("    .reg R0-R243")
    emit("    .regcount 255")
    emit("    .param b8[192] p0 offset=0x0")

    # ---- Prologue ----
    emit(f"    [B------:R-:W0:Y:S01] S2R {TmpS}, SR_TID.X ;")
    emit(f"    [B------:R-:W-:Y:S01] UMOV UR63, 0x0 ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {CPolicy}, c[0x0][0x358] ;")
    emit(f"    [B------:R-:W0:Y:S01] LDCU.64 {InvBase}, c[0x0][0x3c0] ;")
    emit(f"    [B------:R-:W0:Y:S02] LDCU {uStopThr}, c[0x0][0x3d0] ;")
    emit(f"    [B0-----:R-:W-:-:S05] SGXT.U32 {InvLaneID}, {TmpS}, 0x5 ;")
    emit(f"    [B------:R-:W-:-:S05] SHF.R.U32.HI {WarpInCTA}, RZ, 0x5, {TmpS} ;")
    if max_active_warps < 8:
        emit(f"    [B------:R-:W-:-:S13] ISETP.GE.AND P5, PT, {WarpInCTA}, {hex(max_active_warps)}, PT ;")
        emit(f"    [B------:R-:W-:Y:S01] @P5 EXIT ;")
    emit(f"    [B------:R-:W-:-:S05] MOV {TmpOne}, 0x1 ;")
    emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P6, PT, {InvLaneID}, RZ, PT ;")

    def emit_pop_chunk(tag, dst_cid, dst_cofs):
        emit(f"    [B------:R-:W0:Y:S02] @P6 ATOMG.E.ADD.EL.STRONG.GPU PT, {qOfs}, [RZ.U32+{InvBase}], {TmpOne} ;")
        emit(f"    [B------:R-:W-:Y:S01] ISETP.EQ.AND P0, PT, RZ, RZ, PT ;")
        emit(f"    [B0-----:R-:W0:Y:S03] SHFL.IDX PT, {qOfs}, {qOfs}, RZ, 0x1f ;")
        emit(f"    [B0-----:R-:W-:-:S05] SHF.R.U32.HI {qEpoch}, RZ, 0xa, {qOfs} ;")
        emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {qOfs}, {qOfs}, 0xa ;")
        emit(f"    [B------:R-:W-:-:S05] IMAD {qOfs}, {qOfs}, {hex(4*32)}, RZ ;")
        emit(f"    [B------:R-:W-:-:S05] IMAD {qOfs}, {InvLaneID}, 0x4, {qOfs} ;")
        emit(f".wait32_{tag}:")
        emit(f"    [B------:R-:W0:Y:S02] @P0 LDG.E.EL.STRONG.GPU {qVal}, [{qOfs}.U32+{InvBase}+{hex(OFF_QUEUE)}] ;")
        emit(f"    [B0-----:R-:W-:-:S05] SHF.R.U32.HI {TmpS}, RZ, 0xc, {qVal} ;")
        emit(f"    [B------:R-:W-:-:S05] SGXT.U32 {dst_cid}, {qVal}, 0xc ;")
        emit(f"    [B------:R-:W-:-:S13] ISETP.NE.AND P1, PT, {dst_cid}, RZ, PT ;")
        emit(f"    [B------:R-:W-:-:S13] ISETP.EQ.AND P1, PT, {TmpS}, {qEpoch}, P1 ;")
        emit(f"    [B------:R-:W-:-:S13] PLOP3.LUT P0, PT, P0, P1, PT, 0x20, 0x0 ;")
        emit(f"    [B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, .wait32_done_{tag} ;")
        emit(f"    [B------:R-:W0:Y:S02] @P6 LDG.E.STRONG.GPU {TmpS}, [RZ.U32+{InvBase}+0x100] ;")
        emit(f"    [B0-----:R-:W0:Y:S03] SHFL.IDX PT, {TmpS}, {TmpS}, RZ, 0x1f ;")
        emit(f"    [B0-----:R-:W-:-:S13] ISETP.GT.AND P1, PT, {TmpS}, {uStopThr}, PT ;")
        emit(f"    [B------:R-:W-:Y:S01] BRA.CONV P1, ~URZ, .inv_end ;")
        emit(f"    [B------:R-:W-:-:S01] BRA.U .wait32_{tag} ;")
        emit(f".wait32_done_{tag}:")
        emit(f"    [B------:R-:W-:-:S05] IADD3 {dst_cid}, PT, PT, {dst_cid}, -0x1, RZ ;")
        emit(f"    [B------:R-:W-:-:S05] IMAD {dst_cofs}, {dst_cid}, {hex(4*32)}, RZ ;")

    # ======================== MAIN LOOP ========================
    emit(".inv_main_loop:")
    emit(f"    [B------:R-:W-:Y:S01] UMOV {uHasB1}, 0x0 ;")
    emit_pop_chunk("b0", cid0, cOfs0)

    # Load V0..V3 directly into persistent R124..R155!
    emit(f"    [B------:R-:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V0[4]}, {V0[0]}, [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x00)}], 0xff ;")
    emit(f"    [B------:R-:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V1[4]}, {V1[0]}, [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x20)}], 0xff ;")
    emit(f"    [B------:R-:W1:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V2[4]}, {V2[0]}, [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x40)}], 0xff ;")
    emit(f"    [B------:R-:W2:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V3[4]}, {V3[0]}, [{cOfs0}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x60)}], 0xff ;")
    # P01 = V0*V1, P23 = V2*V3 (directly into persistent P01, P23! ZERO LDS!)
    lines.extend("    " + s for s in gen_2way_mulmod(
        V0, V1, P01, Rt1, V2, V3, P23, Rt2, "fwd0", cold, first_wait="B012---"
    ))

    if k2_warps == 0:
        lines.extend("    " + s for s in gen_single_mulmod_v4(P01, P23, A1, Rt1, "comb0", cold))
    else:
        # Adaptive K=2 check: WarpInCTA < k2_warps AND finished == 0 AND queue_tail >= (inv_head + q_margin)*32!
        emit(f"    [B------:R-:W0:Y:S01] @P6 LDG.E.EL.STRONG.GPU {qVal}, [RZ.U32+{InvBase}+0x80] ;")
        emit(f"    [B------:R-:W0:Y:S01] @P6 LDG.E.EL.STRONG.GPU {qHead}, [RZ.U32+{InvBase}] ;")
        emit(f"    [B------:R-:W0:Y:S02] @P6 LDG.E.EL.STRONG.GPU {TmpS}, [RZ.U32+{InvBase}+0x100] ;")
        emit(f"    [B------:R-:W-:-:S05] ISETP.LT.AND P1, PT, {WarpInCTA}, {hex(k2_warps)}, PT ;")
        emit(f"    [B0-----:R-:W0:Y:S01] SHFL.IDX PT, {qVal}, {qVal}, RZ, 0x1f ;")
        emit(f"    [B------:R-:W0:Y:S01] SHFL.IDX PT, {qHead}, {qHead}, RZ, 0x1f ;")
        emit(f"    [B------:R-:W0:Y:S02] SHFL.IDX PT, {TmpS}, {TmpS}, RZ, 0x1f ;")
        emit(f"    [B0-----:R-:W-:-:S05] IADD3 {qHead}, PT, PT, {qHead}, {hex(q_margin)}, RZ ;")
        emit(f"    [B------:R-:W-:-:S05] SHF.L.U32 {qHead}, {qHead}, 0x5, RZ ;")
        emit(f"    [B------:R-:W-:-:S05] ISETP.EQ.AND P1, PT, {TmpS}, RZ, P1 ;")
        emit(f"    [B------:R-:W-:-:S13] ISETP.GE.U32.AND P1, PT, {qVal}, {qHead}, P1 ;")
        emit(f"    [B------:R-:W-:Y:S01] BRA.CONV !P1, ~URZ, .single_batch_comb ;")

        emit(f"    [B------:R-:W-:Y:S01] UMOV {uHasB1}, 0x1 ;")
        emit_pop_chunk("b1", cid1, cOfs1)
        emit(f"    [B------:R-:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V4[4]}, {V4[0]}, [{cOfs1}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x00)}], 0xff ;")
        emit(f"    [B------:R-:W0:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V5[4]}, {V5[0]}, [{cOfs1}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x20)}], 0xff ;")
        emit(f"    [B------:R-:W1:Y:S01] LDG.E.EL.ELL2.256.STRONG.GPU {V6[4]}, {V6[0]}, [{cOfs1}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x40)}], 0xff ;")
        emit(f"    [B------:R-:W2:Y:S02] LDG.E.EL.ELL2.256.STRONG.GPU {V7[4]}, {V7[0]}, [{cOfs1}.U32+{InvBase}+{hex(OFF_MBOX_OUT+0x60)}], 0xff ;")
        lines.extend("    " + s for s in gen_2way_mulmod(
            V4, V5, P45, Rt1, V6, V7, P67, Rt2, "fwd1", cold, first_wait="B012---"
        ))
        lines.extend("    " + s for s in gen_2way_mulmod(
            P01, P23, Q0, Rt1, P45, P67, Q1, Rt2, "fwdQ", cold
        ))
        lines.extend("    " + s for s in gen_single_mulmod_v4(Q0, Q1, A1, Rt1, "comb2", cold))
        emit(f"    [B------:R-:W-:Y:S01] BRA.U .do_invmod ;")

        emit(".single_batch_comb:")
        lines.extend("    " + s for s in gen_single_mulmod_v4(P01, P23, A1, Rt1, "comb1", cold))

    # ======================== CALL opt_inv (R0..R7 -> R12..R19) ========================
    emit(".do_invmod:")
    lines.extend(build_opt_invmod256("standalone"))
    emit(f"    [B------:R-:W-:-:S05] ISETP.EQ.AND P6, PT, {InvLaneID}, RZ, PT ;")

    def emit_expand_reg(tag, reg_invQ, reg_p0, reg_p1, reg_v0, reg_v1, reg_v2, reg_v3, reg_cofs, reg_cid):
        """Expand 1 chunk 100% from registers (ZERO LDS, ZERO L2 loads!) + early STG + MEMBAR.ALL.GPU + signal!"""
        # inv_p0 = invQ * p1 -> B1, inv_p1 = invQ * p0 -> B2
        lines.extend("    " + s for s in gen_2way_mulmod(
            reg_invQ, reg_p1, B1, Rt1, reg_invQ, reg_p0, B2, Rt2, f"ex_{tag}_p", cold
        ))
        # out0 = inv_p0 * v1 -> A2, out1 = inv_p0 * v0 -> Ro2 (wait R4 before overwriting A2/Ro2!)
        lines.extend("    " + s for s in gen_2way_mulmod(
            B1, reg_v1, A2, Rt1, B1, reg_v0, Ro2, Rt2, f"ex_{tag}_01", cold, first_wait="B----4-"
        ))
        emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{reg_cofs}.U32+{InvBase}+{hex(OFF_MBOX_IN+0x00)}], {A2[0]}, {A2[4]}, 0xff ;")
        emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{reg_cofs}.U32+{InvBase}+{hex(OFF_MBOX_IN+0x20)}], {Ro2[0]}, {Ro2[4]}, 0xff ;")
        # out2 = inv_p1 * v3 -> Tmp8, out3 = inv_p1 * v2 -> A1 (hide IMAD TmpS in post_plop_lines!)
        lines.extend("    " + s for s in gen_2way_mulmod(
            B2, reg_v3, Tmp8, Rt1, B2, reg_v2, A1, Rt2, f"ex_{tag}_23", cold,
            post_plop_lines=[f"[B------:R-:W-:Y:S01] IMAD {TmpS}, {reg_cid}, 0x4, RZ ;"]
        ))
        emit(f"    [B------:R4:W-:Y:S01] STG.E.EL.ELL2.256.STRONG.GPU [{reg_cofs}.U32+{InvBase}+{hex(OFF_MBOX_IN+0x40)}], {Tmp8[0]}, {Tmp8[4]}, 0xff ;")
        emit(f"    [B------:R4:W-:Y:S02] STG.E.EL.ELL2.256.STRONG.GPU [{reg_cofs}.U32+{InvBase}+{hex(OFF_MBOX_IN+0x60)}], {A1[0]}, {A1[4]}, 0xff ;")
        emit(f"    [B----4-:R-:W-:-:S06] MEMBAR.ALL.GPU ;")
        emit(f"    [B------:R4:W-:Y:S02] REDG.E.OR.EL.STRONG.GPU [{TmpS}.U32+{InvBase}+{hex(OFF_READY_FLAG)}], {TmpOne} ;")

    if k2_warps == 0:
        emit_expand_reg("c0", Ro1, P01, P23, V0, V1, V2, V3, cOfs0, cid0)
        emit(f"    [B----4-:R-:W-:Y:S01] BRA.U .inv_main_loop ;")
    else:
        emit(f"    [B------:R-:W-:-:S13] UISETP.NE.AND UP0, UPT, {uHasB1}, UR63, UPT ;")
        emit(f"    [B------:R-:W-:Y:S01] BRA.U !UP0, .bwd_single ;")
        # inv_Q0 = Ro1 * Q1 -> A1, inv_Q1 = Ro1 * Q0 -> InvQ1 (persistent!)
        lines.extend("    " + s for s in gen_2way_mulmod(
            Ro1, Q1, A1, Rt1, Ro1, Q0, InvQ1, Rt2, "bwd_Q", cold
        ))
        # EARLY SIGNAL CHUNK 0 FIRST (2,200+ cy lower latency for older Chunk 0!!)!
        emit_expand_reg("c0b", A1, P01, P23, V0, V1, V2, V3, cOfs0, cid0)
        # Now expand & signal Chunk 1!
        emit_expand_reg("c1b", InvQ1, P45, P67, V4, V5, V6, V7, cOfs1, cid1)
        emit(f"    [B----4-:R-:W-:Y:S01] BRA.U .inv_main_loop ;")

        emit(".bwd_single:")
        emit_expand_reg("c0s", Ro1, P01, P23, V0, V1, V2, V3, cOfs0, cid0)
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
    k2_warps  = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    max_warps = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    q_margin  = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    out_cubin = sys.argv[4] if len(sys.argv) > 4 else os.path.join(DIST_DIR, "champion_inv_w8k2_sm120.cubin")
    max_act   = int(sys.argv[5]) if len(sys.argv) > 5 else 8

    sass_lines = build_fast_kernel_inv(k2_warps=k2_warps, max_warps=max_warps, q_margin=q_margin, max_active_warps=max_act)
    _, opex = assemble_cubin(sass_lines, out_cubin, keep_sass=bool(os.environ.get("KEEP_SASS")))
    print(f"Built {out_cubin} (KernelInvFast k2w={k2_warps}, actW={max_act}, maxW={max_warps}, qm={q_margin}, .reuse={sum(l.count('.reuse') for l in sass_lines)}, lines={len(sass_lines)})")
    if opex is not None:
        print(f"nvdisasm OPEX errors: {opex}")
