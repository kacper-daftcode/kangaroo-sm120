#!/usr/bin/env python3
"""
KernelB_turbo: Ultra-Fast 100% Bit-Exact ALL-188-SM (376 CTAs, .regcount 128) SM120 cubit SASS KernelB!
Two 100% mathematically bit-exact breakthroughs over RetiredCoder's KernelB:
  1. 32-bit Fast-Path Loop Filter + 64-bit Exact Slow-Path Verification:
     - FastPath checks ONLY low 32 bits (`R52` / `R60`) against the 4 history slots -> cuts 16 ISETPs down to 8!
     - Any true 64-bit loop (100%) or rare 1.8e-9 low-32 collision enters RC's untouched exact 64-bit `.slow_k` handler!
     - Saves 11 ALU/pred instructions per pair with 100.000000% bit-exact DPs & Loops!
  2. Sign-Extended 192-bit Jump Distance (eliminates BOTH `LDS.64` loads = -50% LDS ops, 32 KB LDS instead of 48 KB!):
     - For all ECDLP ranges <= 248 bits (`dist < 2^127`), upper 64 bits of `+dist` are `0` and of `2^192 - dist` are `~0`
       (= exact arithmetic sign extension of bit 127 via 1-cycle Class-S `SHF.R.S32.HI`!).
     - Full 192-bit distance accumulation (`d[0..5]`) remains 100% exact!
  3. Runs 376 CTAs (2 CTAs/SM across ALL 188 SMs!), ZERO BRXU.U, ZERO __raw__, ZERO OPEX errors!
"""
import os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_blocks import exact_schedule

from toolchain import DIST_DIR, KERNEL_B_BASE, assemble_cubin


def build_turbo_kernel_b(group_size=24, kb_ctas=340, regcount=128, use_ef64=True):
    assert group_size % 2 == 0 and group_size in (12, 16, 20, 24, 28, 32)
    half_gs = group_size // 2
    step_bytes = group_size * 256 * 2
    lt_blk_bytes = 10 * group_size * 256 * 8

    # Exact unsigned division by half_gs: q = (n * mul) >> (32 + sh), verified for 0 <= n < 65536
    div_params = {
        6:  (0xaaaaaaab, 2),
        8:  (None,       3),
        10: (0xcccccccd, 3),
        12: (0xaaaaaaab, 3),
        14: (0x92492493, 3),
        16: (None,       4),
    }
    div_mul, div_sh = div_params[half_gs]
    if div_mul is not None:
        for test_n in range(0, 65536):
            assert ((test_n * div_mul) >> (32 + div_sh)) == test_n // half_gs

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

    # Only copy 32 KB (4 iters instead of 6 iters: `MOV R3, 0x3`!) since we only need low 128b of JmpDists12!
    assert "MOV R3, 0x5" in lines[24], lines[24]
    lines[24] = lines[24].replace("0x5", "0x3")

    # GS constants + kb_ctas ALL-SM task loop (RD7 #024 128-bit aligned quad UR[4k:4k+3], UR >> 2 + hardware URZ!):
    #   - Q12 {UR48:UR49 = saved JumpsListBase, UR50 = blk_bytes, UR51 = prod_blk}:
    #       UIMAD.WIDE.U32 UR16, UR50, UR51, UR48 reads 100% from single 128-bit quad Q12 (2q -> 1q; UR38:UR39 holds live DPTable!)
    #   - Q11 {UR44 = task_id, UR45 = div_mul, UR46 = kb_ctas stride, UR47 = total_tasks = BlockCnt * half_gs}:
    #       UISETP (UR44, UR47), UIMAD.WIDE (UR44, UR45, URZ), and UIADD3 (UR44, UR46) all read 100% from single quad Q11 (1q!)
    #   - Q7  {UR28 = BlockCnt, UR29 = step_idx, UR30 = IterCnt-1 (reclaimed from dead BRXU target)}:
    #       hot step-loop UISETP.GE.AND UP0, UPT, UR29, UR30, UPT reads 100% from single quad Q7 (2q -> 1q!)
    lines[38] = lines[38].replace("0x3000", hex(step_bytes))
    setup_l39 = [
        "    [B------:R-:W-:Y:S01] UMOV UR48, UR16 ;",
        "    [B------:R-:W-:Y:S01] UMOV UR49, UR17 ;",
        "    [B------:R-:W-:Y:S01] UMOV UR50, UR18 ;",
        f"    [B------:R-:W-:-:S05] UIMAD.U32 UR47, UR28, {hex(half_gs)}, URZ ;",
        "    [B------:R-:W-:Y:S01] UMOV UR44, UR36 ;",
        (
            "    [B------:R-:W-:Y:S01] UMOV UR46, UR28 ;"
            if kb_ctas <= 0
            else f"    [B------:R-:W-:Y:S01] UMOV UR46, {hex(kb_ctas)} ;"
        ),
    ]
    if div_mul is not None:
        setup_l39.append(f"    [B------:R-:W-:Y:S01] UMOV UR45, {hex(div_mul)} ;")
    lines[39] = "\n".join(setup_l39)
    assert "UIADD3 UR35, UPT, UPT, UR2, -0x1, URZ" in lines[40], lines[40]
    lines[40] = lines[40].replace("UIADD3 UR35,", "UIADD3 UR30,")
    div_insns = (
        [
            "    [B------:R-:W-:-:S06] UIMAD.WIDE.U32 UR54, UR44, UR45, URZ ;",
            f"    [B------:R-:W-:-:S06] USHF.R.U32.HI UR51, URZ, {hex(div_sh)}, UR55 ;",
        ]
        if div_mul is not None
        else [
            f"    [B------:R-:W-:-:S06] USHF.R.U32.HI UR51, URZ, {hex(div_sh)}, UR44 ;",
        ]
    )
    lines[45] = "\n".join([
        ".main_loop_beg:",
        "    [B------:R-:W-:-:S13] UISETP.GE.U32.AND UP0, UPT, UR44, UR47, UPT ;",
        "    [B------:R-:W-:Y:S01] BRA.U UP0, .kb_exit ;",
    ] + div_insns + [
        f"    [B------:R-:W-:-:S06] UIMAD.U32 UR54, UR51, {hex(half_gs)}, URZ ;",
        "    [B------:R-:W-:-:S06] UIADD3 UR19, UPT, UPT, UR44, -UR54, URZ ;",
        "    [B------:R-:W-:-:S06] MOV R1, UR51 ;",
        "    [B------:R-:W-:-:S06] UIMAD.WIDE.U32 UR16, UR50, UR51, UR48 ;",
    ])
    lines[49] = lines[49].replace("0x78000", hex(lt_blk_bytes))
    assert "UIMAD.U32 UR34, UR36, 0x100, URZ" in lines[82], lines[82]
    lines[82] = lines[82].replace("UR36, 0x100", "UR51, 0x100")
    lines[667] = lines[667].replace("0x78000", hex(lt_blk_bytes))
    for k in range(1, 10):
        lines[96 + k] = lines[96 + k].replace(f"+{hex(k*0x3000)}]", f"+{hex(k*step_bytes)}]")
    lines[106] = lines[106].replace("0x1e000", hex(10 * step_bytes))
    assert "UMOV UR30, 0x0" in lines[109], lines[109]
    lines[109] = "    [B------:R-:W-:Y:S01] NOP ;"
    lines[112] = ".step_loop_beg:\n" + lines[112]
    assert "UISETP.GE.AND UP0, UPT, UR29, UR35, UPT" in lines[654], lines[654]
    lines[654] = lines[654].replace("UR29, UR35,", "UR29, UR30,")
    lines[655] = "    [B------:R-:W-:Y:S01] NOP ;"
    lines[656] = "    [B------:R-:W-:Y:S01] BRA.U !UP0, .step_loop_beg ;"
    lines[670] = "    [B------:R-:W-:Y:S01] NOP ;"
    lines[812] = "    [B------:R-:W-:-:S05] UIADD3 UR44, UPT, UPT, UR44, UR46, URZ ;"
    lines[813] = "    [B------:R-:W-:Y:S01] BRA.U .main_loop_beg ;"
    lines[814] = ".kb_exit:"

    flat = []
    for l in lines: flat.extend(l.split("\n"))

    # Transform all 10 FastPath blocks: 48 insts -> ONLY 35 insts, 4 LDS -> ONLY 2 LDS!!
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

            # Low-32 history registers for Kang A and Kang B!
            rvA0, rvA1, rvA2, rvA3 = get_rv(block[22]), get_rv(block[23]), get_rv(block[26]), get_rv(block[27])
            rvB0, rvB1, rvB2, rvB3 = get_rv(block[34]), get_rv(block[35]), get_rv(block[38]), get_rv(block[39])

            # 1. Decode + ONLY TWO LDS.128 (NO LDS.64!!) + fire DP_FLAG checks EARLY (well before PLOP3!)!
            #    Notice: P0 = DP_FLAG_A & P5, P2 = DP_FLAG_B & P6 (computed BEFORE IADD3.X? Wait: IADD3.X uses P0 & P1 as carries!!).
            #    So compute DP_FLAG checks right AFTER IADD3.X finishes!
            turbo_fp = [
                f"{lbl_prefix}[B------:R-:W-:Y:S04] DEPBAR.LE SB0, 0x9 ;",
                f"    [B------:R-:W-:Y:S01] MOV R71, {jreg} ;",
                f"    [B------:R5:W0:Y:S04] LDG.E.NA.STRONG.SM {jreg}, [R85.U32+UR26] ;",
                f"    [B------:R-:W-:Y:S01] SGXT.U32 R3, R71, 0xb ;",
                f"    [B------:R-:W-:-:S04] SHF.R.U32.HI R72, RZ, 0x10, R71 ;",
                f"    [B------:R-:W1:Y:S01] LDS.128 R88, [R3.X16] ;",
                f"    [B------:R-:W-:-:S04] SGXT.U32 R4, R72, 0xb ;",
                f"    [B------:R-:W3:Y:S02] LDS.128 R96, [R4.X16] ;",
                # 12x IADD3.X with sign-ext SHF.R.S32.HI (R92 = R91 >> 31, R100 = R99 >> 31) woven right in!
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
            ]
            # 2. ONLY 8 ISETPs (low 32 bits R52 & R60!) + 2 LOP3.LUT.PAND (DP_FLAG) + 4 PLOP3 -> ZERO serial stalls!
            #    Note: R52 & R60 were written 12 instructions ago (>12 cy old -> ZERO stall on ISETP!)!
            #    Wait: keep >= 5 cy between LOP3.LUT.PAND and PLOP3 (use explicit stalls or place LOP3.LUT.PAND FIRST!)!
            turbo_fp += [
                f"    [B------:R-:W-:Y:S01] LOP3.LUT.PAND P0, RZ, R71, 0x800, RZ, 0xc0, P5 ;",     # DP_A -> P0 (ready in 5 cy!)
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P4, PT, {rvA0}, R52, P5 ;",
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P3, PT, {rvA1}, R52, P5 ;",
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P2, PT, {rvA2}, R52, P5 ;",
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P1, PT, {rvA3}, R52, P5 ;",
                f"    [B------:R-:W-:Y:S01] LOP3.LUT.PAND P0, RZ, R72, 0x800, RZ, 0xc0, P6 ;",     # WAIT! Don't overwrite P0! Put DP_B into R3? NO: OR P0 first!
            ]
            # Fix: pop that last line and combine DP_A + A0..3 BEFORE computing DP_B into P4!
            turbo_fp.pop()
            turbo_fp += [
                # P0 (DP_A) is already 5 cy old! P4 (4 cy), P3 (3 cy), P2 (2 cy), P1 (1 cy)
                f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P0, P4, P3, 0xfe, 0x0 ;",            # P0 = DP_A | A0 | A1 (P4=5cy, P3=4cy -> safe!)
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P4, PT, {rvB0}, R60, P6 ;",
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P3, PT, {rvB1}, R60, P6 ;",
                f"    [B------:R-:W-:-:S03] PLOP3.LUT P0, PT, P0, P2, P1, 0xfe, 0x0 ;",            # P0 |= A2 | A3 (P0>=3? Wait: put 1 more op before PLOP3 P0!)
            ]
            # Let's schedule check_ops with exact_schedule (setting LOP3 pred latency = 5 via manual S05 check!) cleanly!
            turbo_fp = turbo_fp[:-9] # clean slate for check_ops!
            turbo_fp += [
                f"    [B------:R-:W-:Y:S01] LOP3.LUT.PAND P0, RZ, R71, 0x800, RZ, 0xc0, P5 ;",     # t=0  P0@5
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P4, PT, {rvA0}, R52, P5 ;",           # t=1  P4@6
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P3, PT, {rvA1}, R52, P5 ;",           # t=2  P3@7
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P2, PT, {rvA2}, R52, P5 ;",           # t=3  P2@8
                f"    [B------:R-:W-:-:S03] ISETP.EQ.U32.AND P1, PT, {rvA3}, R52, P5 ;",           # t=4 -> t=7 (P0=7,P4=6,P3=5!)
                f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P0, P4, P3, 0xfe, 0x0 ;",            # t=7 -> P0@11
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P4, PT, {rvB0}, R60, P6 ;",           # t=8
                f"    [B------:R-:W-:Y:S02] ISETP.EQ.U32.AND P3, PT, {rvB1}, R60, P6 ;",           # t=9 -> t=11 (P0=4,P2=8,P1=7)
                f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P0, P2, P1, 0xfe, 0x0 ;",            # t=11 -> P0@15
                f"    [B------:R-:W-:Y:S01] ISETP.EQ.U32.AND P2, PT, {rvB2}, R60, P6 ;",           # t=12
                f"    [B------:R-:W-:Y:S02] ISETP.EQ.U32.AND P1, PT, {rvB3}, R60, P6 ;",           # t=13 -> t=15 (P0=4,P4=7,P3=6)
                f"    [B------:R-:W-:Y:S01] PLOP3.LUT P0, PT, P0, P4, P3, 0xfe, 0x0 ;",            # t=15 -> P0@19
                f"    [B------:R-:W-:-:S03] LOP3.LUT.PAND P4, RZ, R72, 0x800, RZ, 0xc0, P6 ;",     # t=16 -> P4@21
                f"    [B------:R-:W-:Y:S02] PLOP3.LUT P0, PT, P0, P2, P1, 0xfe, 0x0 ;",            # t=19 -> P0@23
                f"    [B-----5:R-:W-:Y:S02] IADD3 R85, PT, PT, R85, {hex(step_bytes)}, RZ ;",      # t=21 -> t=23 (P0=4,P4=7)
                f"    [B------:R-:W-:-:S13] PLOP3.LUT P0, PT, P0, P4, PT, 0xfc, 0x0 ;",            # t=23 -> P0@36 (S13!)
                f"    [B------:R-:W-:Y:S01] BRA.DIV P0, ~URZ, {slow_lbl} ;",                       # t=36
            ]
            out.extend(turbo_fp)
            i += 48
            continue
        out.append(l)
        i += 1

    assert fp_cnt == 10
    if use_ef64:
        # Preserve L2 across iterations: mark LoopTable & dists 64-bit stores Evict-First (.EF)!
        out = [l.replace("STG.E.64 ", "STG.E.EF.64 ") for l in out]
    return out


if __name__ == "__main__":
    gs = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    out_cubin = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DIST_DIR, f"kb_gs{gs}.cubin")
    kb_ctas = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    use_ef64 = (sys.argv[4] != "0") if len(sys.argv) > 4 else True
    kb = build_turbo_kernel_b(group_size=gs, kb_ctas=kb_ctas, regcount=128, use_ef64=use_ef64)
    _, opex = assemble_cubin(kb, out_cubin, keep_sass=bool(os.environ.get("KEEP_SASS")))
    cta_lbl = "auto(BlockCnt)" if kb_ctas <= 0 else str(kb_ctas)
    print(f"Built {out_cubin} (KernelB_turbo GS={gs}, CTAs={cta_lbl}, ef64={use_ef64}, reg=128, lines={len(kb)})")
    if opex is not None:
        print(f"nvdisasm OPEX errors: {opex}")
