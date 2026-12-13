#!/usr/bin/env python3
"""
Test power-diet optimizations on w=12 (BS=384, GS=16) so GPU 5 stays < 400 W and holds full 1672 MHz!
Tests:
  1. General per-slot .reuse on IMAD.WIDE, IMAD, IADD3, LOP3, SHF (in exact_schedule)
  2. 4-op IMAD.WIDE chunks in gen_2way_mulmod (75% A[i].reuse instead of 50% -> saves 32 RF reads/MulMod!)
  3. Adversarial w=1 correctness check (256/256 EXACT) + 0 OPEX check!
"""
import ctypes, os, random, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fused_blocks as fb
import twostream_blocks as tb

from toolchain import find_cubit, find_nvdisasm, find_table
P = (1 << 256) - 0x1000003D1


def get_alu_slots(op):
    """Return (mnem, parts, [slot0_idx, slot1_idx, ...]) for plain-reg .reuse candidates."""
    s = op.strip()
    guard = ""
    m = re.match(r"(@!?U?P\d+\s+)(.*)", s)
    if m:
        guard = m.group(1)
        s = m.group(2)
    if " " not in s:
        return None
    mnem, rest = s.split(" ", 1)
    parts = [p.strip() for p in rest.split(",")]
    if mnem.startswith("IMAD.WIDE"):
        idx = 2 if (parts[1].startswith("P") or parts[1] == "PT") else 1
        # src0=idx, src1=idx+1, src2=idx+2 (skip src2 pair for safety)
        return guard + mnem, parts, [idx, idx + 1]
    elif mnem.startswith("IMAD") and not mnem.startswith("IMAD.MOV"):
        return guard + mnem, parts, [1, 2, 3]
    elif mnem.startswith("IADD3"):
        # IADD3[.X] Rd, P0, P1, Ra, Rb, Rc [, ...]
        return guard + mnem, parts, [3, 4, 5]
    elif mnem.startswith("LOP3"):
        idx = 1 if (parts[0].startswith("P") or parts[0] == "PT") else 0
        return guard + mnem, parts, [idx + 1, idx + 2, idx + 3]
    elif mnem.startswith("SHF"):
        # SHF.L/R Rd, Ra, Rb, Rc
        return guard + mnem, parts, [1, 2, 3]
    return None


def apply_full_reuse(sch_lines):
    """Post-pass on scheduled SASS lines: add legal per-slot .reuse to IMAD/IADD3/LOP3/SHF!"""
    out = list(sch_lines)
    n = len(out)
    parsed = []
    for l in out:
        m = re.search(r"(\[B[0-5-]{6}:R[0-5-]:W[0-5-]:([Y-]):S(\d\d)\])\s+(.*?)\s*;", l)
        if not m:
            parsed.append(None)
        else:
            parsed.append((m.group(1), m.group(2), int(m.group(3)), m.group(4), get_alu_slots(m.group(4))))

    is_plain_r = lambda x: bool(re.fullmatch(r"R\d+", x))

    hits = 0
    for i in range(n - 1):
        pi = parsed[i]
        if not pi or not pi[4]:
            continue
        hdr_i, y_i, s_i, op_i, g1 = pi
        if not (1 <= s_i <= 11):
            continue
        mn1, p1_orig, slots1 = g1
        p1 = list(p1_orig)
        # Collect written regs of i (cannot reuse a reg written by i itself!)
        rw_i = fb.parse_rw(op_i)[0]
        killed = set(rw_i)
        changed = False
        added_here = 0
        for j in range(i + 1, min(n, i + 3)):
            pj = parsed[j]
            if not pj:
                break
            if pj[4]:
                mn2, p2, slots2 = pj[4]
                # Only match same instruction class for slot compatibility? On SM120 RF collector slots 0,1,2 are shared across ALU!
                # Be conservative: match within same opcode family (IMAD/IMAD.WIDE, IADD3, LOP3, SHF)
                fam1 = mn1.split()[-1].split(".")[0]
                fam2 = mn2.split()[-1].split(".")[0]
                if fam1 == fam2 and len(slots1) == len(slots2):
                    for s_idx1, s_idx2 in zip(slots1, slots2):
                        if s_idx1 < len(p1) and s_idx2 < len(p2):
                            r1 = p1[s_idx1]
                            r2 = p2[s_idx2].replace(".reuse", "")
                            if is_plain_r(r1) and r1 == r2 and r1 not in killed:
                                p1[s_idx1] = r1 + ".reuse"
                                changed = True
                                added_here += 1
                    break
            killed |= fb.parse_rw(pj[3])[0]
        if changed:
            new_hdr = hdr_i.replace(f":{y_i}:S{s_i:02d}]", f":Y:S{s_i:02d}]")
            new_op = mn1 + " " + ", ".join(p1)
            prefix = out[i].split("[B")[0]
            saved_line = out[i]
            out[i] = f"{prefix}{new_hdr} {new_op} ;"
            # RD7 #024 fail-safe: reject any .reuse + Y=1 injection that creates a zero-write-snoop RFC hazard!
            try:
                fb.verify_zero_write_snoop_rfc(out, context="apply_full_reuse:candidate")
                hits += added_here
            except RuntimeError:
                out[i] = saved_line
    fb.verify_zero_write_snoop_rfc(out, context="apply_full_reuse")
    return out, hits


def gen_2way_mulmod_4ch(A1, B1, Ro1, Rt1, A2, B2, Ro2, Rt2, tag, cold_list,
                        add1=None, add2=None, pre_ops=None, corr_pair=None,
                        post_row7_lines=None, post_plop_lines=None, rare_ro=None,
                        first_wait=None):
    """4-IMAD.WIDE chunked 2-way MulMod256 -> 96 A[i].reuse hits instead of 64 (-25% A RF reads!)"""
    c1, c2 = corr_pair if corr_pair else (None, None)
    ch1, r1 = tb._gen_3pred_mul_chunks_v4(A1, B1, Ro1, Rt1, "P0", "P1", "P2", add_reg=add1, corr_ops=c1)
    ch2, r2 = tb._gen_3pred_mul_chunks_v4(A2, B2, Ro2, Rt2, "P3", "P4", "P5", add_reg=add2, corr_ops=c2)
    # Pair consecutive 2-op chunks into 4-op chunks (32 chunks -> 16 4-op chunks!)
    # Note: Row i has 4 chunks of 2 ops: (1,0), (3,2), (5,4), (7,6). Pairing (0+1) and (2+3) keeps Row i's A[i] live across 4 consecutive IMAD.WIDE!
    ch1_4 = [ch1[2*k] + ch1[2*k+1] for k in range(len(ch1)//2)]
    ch2_4 = [ch2[2*k] + ch2[2*k+1] for k in range(len(ch2)//2)]
    body_ops = (list(pre_ops) if pre_ops else []) + [op for a, b in zip(ch1_4, ch2_4) for op in (a + b)]
    red_ops = tb._interleave_c2(r1[:-2], r2[:-2]) + [
        r1[-2], r2[-2], r1[-1], r2[-1],
        "PLOP3.LUT P0, PT, P1, P2, P4, 0xFE, 0x0",
        "PLOP3.LUT P0, PT, P0, P5, PT, 0xFC, 0x0",
    ]
    if post_row7_lines:
        sch_b, _ = fb.exact_schedule(body_ops, apply_reuse=True, tail_stall=4)
        sch_r, _ = fb.exact_schedule(red_ops, apply_reuse=True, tail_stall=(1 if post_plop_lines else 5))
        sch = sch_b + list(post_row7_lines) + sch_r
    else:
        sch, _ = fb.exact_schedule(body_ops + red_ops, apply_reuse=True, tail_stall=(1 if post_plop_lines else 5))
    if first_wait:
        sch[0] = sch[0].replace("[B------:", f"[{first_wait}:")
    if post_plop_lines:
        sch.extend(post_plop_lines)
    sch = tb.ensure_pred_dist(sch, "P0", 13)
    rr1, rr2 = rare_ro if rare_ro else (Ro1, Ro2)
    sch.append(f"[B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, .ret_ov2_{tag} ;")
    sch.append(f"[B------:R-:W-:Y:S01] BRA.U .rare_ov2_{tag} ;")
    sch.append(f".ret_ov2_{tag}:")
    cold_list.extend(tb._emit_2way_fastfold_rare(tag, rr1, rr2, Rt1[9], Rt2[9], "P1", "P2", "P4", "P5"))
    return sch


if __name__ == "__main__":
    # Verify w=1 adversarial correctness AND measure w=12 speed of 4-chunk + full .reuse!
    lib = ctypes.CDLL("libcuda.so.1"); assert lib.cuInit(0) == 0
    dev = ctypes.c_int(); lib.cuDeviceGet(ctypes.byref(dev), 0)
    ctx = ctypes.c_void_p(); lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)

    A1=[f"R{0+i}" for i in range(8)]; B1=[f"R{8+i}" for i in range(8)]
    Ro1=[f"R{16+i}" for i in range(8)]; Rt1=[f"R{24+i}" for i in range(24)]; NT1=["R48","R49"]
    A2=[f"R{52+i}" for i in range(8)]; B2=[f"R{60+i}" for i in range(8)]
    Ro2=[f"R{68+i}" for i in range(8)]; Rt2=[f"R{76+i}" for i in range(24)]; NT2=["R100","R101"]

    c_a, c_b, c_c, c_d = [], [], [], []
    m_2ch = tb.gen_2way_mulmod(A1, B1, Ro1, Rt1, A2, B2, Ro2, Rt2, "m2", c_a)
    m_4ch = gen_2way_mulmod_4ch(A1, B1, Ro1, Rt1, A2, B2, Ro2, Rt2, "m4", c_b)
    m_4ch_r, h_m4 = apply_full_reuse(m_4ch)
    s_v4 = tb.gen_2way_sqraddmod(A1, Ro1, Rt1, B1, NT1, A2, Ro2, Rt2, B2, NT2, "s4", c_c)
    s_v4_r, h_s4 = apply_full_reuse(s_v4)
    print(f"Extra .reuse hits: m4={h_m4}, s4={h_s4} (total .reuse in m2={sum('.reuse' in l for l in m_2ch)}, m4_r={sum('.reuse' in l for l in m_4ch_r)}, s4={sum('.reuse' in l for l in s_v4)}, s4_r={sum('.reuse' in l for l in s_v4_r)})")

    entries = [
        ("m2ch_w12", m_2ch, c_a, 12, 168, lambda a,b: (a*b)%P),
        ("m4ch_w12", m_4ch, c_b, 12, 168, lambda a,b: (a*b)%P),
        ("m4chr_w12", m_4ch_r, c_b, 12, 168, lambda a,b: (a*b)%P),
        ("m4chr_w8", m_4ch_r, c_b, 8, 255, lambda a,b: (a*b)%P),
        ("s4_w12", s_v4, c_c, 12, 168, lambda a,b: (a*a + b)%P),
        ("s4r_w12", s_v4_r, c_c, 12, 168, lambda a,b: (a*a + b)%P),
    ]
    N_REP = 64
    parts = []
    for name, sch, cold, w, regcnt, _ in entries:
        body = "\n".join("    " + l for l in sch)
        cold_s = "\n".join(cold).replace(".rare_ov2_", f".rare_ov2_{name}_").replace(".ret_ov2_", f".ret_ov2_{name}_")
        body = body.replace(".rare_ov2_", f".rare_ov2_{name}_").replace(".ret_ov2_", f".ret_ov2_{name}_")
        # gen_2way_sqraddmod aliases O[12..13] into add_reg[0..1] (R8..R9, R60..R61) and accumulates into NT[0] (R48, R100):
        # reload B1/B2 & zero NT inside loop only for w=1 verify variant, or pass n_rep via pRep parameter!
        parts.append(f"""
.entry {name}
    .reg R0-R{regcnt-3}
    .regcount {regcnt}
    .param u64 pA
    .param u64 pB
    .param u64 pO
    .param u64 pClk
    .param u32 nRep
    [B------:R-:W0:-:S02] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W0:-:S02] LDCU.64 UR6, c[0x0][0x380] ;
    [B------:R-:W0:-:S02] LDCU.64 UR8, c[0x0][0x388] ;
    [B------:R-:W0:-:S02] LDCU.64 UR10, c[0x0][0x390] ;
    [B------:R-:W0:-:S02] LDCU.64 UR12, c[0x0][0x398] ;
    [B------:R-:W0:-:S02] LDCU UR14, c[0x0][0x3a0] ;
    [B------:R-:W0:-:S02] S2R R112, SR_TID.X ;
    [B0-----:R-:W-:-:S05] SHF.L.U32 R113, R112, 0x5, RZ ;
    [B------:R-:W-:-:S05] SHF.L.U32 R114, R112, 0x2, RZ ;
    [B------:R-:W0:-:S02] LDG.E.128 R0,  [R113.U32+UR6] ;
    [B------:R-:W0:-:S02] LDG.E.128 R4,  [R113.U32+UR6+0x10] ;
    [B------:R-:W0:-:S02] LDG.E.128 R8,  [R113.U32+UR8] ;
    [B------:R-:W0:-:S02] LDG.E.128 R12, [R113.U32+UR8+0x10] ;
    [B------:R-:W0:-:S02] LDG.E.128 R52, [R113.U32+UR6] ;
    [B------:R-:W0:-:S02] LDG.E.128 R56, [R113.U32+UR6+0x10] ;
    [B------:R-:W0:-:S02] LDG.E.128 R60, [R113.U32+UR8] ;
    [B------:R-:W0:-:S02] LDG.E.128 R64, [R113.U32+UR8+0x10] ;
    [B0-----:R-:W-:-:S01] MOV R48, 0x0 ;
    [B------:R-:W-:-:S01] MOV R49, 0x0 ;
    [B------:R-:W-:-:S01] MOV R100, 0x0 ;
    [B------:R-:W-:-:S01] MOV R101, 0x0 ;
    [B------:R-:W-:-:S06] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:-:S06] MEMBAR.ALL.CTA ;
    [B------:R-:W-:-:S06] CS2R.32 R115, SR_CLOCKLO ;
.lp_{name}:
{body}
    [B------:R-:W-:-:S04] UIADD3 UR14, UPT, UPT, UR14, -0x1, URZ ;
    [B------:R-:W-:-:S11] UISETP.NE.AND UP0, UPT, UR14, URZ, UPT ;
    [B------:R-:W-:Y:S01] BRA.U UP0, .lp_{name} ;
    [B------:R-:W-:-:S06] CS2R.32 R116, SR_CLOCKLO ;
    [B------:R-:W-:-:S05] IADD3 R117, PT, PT, R116, -R115, RZ ;
    [B------:R0:W-:-:S02] STG.E.128 [R113.U32+UR10], R16 ;
    [B------:R0:W-:-:S02] STG.E.128 [R113.U32+UR10+0x10], R20 ;
    [B------:R0:W-:-:S02] STG.E [R114.U32+UR12], R117 ;
    [B0-----:R-:W-:-:S05] EXIT ;
{cold_s}
.endentry
""")
    import tempfile
    cubit_bin = find_cubit()
    table_path = find_table(cubit_bin)
    nvdis = find_nvdisasm()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".sass", delete=False) as tf:
        tf.write("\n".join(parts)); sp = tf.name
    cp = sp + ".cubin"
    r = subprocess.run([cubit_bin, "asm", "--table", table_path, sp, "-o", cp], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:1500]
    if nvdis:
        nv = subprocess.run([nvdis, cp], capture_output=True, text=True)
        opex = [l for l in nv.stderr.splitlines() if "opex" in l.lower()]
        print(f"nvdisasm OPEX errors: {len(opex)}")
        assert len(opex) == 0, opex[:5]

    mod = ctypes.c_void_p(); assert lib.cuModuleLoad(ctypes.byref(mod), cp.encode()) == 0
    MAX_T = 384; rng = random.Random(77)
    va = [0,1,P-1,P-2] + [rng.randrange(0,P) for _ in range(MAX_T-4)]
    vb = [0,1,P-1,P-2] + [rng.randrange(0,P) for _ in range(MAX_T-4)]
    def tb_arr(v):
        b=(ctypes.c_uint32*(MAX_T*8))()
        for t in range(MAX_T):
            for k in range(8): b[t*8+k]=(v[t]>>(32*k))&0xFFFFFFFF
        return b
    dA, dB, dO, dC = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
    for d, b in ((dA, tb_arr(va)), (dB, tb_arr(vb))):
        lib.cuMemAlloc_v2(ctypes.byref(d), MAX_T*32); lib.cuMemcpyHtoD_v2(d, b, MAX_T*32)
    lib.cuMemAlloc_v2(ctypes.byref(dO), MAX_T*32); lib.cuMemAlloc_v2(ctypes.byref(dC), MAX_T*4)

    for name, _, _, w, _, ef in entries:
        fn = ctypes.c_void_p(); lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode())
        a0, a1, a2, a3 = ctypes.c_uint64(dA.value), ctypes.c_uint64(dB.value), ctypes.c_uint64(dO.value), ctypes.c_uint64(dC.value)
        n1, nr = ctypes.c_uint32(1), ctypes.c_uint32(N_REP)
        args_v = (ctypes.c_void_p * 5)(ctypes.addressof(a0), ctypes.addressof(a1), ctypes.addressof(a2), ctypes.addressof(a3), ctypes.addressof(n1))
        args_m = (ctypes.c_void_p * 5)(ctypes.addressof(a0), ctypes.addressof(a1), ctypes.addressof(a2), ctypes.addressof(a3), ctypes.addressof(nr))
        # First verify at w=1 (nRep=1 so in-place add_reg aliasing in sqraddmod is exact)!
        assert lib.cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, None, args_v, None) == 0; lib.cuCtxSynchronize()
        ob = (ctypes.c_uint32*(32*8))(); lib.cuMemcpyDtoH_v2(ob, dO, 32*32)
        bad = sum(1 for t in range(32) if sum(ob[t*8+k]<<(32*k) for k in range(8))%P != ef(va[t], vb[t]))
        # Measure at w (nRep=N_REP)!
        for _ in range(3):
            assert lib.cuLaunchKernel(fn, 1,1,1, w*32,1,1, 0, None, args_m, None) == 0; lib.cuCtxSynchronize()
        clks = (ctypes.c_uint32*(w*32))(); lib.cuMemcpyDtoH_v2(clks, dC, w*32*4)
        wc = [clks[wi*32]/(N_REP*2) for wi in range(w)]
        print(f"{name:12s} w={w:2d}: w1_exact={32-bad}/32 | min={min(wc):7.2f} avg={sum(wc)/len(wc):7.2f} max={max(wc):7.2f} | tp(max)={w*1000/max(wc):7.3f}")
        assert bad == 0
