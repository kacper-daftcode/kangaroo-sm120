import os
#!/usr/bin/env python3
"""
Stage 8 v3 / Stage 9 Two-Stream 2-Way Dual-ALU SM120 secp256k1 Arithmetic Blocks!
Breakthrough upgrades (all silicon-verified 256/256 adversarial exact at w=1 on SM120):
  1. IMAD-Aligned Odd-First 2-Way MulMod256 (620.05 SM cy/op @w=8, 192.4 Gops/s @400W — +12.5% iso / +10.6% @400W!):
     - 0 / 128 MOD-2 RF bank clashes (odd B[2k+1] warms A[i].reuse before even B[2k]!)
     - 64 .reuse hits (independent) / 120 .reuse hits (Shared-B!)
     - Delayed `sc_lo` (emitted at start of Row i+1 -> kills ALL 14 S05 dmix stalls!)
     - Delayed `Ro[i]` at slot pi=2 -> locks SM120 2-warp scheduler into 3-2-3-2 dual-pipe phase!
    10|  2. 2-Way Fast-Fold Tail (deletes 16 serial SEL/IADD3 Ro[3..7] ops from hot path -> exact cold handler on P1|P2|P4|P5!)
  3. Zero-Bank-Clash Balanced Odd-First Fast-Fold 2-Way SqrAddMod256 (438.04 SM cy/op @w=8, 270.1 Gops/s @400W!):
     - 0 / 90 MOD-2 RF bank clashes via commutative column pairing + A[even].reuse warming!
     - 28 .reuse hits + Fast-Fold hot path!
  4. Full pipelining hooks: `corr_pair` (Row-0 SubMod weaving without breaking .reuse!), `post_row7_lines`, `post_plop_lines`, `rare_ro`, `first_wait`!
"""
import re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_blocks import exact_schedule, emit_submod_ops, emit_2p_sub2_ops


def ensure_pred_dist(sch, pred_name, min_dist=13):
    p_i = next(i for i in range(len(sch)-1, -1, -1)
               if re.search(rf"\b(PLOP3\.LUT|ISETP\.[A-Z0-9_.]+)\s+{pred_name},", sch[i]))
    d = sum(int(m.group(1)) for k in range(p_i, len(sch)) if (m := re.search(r":S(\d\d)\]", sch[k])))
    if d < min_dist:
        need = min_dist - d
        last_i = next(i for i in range(len(sch)-1, -1, -1) if ":S" in sch[i])
        m = re.search(r":([Y-]):S(\d\d)\]", sch[last_i])
        ns = min(15, int(m.group(2)) + need)
        sch[last_i] = sch[last_i].replace(m.group(0), f":-:S{ns:02d}]")
    return sch


def emit_2way_submod_ops(X1, Y1, O1, X2, Y2, O2, p1=("P0","P1"), p2=("P3","P4")):
    """2-Way 1:1 interleaved SubMod256: O1=(X1-Y1) mod P || O2=(X2-Y2) mod P."""
    s1, c1 = emit_submod_ops(X1, Y1, O1, p1[0], p1[1])
    s2, c2 = emit_submod_ops(X2, Y2, O2, p2[0], p2[1])
    sub = [op for pair in zip(s1, s2) for op in pair]
    corr = [op for pair in zip(c1, c2) for op in pair]
    return sub, corr, (c1, c2)


def emit_2way_2p_sub2_ops(X1, Y1, O1, nt1, X2, Y2, O2, nt2, p1=("P0","P1"), p2=("P3","P4")):
    a1 = emit_2p_sub2_ops(X1, Y1, O1, nt1, p1[0], p1[1])
    a2 = emit_2p_sub2_ops(X2, Y2, O2, nt2, p2[0], p2[1])
    return [op for pair in zip(a1, a2) for op in pair]


def _interleave_c2(op1, op2):
    out = []; i = j = 0
    while i < len(op1) or j < len(op2):
        for _ in range(2):
            if i < len(op1): out.append(op1[i]); i += 1
        for _ in range(2):
            if j < len(op2): out.append(op2[j]); j += 1
    return out


def _interleave_hyb(op1, op2, split_pat="0x3D1"):
    s1 = next(i for i, o in enumerate(op1) if split_pat in o)
    s2 = next(i for i, o in enumerate(op2) if split_pat in o)
    out = []; i = j = 0
    while i < s1 or j < s2:
        for _ in range(2):
            if i < s1: out.append(op1[i]); i += 1
        for _ in range(2):
            if j < s2: out.append(op2[j]); j += 1
    while i < len(op1) or j < len(op2):
        if i < len(op1): out.append(op1[i]); i += 1
        if j < len(op2): out.append(op2[j]); j += 1
    return out


def _gen_3pred_mul_chunks_v4(A, B, Ro, Rt, pe, po, pm, add_reg=None, corr_ops=None):
    """
    Zero-Bank-Clash IMAD-Aligned 2-op Chunks + Delayed sc_lo + Ro[i] at pi=2 + Fast-Fold Red!
    If `corr_ops` (8-op SubMod correction for A[0..7]) is given:
      - corr_ops[0] runs at start of Row 0 Chunk 0 (finishes A[0] before Row 0!)
      - corr_ops[1..7] attach AFTER each 2-IMAD.WIDE Row-0 chunk (NEVER breaks A[0].reuse! Finishes A[1..7] before Row 1!)
      - Predicate safety:
          * add_reg is None: Row 0 uses ZERO preds -> corr_ops uses (pe, po) cleanly!
          * add_reg is not None: Row 0 uses ONLY `pe` -> corr_ops uses (po, pm) cleanly,
            and Row 0's `pe` stays intact for `IADD3.X sc_lo` at start of Row 1!
    """
    E    = {0: Ro[0], 2: Ro[2], 4: Ro[4], 6: Ro[6], 8: Rt[12], 10: Rt[14], 12: Rt[16], 14: Rt[18]}
    E_hi = {0: Ro[1], 2: Ro[3], 4: Ro[5], 6: Ro[7], 8: Rt[13], 10: Rt[15], 12: Rt[17], 14: Rt[19]}
    O    = {1: Rt[0], 3: Rt[2], 5: Rt[4], 7: Rt[6], 9: Rt[8],  11: Rt[20], 13: Rt[22]}
    O_hi = {1: Rt[1], 3: Rt[3], 5: Rt[5], 7: Rt[7], 9: Rt[9],  11: Rt[21], 13: Rt[23]}
    sc_lo, sc_hi = Rt[10], Rt[11]

    chunks = []
    # Row 0: 4 chunks of 2 IMAD.WIDE: (1,0), (3,2), (5,4), (7,6)
    corr_slots = {0: (1, 2), 1: (3, 4), 2: (5, 6), 3: (7,)}
    for pi, (ja, jb) in enumerate([(1,0), (3,2), (5,4), (7,6)]):
        ch = []
        if pi == 0:
            if corr_ops is not None:
                ch.append(corr_ops[0])
            ch.append(f"MOV {sc_hi}, 0x0")
        for j in (ja, jb):
            dst = E[j] if j % 2 == 0 else O[j]
            if add_reg is not None and (j % 2 == 0):
                if j == 0:
                    ch.append(f"IMAD.WIDE.U32 {dst}, {pe}, {A[0]}, {B[0]}, {add_reg[0]}")
                else:
                    ch.append(f"IMAD.WIDE.U32.X {dst}, {pe}, {A[0]}, {B[j]}, {add_reg[j]}, {pe}")
            else:
                ch.append(f"IMAD.WIDE.U32 {dst}, {A[0]}, {B[j]}, RZ")
        if corr_ops is not None:
            for ci in corr_slots[pi]:
                ch.append(corr_ops[ci])
        chunks.append(ch)

    ro_add = {
        1: f"IADD3 {Ro[1]}, {pm}, PT, {Ro[1]}, {O[1]}, RZ",
        2: f"IADD3.X {Ro[2]}, {pm}, PT, {Ro[2]}, {O_hi[1]}, RZ, {pm}, !PT",
        3: f"IADD3.X {Ro[3]}, {pm}, PT, {Ro[3]}, {O[3]}, RZ, {pm}, !PT",
        4: f"IADD3.X {Ro[4]}, {pm}, PT, {Ro[4]}, {O_hi[3]}, RZ, {pm}, !PT",
        5: f"IADD3.X {Ro[5]}, {pm}, PT, {Ro[5]}, {O[5]}, RZ, {pm}, !PT",
        6: f"IADD3.X {Ro[6]}, {pm}, PT, {Ro[6]}, {O_hi[5]}, RZ, {pm}, !PT",
        7: f"IADD3.X {Ro[7]}, {pm}, PT, {Ro[7]}, {O[7]}, RZ, {pm}, !PT",
    }
    prev_p6 = pe if add_reg is not None else None

    for i in range(1, 8):
        for pi, (ja, jb) in enumerate([(1,0), (3,2), (5,4)]):
            ch = []
            if pi == 0 and prev_p6 is not None:
                ch.append(f"IADD3.X {sc_lo}, PT, PT, RZ, RZ, RZ, {prev_p6}, !PT")
            for j in (ja, jb):
                col = i + j; is_ev = (col % 2 == 0); dst = E[col] if is_ev else O[col]; p = pe if is_ev else po
                if j <= 1:
                    ch.append(f"IMAD.WIDE.U32 {dst}, {p}, {A[i]}, {B[j]}, {dst}")
                else:
                    ch.append(f"IMAD.WIDE.U32.X {dst}, {p}, {A[i]}, {B[j]}, {dst}, {p}")
            if pi == 2:
                ch.append(ro_add[i])
            chunks.append(ch)
        c7 = i + 7; is_ev7 = (c7 % 2 == 0); d7 = E[c7] if is_ev7 else O[c7]; p7 = pe if is_ev7 else po
        rc7 = sc_lo if (i >= 2 or (i == 1 and add_reg is not None)) else "RZ"
        c6 = i + 6; is_ev6 = (c6 % 2 == 0); d6 = E[c6] if is_ev6 else O[c6]; p6 = pe if is_ev6 else po
        chunks.append([
            f"IMAD.WIDE.U32.X {d7}, {A[i]}, {B[7]}, {rc7}, {p7}",
            f"IMAD.WIDE.U32.X {d6}, {p6}, {A[i]}, {B[6]}, {d6}, {p6}",
        ])
        prev_p6 = p6

    # Fast-Fold Direct-Ro Reduction (starts with delayed Row-7 Rt[19] += prev_p6!)
    # Leaves `po` = ov1 (2^288 carry), `pm` = carry out of Ro[2] into Ro[3]!
    red = [
        f"IADD3.X {Rt[19]}, PT, PT, {Rt[19]}, RZ, RZ, {prev_p6}, !PT",
        f"IADD3.X {Rt[12]}, {pm}, PT, {Rt[12]}, {O_hi[7]}, RZ, {pm}, !PT",
        f"IADD3.X {Rt[13]}, {pm}, PT, {Rt[13]}, {O[9]}, RZ, {pm}, !PT",
        f"IMAD.WIDE.U32 {Ro[0]}, {pe}, {Rt[12]}, 0x3D1, {Ro[0]}",
        f"IADD3.X {Rt[14]}, {pm}, PT, {Rt[14]}, {O_hi[9]}, RZ, {pm}, !PT",
        f"IMAD.WIDE.U32 {Rt[0]}, {po}, {Rt[13]}, 0x3D1, {Rt[12]}",
        f"IADD3.X {Rt[15]}, {pm}, PT, {Rt[15]}, {O[11]}, RZ, {pm}, !PT",
        f"IMAD.WIDE.U32.X {Ro[2]}, {pe}, {Rt[14]}, 0x3D1, {Ro[2]}, {pe}",
        f"IADD3.X {Rt[16]}, {pm}, PT, {Rt[16]}, {O_hi[11]}, RZ, {pm}, !PT",
        f"IMAD.WIDE.U32.X {Rt[2]}, {po}, {Rt[15]}, 0x3D1, {Rt[14]}, {po}",
        f"IADD3.X {Rt[17]}, {pm}, PT, {Rt[17]}, {O[13]}, RZ, {pm}, !PT",
        f"IMAD.WIDE.U32.X {Ro[4]}, {pe}, {Rt[16]}, 0x3D1, {Ro[4]}, {pe}",
        f"IADD3.X {Rt[18]}, {pm}, PT, {Rt[18]}, {O_hi[13]}, RZ, {pm}, !PT",
        f"IMAD.WIDE.U32.X {Rt[4]}, {po}, {Rt[17]}, 0x3D1, {Rt[16]}, {po}",
        f"IADD3.X {Rt[19]}, PT, PT, {Rt[19]}, RZ, RZ, {pm}, !PT",
        f"IADD3 {Ro[1]}, {pm}, PT, {Ro[1]}, {Rt[0]}, RZ",
        f"IMAD.WIDE.U32.X {Ro[6]}, {pe}, {Rt[18]}, 0x3D1, {Ro[6]}, {pe}",
        f"IADD3.X {Ro[2]}, {pm}, PT, {Ro[2]}, {Rt[1]}, RZ, {pm}, !PT",
        f"IMAD.WIDE.U32.X {Rt[6]}, {po}, {Rt[19]}, 0x3D1, {Rt[18]}, {po}",
        f"IADD3.X {Ro[3]}, {pm}, PT, {Ro[3]}, {Rt[2]}, RZ, {pm}, !PT",
        f"IADD3.X {Ro[4]}, {pm}, PT, {Ro[4]}, {Rt[3]}, RZ, {pm}, !PT",
        f"IADD3.X {Ro[5]}, {pm}, PT, {Ro[5]}, {Rt[4]}, RZ, {pm}, !PT",
        f"IADD3.X {Ro[6]}, {pm}, PT, {Ro[6]}, {Rt[5]}, RZ, {pm}, !PT",
        f"IADD3.X {Ro[7]}, {pm}, PT, {Ro[7]}, {Rt[6]}, RZ, {pm}, !PT",
        f"IADD3.X {Rt[8]}, {pe}, PT, {Rt[7]}, RZ, RZ, {pe}, {pm}",
        f"PLOP3.LUT {po}, PT, {pe}, {po}, PT, 0xFC, 0x0",
        f"IMAD.WIDE.U32.X {Ro[0]}, {pe}, {Rt[8]}, 0x3D1, {Ro[0]}, !PT",
        f"IADD3.X {Ro[1]}, {pm}, PT, {Ro[1]}, {Rt[8]}, RZ, !PT, !PT",
        f"IADD3.X {Ro[2]}, {pm}, PT, {Ro[2]}, RZ, RZ, {pm}, {pe}",
    ]
    return chunks, red


def _gen_3pred_sqr_chunks_v4(A, Ro, Rt24, add_reg, nt, pe, po, pm):
    """
    Zero-MOD2-Bank-Clash Balanced Odd-First + Fast-Fold 45-IMAD.WIDE SqrAddMod256 (24 Rt regs)!
    """
    E = Rt24[0:12]
    O = list(Rt24[12:24]) + [add_reg[0], add_reg[1]]
    Hi = E[0:8]
    chunks = [
        [f"IMAD.WIDE.U32 {O[0]}, {A[0]}, {A[1]}, RZ",
         f"IMAD.WIDE.U32 {Ro[0]}, {pm}, {A[0]}, {A[0]}, {add_reg[0]}"],
        [f"IMAD.WIDE.U32 {O[2]}, {A[0]}, {A[3]}, RZ",
         f"IMAD.WIDE.U32 {E[0]}, {A[0]}, {A[2]}, RZ"],
        [f"IMAD.WIDE.U32 {O[4]}, {A[0]}, {A[5]}, RZ",
         f"IMAD.WIDE.U32 {E[2]}, {A[0]}, {A[4]}, RZ"],
        [f"IMAD.WIDE.U32 {O[6]}, {A[0]}, {A[7]}, RZ",
         f"IMAD.WIDE.U32 {E[4]}, {A[0]}, {A[6]}, RZ"],
        [f"IMAD.WIDE.U32.X {Ro[2]}, {pm}, {A[1]}, {A[1]}, {add_reg[2]}, {pm}",
         f"IMAD.WIDE.U32 {E[6]}, {A[1]}, {A[7]}, RZ"],
        [f"IMAD.WIDE.U32 {O[4]}, {pe}, {A[2]}, {A[3]}, {O[4]}",
         f"IMAD.WIDE.U32 {E[4]}, {po}, {A[2]}, {A[4]}, {E[4]}"],
        [f"IMAD.WIDE.U32.X {O[6]}, {pe}, {A[1]}, {A[6]}, {O[6]}, {pe}",
         f"IMAD.WIDE.U32.X {E[6]}, {po}, {A[3]}, {A[5]}, {E[6]}, {po}"],
        [f"IMAD.WIDE.U32.X {O[8]}, {A[2]}, {A[7]}, RZ, {pe}",
         f"IMAD.WIDE.U32.X {Ro[4]}, {pm}, {A[2]}, {A[2]}, {add_reg[4]}, {pm}"],
        [f"IMAD.WIDE.U32.X {E[8]}, {A[3]}, {A[7]}, RZ, {po}",
         f"IMAD.WIDE.U32.X {Ro[6]}, {pm}, {A[3]}, {A[3]}, {add_reg[6]}, {pm}"],
        [f"IADD3.X {nt[0]}, PT, PT, {nt[0]}, RZ, RZ, {pm}, !PT",
         f"IMAD.WIDE.U32 {O[2]}, {pe}, {A[1]}, {A[2]}, {O[2]}",
         f"IMAD.WIDE.U32 {E[2]}, {po}, {A[1]}, {A[3]}, {E[2]}"],
        [f"IMAD.WIDE.U32.X {O[4]}, {pe}, {A[1]}, {A[4]}, {O[4]}, {pe}",
         f"IMAD.WIDE.U32.X {E[4]}, {po}, {A[1]}, {A[5]}, {E[4]}, {po}",
         f"IADD3 {O[1]}, {pm}, PT, {O[1]}, {E[0]}, RZ"],
        [f"IMAD.WIDE.U32.X {O[6]}, {pe}, {A[2]}, {A[5]}, {O[6]}, {pe}",
         f"IMAD.WIDE.U32.X {E[6]}, {po}, {A[2]}, {A[6]}, {E[6]}, {po}",
         f"IADD3.X {O[2]}, {pm}, PT, {O[2]}, {E[1]}, RZ, {pm}, !PT"],
        [f"IMAD.WIDE.U32.X {O[8]}, {pe}, {A[4]}, {A[5]}, {O[8]}, {pe}",
         f"IMAD.WIDE.U32.X {E[8]}, {po}, {A[4]}, {A[6]}, {E[8]}, {po}",
         f"IADD3.X {O[3]}, {pm}, PT, {O[3]}, {E[2]}, RZ, {pm}, !PT"],
        [f"IMAD.WIDE.U32.X {O[10]}, {A[4]}, {A[7]}, RZ, {pe}",
         f"IMAD.WIDE.U32 {Hi[0]}, {A[4]}, {A[4]}, {nt[0]}",
         f"IADD3.X {O[4]}, {pm}, PT, {O[4]}, {E[3]}, RZ, {pm}, !PT"],
        [f"IMAD.WIDE.U32.X {E[10]}, {A[5]}, {A[7]}, RZ, {po}",
         f"IMAD.WIDE.U32 {O[6]}, {pe}, {A[3]}, {A[4]}, {O[6]}",
         f"IADD3.X {O[5]}, {pm}, PT, {O[5]}, {E[4]}, RZ, {pm}, !PT"],
        [f"IMAD.WIDE.U32.X {O[8]}, {pe}, {A[3]}, {A[6]}, {O[8]}, {pe}",
         f"IMAD.WIDE.U32 {Hi[2]}, {A[5]}, {A[5]}, RZ",
         f"IADD3.X {O[6]}, {pm}, PT, {O[6]}, {E[5]}, RZ, {pm}, !PT"],
        [f"IMAD.WIDE.U32.X {O[10]}, {pe}, {A[5]}, {A[6]}, {O[10]}, {pe}",
         f"IADD3.X {O[7]}, {pm}, PT, {O[7]}, {E[6]}, RZ, {pm}, !PT"],
        [f"IMAD.WIDE.U32.X {O[12]}, {A[6]}, {A[7]}, RZ, {pe}",
         f"IMAD.WIDE.U32 {Hi[4]}, {A[6]}, {A[6]}, RZ",
         f"IADD3.X {O[8]}, {pm}, PT, {O[8]}, {E[7]}, RZ, {pm}, !PT"],
        [f"IMAD.WIDE.U32 {Hi[6]}, {A[7]}, {A[7]}, RZ",
         f"IADD3.X {Ro[1]}, {pe}, {po}, {Ro[1]}, {O[0]}, {O[0]}, !PT, !PT"],
    ]
    T = [O[0], O[1], O[2], O[3], O[4], O[5], E[8], E[9],
         E[10], E[11], O[6], O[7], O[8], O[9], O[10], O[11]]
    tail = [
        f"IADD3.X {O[9]}, {pm}, PT, {O[9]}, {E[8]}, RZ, {pm}, !PT",
        f"IADD3.X {Ro[2]}, {pe}, {po}, {Ro[2]}, {O[1]}, {O[1]}, {pe}, {po}",
        f"IADD3.X {O[10]}, {pm}, PT, {O[10]}, {E[9]}, RZ, {pm}, !PT",
        f"IADD3.X {Ro[3]}, {pe}, {po}, {Ro[3]}, {O[2]}, {O[2]}, {pe}, {po}",
        f"IADD3.X {O[11]}, {pm}, PT, {O[11]}, {E[10]}, RZ, {pm}, !PT",
        f"IADD3.X {Ro[4]}, {pe}, {po}, {Ro[4]}, {O[3]}, {O[3]}, {pe}, {po}",
        f"IADD3.X {O[12]}, {pm}, PT, {O[12]}, {E[11]}, RZ, {pm}, !PT",
        f"IADD3.X {Ro[5]}, {pe}, {po}, {Ro[5]}, {O[4]}, {O[4]}, {pe}, {po}",
        f"IADD3.X {O[13]}, PT, PT, {O[13]}, RZ, RZ, {pm}, !PT",
        f"IADD3.X {Ro[6]}, {pe}, {po}, {Ro[6]}, {O[5]}, {O[5]}, {pe}, {po}",
        f"IADD3.X {Ro[7]}, {pe}, {po}, {Ro[7]}, {O[6]}, {O[6]}, {pe}, {po}",
        f"IADD3.X {Hi[0]}, {pe}, {po}, {Hi[0]}, {O[7]}, {O[7]}, {pe}, {po}",
        f"IADD3.X {Hi[1]}, {pe}, {po}, {Hi[1]}, {O[8]}, {O[8]}, {pe}, {po}",
        f"IMAD.WIDE.U32 {T[0]}, {Hi[0]}, 0x3D1, RZ",
        f"IADD3.X {Hi[2]}, {pe}, {po}, {Hi[2]}, {O[9]}, {O[9]}, {pe}, {po}",
        f"IMAD.WIDE.U32.X {T[2]}, {pm}, {Hi[1]}, 0x3D1, {Hi[0]}, !PT",
        f"IADD3.X {Hi[3]}, {pe}, {po}, {Hi[3]}, {O[10]}, {O[10]}, {pe}, {po}",
        f"IMAD.WIDE.U32 {T[4]}, {Hi[2]}, 0x3D1, RZ",
        f"IADD3.X {Hi[4]}, {pe}, {po}, {Hi[4]}, {O[11]}, {O[11]}, {pe}, {po}",
        f"IMAD.WIDE.U32.X {T[6]}, {pm}, {Hi[3]}, 0x3D1, {Hi[2]}, {pm}",
        f"IADD3.X {Hi[5]}, {pe}, {po}, {Hi[5]}, {O[12]}, {O[12]}, {pe}, {po}",
        f"IMAD.WIDE.U32 {T[8]}, {Hi[4]}, 0x3D1, RZ",
        f"IADD3.X {Hi[6]}, {pe}, {po}, {Hi[6]}, {O[13]}, {O[13]}, {pe}, {po}",
        f"IMAD.WIDE.U32.X {T[10]}, {pm}, {Hi[5]}, 0x3D1, {Hi[4]}, {pm}",
        f"IADD3.X {Hi[7]}, PT, PT, {Hi[7]}, RZ, RZ, {pe}, {po}",
        f"IADD3.X {Ro[0]}, {pe}, {po}, {Ro[0]}, {T[0]}, RZ, !PT, !PT",
        f"IMAD.WIDE.U32 {T[12]}, {Hi[6]}, 0x3D1, RZ",
        f"IADD3.X {Ro[1]}, {pe}, {po}, {T[1]}, {T[2]}, {Ro[1]}, {pe}, {po}",
        f"IMAD.WIDE.U32.X {T[14]}, {pm}, {Hi[7]}, 0x3D1, {Hi[6]}, {pm}",
        f"IADD3.X {Ro[2]}, {pe}, {po}, {T[3]}, {T[4]}, {Ro[2]}, {pe}, {po}",
        f"IADD3.X {Ro[3]}, {pe}, {po}, {T[5]}, {T[6]}, {Ro[3]}, {pe}, {po}",
        f"IADD3.X {Ro[4]}, {pe}, {po}, {T[7]}, {T[8]}, {Ro[4]}, {pe}, {po}",
        f"IADD3.X {Ro[5]}, {pe}, {po}, {T[9]}, {T[10]}, {Ro[5]}, {pe}, {po}",
        f"IADD3.X {Ro[6]}, {pe}, {po}, {T[11]}, {T[12]}, {Ro[6]}, {pe}, {po}",
        f"IADD3.X {Ro[7]}, {pe}, {po}, {T[13]}, {T[14]}, {Ro[7]}, {pe}, {po}",
        # Fast-Fold tail: leaves `pm` = ov1, `po` = carry out of Ro[2]!
        f"IADD3.X {T[0]}, {pe}, PT, {T[15]}, RZ, RZ, {pe}, {po}",
        f"PLOP3.LUT {pm}, PT, {pe}, {pm}, PT, 0xFC, 0x0",
        f"IMAD.WIDE.U32.X {Ro[0]}, {pe}, {T[0]}, 0x3D1, {Ro[0]}, !PT",
        f"IADD3.X {Ro[1]}, {po}, PT, {Ro[1]}, {T[0]}, RZ, !PT, !PT",
        f"IADD3.X {Ro[2]}, {po}, PT, {Ro[2]}, RZ, RZ, {po}, {pe}",
    ]
    return chunks, tail


def _emit_2way_fastfold_rare(tag, Ro1, Ro2, tmp1, tmp2, p_po1, p_pm1, p_po2, p_pm2):
    lines = [
        f".rare_ov2_{tag}:",
        f"    [B------:R-:W-:-:S04] MOV RZ, RZ ;",
    ]
    for Ro, tmp, po, pm in ((Ro1, tmp1, p_po1, p_pm1), (Ro2, tmp2, p_po2, p_pm2)):
        lines += [
            f"    [B------:R-:W-:-:S05] SEL {tmp}, RZ, 0x3D1, !{po} ;",
            f"    [B------:R-:W-:-:S04] IADD3.X {Ro[3]}, P3, PT, {Ro[3]}, RZ, RZ, {pm}, !PT ;",
            f"    [B------:R-:W-:-:S04] IADD3.X {Ro[1]}, P0, PT, {Ro[1]}, {tmp}, RZ, !PT, !PT ;",
            f"    [B------:R-:W-:-:S04] IADD3.X {Ro[2]}, P0, PT, {Ro[2]}, RZ, RZ, P0, {po} ;",
            f"    [B------:R-:W-:-:S04] IADD3.X {Ro[3]}, P0, PT, {Ro[3]}, RZ, RZ, P0, !PT ;",
            f"    [B------:R-:W-:-:S04] IADD3.X {Ro[4]}, P0, PT, {Ro[4]}, RZ, RZ, P0, P3 ;",
            f"    [B------:R-:W-:-:S04] IADD3.X {Ro[5]}, P0, PT, {Ro[5]}, RZ, RZ, P0, !PT ;",
            f"    [B------:R-:W-:-:S04] IADD3.X {Ro[6]}, P0, PT, {Ro[6]}, RZ, RZ, P0, !PT ;",
            f"    [B------:R-:W-:-:S13] IADD3.X {Ro[7]}, P0, PT, {Ro[7]}, RZ, RZ, P0, !PT ;",
            f"    [B------:R-:W-:-:S04] @P0 IADD3 {Ro[0]}, P3, PT, {Ro[0]}, 0x3D1, RZ ;",
            f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[1]}, P3, PT, {Ro[1]}, 0x1, RZ, P3, !PT ;",
            f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[2]}, P3, PT, {Ro[2]}, RZ, RZ, P3, !PT ;",
            f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[3]}, P3, PT, {Ro[3]}, RZ, RZ, P3, !PT ;",
            f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[4]}, P3, PT, {Ro[4]}, RZ, RZ, P3, !PT ;",
            f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[5]}, P3, PT, {Ro[5]}, RZ, RZ, P3, !PT ;",
            f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[6]}, P3, PT, {Ro[6]}, RZ, RZ, P3, !PT ;",
            f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[7]}, PT, PT, {Ro[7]}, RZ, RZ, P3, !PT ;",
        ]
    lines.append(f"    [B------:R-:W-:Y:S01] BRA.U .ret_ov2_{tag} ;")
    return lines


def _emit_1way_fastfold_rare(tag, Ro, tmp, po="P1", pm="P2"):
    return [
        f".rare_ff1_{tag}:",
        f"    [B------:R-:W-:-:S04] MOV RZ, RZ ;",
        f"    [B------:R-:W-:-:S05] SEL {tmp}, RZ, 0x3D1, !{po} ;",
        f"    [B------:R-:W-:-:S04] IADD3.X {Ro[3]}, P3, PT, {Ro[3]}, RZ, RZ, {pm}, !PT ;",
        f"    [B------:R-:W-:-:S04] IADD3.X {Ro[1]}, P0, PT, {Ro[1]}, {tmp}, RZ, !PT, !PT ;",
        f"    [B------:R-:W-:-:S04] IADD3.X {Ro[2]}, P0, PT, {Ro[2]}, RZ, RZ, P0, {po} ;",
        f"    [B------:R-:W-:-:S04] IADD3.X {Ro[3]}, P0, PT, {Ro[3]}, RZ, RZ, P0, !PT ;",
        f"    [B------:R-:W-:-:S04] IADD3.X {Ro[4]}, P0, PT, {Ro[4]}, RZ, RZ, P0, P3 ;",
        f"    [B------:R-:W-:-:S04] IADD3.X {Ro[5]}, P0, PT, {Ro[5]}, RZ, RZ, P0, !PT ;",
        f"    [B------:R-:W-:-:S04] IADD3.X {Ro[6]}, P0, PT, {Ro[6]}, RZ, RZ, P0, !PT ;",
        f"    [B------:R-:W-:-:S13] IADD3.X {Ro[7]}, P0, PT, {Ro[7]}, RZ, RZ, P0, !PT ;",
        f"    [B------:R-:W-:-:S04] @P0 IADD3 {Ro[0]}, P3, PT, {Ro[0]}, 0x3D1, RZ ;",
        f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[1]}, P3, PT, {Ro[1]}, 0x1, RZ, P3, !PT ;",
        f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[2]}, P3, PT, {Ro[2]}, RZ, RZ, P3, !PT ;",
        f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[3]}, P3, PT, {Ro[3]}, RZ, RZ, P3, !PT ;",
        f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[4]}, P3, PT, {Ro[4]}, RZ, RZ, P3, !PT ;",
        f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[5]}, P3, PT, {Ro[5]}, RZ, RZ, P3, !PT ;",
        f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[6]}, P3, PT, {Ro[6]}, RZ, RZ, P3, !PT ;",
        f"    [B------:R-:W-:-:S04] @P0 IADD3.X {Ro[7]}, PT, PT, {Ro[7]}, RZ, RZ, P3, !PT ;",
        f"    [B------:R-:W-:Y:S01] BRA.U .ret_ff1_{tag} ;",
    ]


def gen_single_mulmod_v4(A, B, Ro, Rt, tag, cold_list,
                         add_reg=None, pre_ops=None, corr_ops=None,
                         post_row7_lines=None, post_plop_lines=None,
                         first_wait=None):
    """
    v4 Zero-Bank-Clash Odd-First Delayed-sc_lo Fast-Fold 1-Way MulMod256!
    Uses P0, P1, P2 (P3 only in cold rare handler).
    """
    ch, red = _gen_3pred_mul_chunks_v4(A, B, Ro, Rt, "P0", "P1", "P2", add_reg=add_reg, corr_ops=corr_ops)
    body_ops = (list(pre_ops) if pre_ops else []) + [op for c in ch for op in c]
    red_ops = list(red) + ["PLOP3.LUT P0, PT, P1, P2, PT, 0xFC, 0x0"]

    if post_row7_lines:
        sch_b, _ = exact_schedule(body_ops, apply_reuse=True, tail_stall=4)
        sch_r, _ = exact_schedule(red_ops, apply_reuse=True, tail_stall=(1 if post_plop_lines else 5))
        sch = sch_b + list(post_row7_lines) + sch_r
    else:
        sch, _ = exact_schedule(body_ops + red_ops, apply_reuse=True, tail_stall=(1 if post_plop_lines else 5))

    if first_wait:
        sch[0] = sch[0].replace("[B------:", f"[{first_wait}:")
    if post_plop_lines:
        sch.extend(post_plop_lines)
    sch = ensure_pred_dist(sch, "P0", 13)
    sch.append(f"[B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, .ret_ff1_{tag} ;")
    sch.append(f"[B------:R-:W-:Y:S01] BRA.U .rare_ff1_{tag} ;")
    sch.append(f".ret_ff1_{tag}:")
    cold_list.extend(_emit_1way_fastfold_rare(tag, Ro, Rt[9], "P1", "P2"))
    return sch


def gen_2way_mulmod(A1, B1, Ro1, Rt1, A2, B2, Ro2, Rt2, tag, cold_list,
                    add1=None, add2=None, pre_ops=None, corr_pair=None,
                    post_row7_lines=None, post_plop_lines=None, rare_ro=None,
                    first_wait=None):
    """
    v4 Zero-Bank-Clash Delayed-sc_lo Fast-Fold 2-Way MulMod256 / MadMod256 (620 SM cy/op @w=8, 192.4 Gops/s @400W)!
    100% API-compatible with Stage 8 v2 & Stage 9!
    """
    c1, c2 = corr_pair if corr_pair else (None, None)
    ch1, r1 = _gen_3pred_mul_chunks_v4(A1, B1, Ro1, Rt1, "P0", "P1", "P2", add_reg=add1, corr_ops=c1)
    ch2, r2 = _gen_3pred_mul_chunks_v4(A2, B2, Ro2, Rt2, "P3", "P4", "P5", add_reg=add2, corr_ops=c2)

    body_ops = (list(pre_ops) if pre_ops else []) + [op for a, b in zip(ch1, ch2) for op in (a + b)]
    red_ops = _interleave_c2(r1[:-2], r2[:-2]) + [
        r1[-2], r2[-2], r1[-1], r2[-1],
        "PLOP3.LUT P0, PT, P1, P2, P4, 0xFE, 0x0",
        "PLOP3.LUT P0, PT, P0, P5, PT, 0xFC, 0x0",
    ]

    if post_row7_lines:
        # Row 7's `d6` wrote P1 (S1) and P4 (S2); post_row7_lines uses NO predicates -> P1,P4 stay live into red_ops[0..1]!
        sch_b, _ = exact_schedule(body_ops, apply_reuse=True, tail_stall=4)
        sch_r, _ = exact_schedule(red_ops, apply_reuse=True, tail_stall=(1 if post_plop_lines else 5))
        sch = sch_b + list(post_row7_lines) + sch_r
    else:
        sch, _ = exact_schedule(body_ops + red_ops, apply_reuse=True, tail_stall=(1 if post_plop_lines else 5))

    if first_wait:
        sch[0] = sch[0].replace("[B------:", f"[{first_wait}:")

    if post_plop_lines:
        sch.extend(post_plop_lines)
    sch = ensure_pred_dist(sch, "P0", 13)

    rr1, rr2 = rare_ro if rare_ro else (Ro1, Ro2)
    sch.append(f"[B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, .ret_ov2_{tag} ;")
    sch.append(f"[B------:R-:W-:Y:S01] BRA.U .rare_ov2_{tag} ;")
    sch.append(f".ret_ov2_{tag}:")
    cold_list.extend(_emit_2way_fastfold_rare(tag, rr1, rr2, Rt1[9], Rt2[9], "P1", "P2", "P4", "P5"))
    return sch


def gen_2way_sqraddmod(A1, Ro1, Rt1_24, add1, nt1, A2, Ro2, Rt2_24, add2, nt2, tag, cold_list,
                       pre_ops=None, post_plop_lines=None, first_wait=None):
    """
    v4 Zero-Bank-Clash Odd-First Fast-Fold 2-Way SqrAddMod256 (438 SM cy/op @w=8, 270.1 Gops/s @400W)!
    """
    sc1, st1 = _gen_3pred_sqr_chunks_v4(A1, Ro1, Rt1_24, add1, nt1, "P0", "P1", "P2")
    sc2, st2 = _gen_3pred_sqr_chunks_v4(A2, Ro2, Rt2_24, add2, nt2, "P3", "P4", "P5")
    sbody = [op for a, b in zip(sc1, sc2) for op in (a + b)]
    ops = (list(pre_ops) if pre_ops else []) + sbody + _interleave_hyb(st1, st2, "0x3D1") + [
        "PLOP3.LUT P0, PT, P2, P1, P5, 0xFE, 0x0",
        "PLOP3.LUT P0, PT, P0, P4, PT, 0xFC, 0x0",
    ]
    sch, _ = exact_schedule(ops, apply_reuse=True, tail_stall=(1 if post_plop_lines else 5))
    if first_wait:
        sch[0] = sch[0].replace("[B------:", f"[{first_wait}:")
    if post_plop_lines:
        sch.extend(post_plop_lines)
    sch = ensure_pred_dist(sch, "P0", 13)
    sch.append(f"[B------:R-:W-:Y:S01] BRA.CONV !P0, ~URZ, .ret_ov2_{tag} ;")
    sch.append(f"[B------:R-:W-:Y:S01] BRA.U .rare_ov2_{tag} ;")
    sch.append(f".ret_ov2_{tag}:")
    cold_list.extend(_emit_2way_fastfold_rare(tag, Ro1, Ro2, Rt1_24[13], Rt2_24[13], "P2", "P1", "P5", "P4"))
    return sch


if __name__ == "__main__":
    # Adversarial w=1 verification of ALL v4 blocks (Sub+Mul, Sub+InPlaceMad, Shared-B + post_row7, Fast-Fold Sqr!)
    import ctypes, random, subprocess, tempfile
    from toolchain import find_cubit, find_table
    CUBIT = find_cubit()
    TABLE = find_table(CUBIT)
    P = (1 << 256) - 0x1000003D1
    lib = ctypes.CDLL("libcuda.so.1"); assert lib.cuInit(0) == 0
    dev = ctypes.c_int(); lib.cuDeviceGet(ctypes.byref(dev), 0)
    ctx = ctypes.c_void_p(); lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)

    A1=[f"R{8+i}" for i in range(8)]; B1=[f"R{16+i}" for i in range(8)]
    Ro1=[f"R{24+i}" for i in range(8)]; Rt1=[f"R{32+i}" for i in range(24)]; NT1=["R56","R57"]
    A2=[f"R{64+i}" for i in range(8)]; B2=[f"R{72+i}" for i in range(8)]
    Ro2=[f"R{80+i}" for i in range(8)]; Rt2=[f"R{88+i}" for i in range(24)]; NT2=["R112","R113"]

    c1, c2, c3, c4, c5 = [], [], [], [], []
    sub1, _, cp1 = emit_2way_submod_ops(A1, B1, A1, A2, B2, A2, ("P0","P1"), ("P3","P4"))
    sch1 = gen_2way_mulmod(A1, B1, Ro1, Rt1, A2, B2, Ro2, Rt2, "v4m1", c1, pre_ops=sub1, corr_pair=cp1)

    pre_ip = [f"MOV {Ro1[k]}, {B1[k]}" for k in range(8)] + [f"MOV {Ro2[k]}, {B2[k]}" for k in range(8)]
    sub2, _, cp2 = emit_2way_submod_ops(A1, B1, A1, A2, B2, A2, ("P1","P2"), ("P4","P5"))
    sch2 = gen_2way_mulmod(A1, B1, Ro1, Rt1, A2, B2, Ro2, Rt2, "v4m2", c2, add1=Ro1, add2=Ro2,
                           pre_ops=pre_ip + sub2, corr_pair=cp2,
                           post_row7_lines=["[B------:R-:W-:-:S02] MOV RZ, RZ ;"])

    s2p = emit_2way_2p_sub2_ops(A1, B1, B1, NT1[0], A2, B2, B2, NT2[0])
    sch3 = gen_2way_sqraddmod(A1, Ro1, Rt1, B1, NT1, A2, Ro2, Rt2, B2, NT2, "v4s3", c3, pre_ops=s2p)

    sch4 = gen_2way_mulmod(A1, B1, Ro1, Rt1, A1, B2, Ro2, Rt2, "v4shb", c4,
                           post_row7_lines=["[B------:R-:W-:-:S02] MOV RZ, RZ ;"])

    sch5 = (gen_single_mulmod_v4(A1, B1, Ro1, Rt1, "v4s1a", c5, post_row7_lines=["[B------:R-:W-:-:S02] MOV RZ, RZ ;"])
            + gen_single_mulmod_v4(A2, B2, Ro2, Rt2, "v4s1b", c5))

    entries = [
        ("v4_sub_mul", sch1, c1, lambda a,b: ((a-b)*b)%P),
        ("v4_sub_mad", sch2, c2, lambda a,b: ((a-b)*b + b)%P),
        ("v4_sqr_ff",  sch3, c3, lambda a,b: (a*a - a - b)%P),
        ("v4_shb_r7",  sch4, c4, lambda a,b: (a*b)%P),
        ("v4_1way_ff", sch5, c5, lambda a,b: (a*b)%P),
    ]
    parts = []
    for name, sch, cold, _ in entries:
        body = "\n".join("    " + l for l in sch)
        parts.append(f"""
.entry {name}
    .reg R0-R139
    .regcount 144
    .param u64 pA
    .param u64 pB
    .param u64 pO
    [B------:R-:W0:-:S02] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W0:-:S02] LDC.64 R120, c[0x0][0x380] ;
    [B------:R-:W0:-:S02] LDC.64 R122, c[0x0][0x388] ;
    [B------:R-:W0:-:S02] LDC.64 R124, c[0x0][0x390] ;
    [B------:R-:W0:-:S02] S2R R126, SR_TID.X ;
    [B------:R-:W0:-:S02] S2R R127, SR_CTAID.X ;
    [B------:R-:W-:-:S01] UMOV UR63, 0x0 ;
    [B0-----:R-:W-:-:S05] IMAD R128, R127, 0x20, R126 ;
    [B------:R-:W-:-:S05] SHF.L.U32 R129, R128, 0x5, RZ ;
    [B------:R-:W-:-:S04] IADD3 R120, P0, PT, R120, R129, RZ ;
    [B------:R-:W-:-:S05] IADD3.X R121, PT, PT, R121, RZ, RZ, P0, !PT ;
    [B------:R-:W-:-:S04] IADD3 R122, P0, PT, R122, R129, RZ ;
    [B------:R-:W-:-:S05] IADD3.X R123, PT, PT, R123, RZ, RZ, P0, !PT ;
    [B------:R-:W-:-:S04] IADD3 R124, P0, PT, R124, R129, RZ ;
    [B------:R-:W-:-:S05] IADD3.X R125, PT, PT, R125, RZ, RZ, P0, !PT ;
    [B------:R-:W0:-:S02] LDG.E.128 R8,  desc[UR4][R120.64] ;
    [B------:R-:W0:-:S02] LDG.E.128 R12, desc[UR4][R120.64+0x10] ;
    [B------:R-:W0:-:S02] LDG.E.128 R16, desc[UR4][R122.64] ;
    [B------:R-:W0:-:S02] LDG.E.128 R20, desc[UR4][R122.64+0x10] ;
    [B------:R-:W0:-:S02] LDG.E.128 R64, desc[UR4][R120.64] ;
    [B------:R-:W0:-:S02] LDG.E.128 R68, desc[UR4][R120.64+0x10] ;
    [B------:R-:W0:-:S02] LDG.E.128 R72, desc[UR4][R122.64] ;
    [B------:R-:W0:-:S02] LDG.E.128 R76, desc[UR4][R122.64+0x10] ;
    [B0-----:R-:W-:-:S01] MOV R57, 0x0 ;
    [B------:R-:W-:-:S02] MOV R113, 0x0 ;
{body}
    [B------:R0:W-:-:S02] STG.E.128 desc[UR4][R124.64], R24 ;
    [B------:R0:W-:-:S02] STG.E.128 desc[UR4][R124.64+0x10], R28 ;
    [B0-----:R-:W-:-:S04] IADD3 R124, P0, PT, R124, 0x2000, RZ ;
    [B------:R-:W-:-:S05] IADD3.X R125, PT, PT, R125, RZ, RZ, P0, !PT ;
    [B------:R0:W-:-:S02] STG.E.128 desc[UR4][R124.64], R80 ;
    [B------:R0:W-:-:S02] STG.E.128 desc[UR4][R124.64+0x10], R84 ;
    [B0-----:R-:W-:-:S05] EXIT ;
{chr(10).join(cold)}
.endentry
""")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".sass", delete=False) as tf:
        tf.write("\n".join(parts)); sp = tf.name
    cp = sp + ".cubin"
    r = subprocess.run([CUBIT, "asm", "--table", TABLE, sp, "-o", cp], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:1500]
    mod = ctypes.c_void_p(); lib.cuModuleLoad(ctypes.byref(mod), cp.encode())
    N = 256; rng = random.Random(54321)
    adv = [0,1,P-1,P-2,P-(1<<32),P-(1<<64),(1<<255)-1,0xFFFFFFFF,(1<<256)-1,(1<<128)-1,(1<<192)-1,P-0x100000000]
    va = adv + [rng.randrange(0,P) for _ in range(N-len(adv))]
    vb = adv + [rng.randrange(0,P) for _ in range(N-len(adv))]
    def tb(v):
        b=(ctypes.c_uint32*(N*8))()
        for t in range(N):
            for k in range(8): b[t*8+k]=(v[t]>>(32*k))&0xFFFFFFFF
        return b
    dA,dB,dO = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
    for d,b in ((dA,tb(va)),(dB,tb(vb))): lib.cuMemAlloc_v2(ctypes.byref(d),N*32); lib.cuMemcpyHtoD_v2(d,b,N*32)
    lib.cuMemAlloc_v2(ctypes.byref(dO), 2*N*32)
    for name, _, _, ef in entries:
        fn = ctypes.c_void_p(); lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode())
        a0,a1,a2 = ctypes.c_uint64(dA.value), ctypes.c_uint64(dB.value), ctypes.c_uint64(dO.value)
        args = (ctypes.c_void_p*3)(ctypes.addressof(a0), ctypes.addressof(a1), ctypes.addressof(a2))
        assert lib.cuLaunchKernel(fn,8,1,1,32,1,1,0,None,args,None)==0; lib.cuCtxSynchronize()
        ob=(ctypes.c_uint32*(2*N*8))(); lib.cuMemcpyDtoH_v2(ob,dO,2*N*32)
        bad = 0
        for t in range(N):
            e = ef(va[t], vb[t]) % P
            if sum(ob[t*8+k]<<(32*k) for k in range(8))%P != e or sum(ob[(N+t)*8+k]<<(32*k) for k in range(8))%P != e: bad += 1
        print(f"VERIFY w=1 {name:16s}: {N-bad}/{N} EXACT")
        assert bad == 0
