#!/usr/bin/env python3
"""
Fused SM120 Blackwell secp256k1 arithmetic building blocks for cubit KernelA:
  1. row_major_mulmod(A, B, Ro, Rt, add_reg=None, side_alu=None, pre_sub=None)
     - 73 IMAD.WIDE (64 row-major .reuse + 8 reduction + 1 final fold)
     - Optional `add_reg` (MadMod256: adds 256-bit add_reg into the 512-bit product for FREE!)
     - Optional `side_alu`: arbitrary independent ALU ops (e.g. SubMod256, 2P-x1-x2, DP/STG)
       interleaved 100% FOR FREE in the shadow of the 64 IMAD.WIDE instructions!
     - Optional `pre_sub=(X, Y)`: computes A = (X - Y) mod P, starting Row 0 as soon as A[0] is ready
       and hiding A[1..7] correction 100% inside Row 0..1!
  2. folded_sqraddmod(A, Add, NineTen0, Ro, Rt, side_alu=None)
     - ONLY 45 IMAD.WIDE (vs RetiredCoder's 62 IMAD.WIDE — 17 fewer IMAD.WIDE per point jump!)
     - Adds 256-bit `Add` + carry `NineTen0` directly into diagonal IMAD.WIDE addends for ZERO extra ops!
  3. exact_schedule(ops): SM120 silicon-law dependency scheduler + .reuse + flag_rule!
"""
import re

P = (1 << 256) - 0x1000003D1


def parse_rw(op):
    s = op.strip()
    guard = None
    m = re.match(r"@(!?U?P\d+)\s+(.*)", s)
    if m:
        guard = m.group(1).lstrip("!")
        s = m.group(2)
    mnem, rest = s.split(" ", 1) if " " in s else (s, "")
    args = [a.strip().lstrip("~-").split(".")[0] for a in rest.split(",")] if rest else []
    regs_w, regs_r_lo, regs_r_src = set(), set(), set()
    p_w, p_r = set(), set()
    hi_w = None
    is_wide = "IMAD.WIDE" in mnem
    is_sel = mnem.startswith("SEL")

    def is_r(x): return x.startswith("R") and x[1:].isdigit()
    def is_p(x): return x.lstrip("!").startswith("P") and x.lstrip("!")[1:].isdigit()
    def pn(x): return x.lstrip("!")

    if mnem.startswith("IMAD.WIDE"):
        rd = args[0]; idx = 1; rnum = int(rd[1:])
        regs_w.add(rd); regs_w.add(f"R{rnum+1}"); hi_w = f"R{rnum+1}"
        if idx < len(args) and (is_p(args[idx]) or args[idx] == "PT"):
            if is_p(args[idx]): p_w.add(pn(args[idx]))
            idx += 1
        ra, rb, rc = args[idx], args[idx+1], args[idx+2]; idx += 3
        if is_r(ra): regs_r_src.add(ra)
        if is_r(rb): regs_r_src.add(rb)
        if is_r(rc):
            rcn = int(rc[1:])
            regs_r_lo.add(rc); regs_r_lo.add(f"R{rcn+1}")
        if idx < len(args) and is_p(args[idx]): p_r.add(pn(args[idx]))
    elif mnem.startswith("IADD3"):
        if is_r(args[0]): regs_w.add(args[0])
        if is_p(args[1]): p_w.add(pn(args[1]))
        if is_p(args[2]): p_w.add(pn(args[2]))
        for a in args[3:6]:
            if is_r(a): regs_r_lo.add(a)
        for a in args[6:]:
            if is_p(a): p_r.add(pn(a))
    elif mnem.startswith("SEL"):
        if is_r(args[0]): regs_w.add(args[0])
        for a in args[1:3]:
            if is_r(a): regs_r_lo.add(a)
        if is_p(args[3]): p_r.add(pn(args[3]))
    elif mnem.startswith("PLOP3"):
        if is_p(args[0]): p_w.add(pn(args[0]))
        if is_p(args[1]): p_w.add(pn(args[1]))
        for a in args[2:5]:
            if is_p(a): p_r.add(pn(a))
    elif mnem.startswith("MOV") or mnem.startswith("IMAD.MOV") or mnem.startswith("UMOV"):
        is_sel = True  # MOV / IMAD.MOV takes 5 cycles from IADD3 on SM120!
        if is_r(args[0]): regs_w.add(args[0])
        for a in args[1:]:
            if is_r(a): regs_r_lo.add(a)
    elif mnem.startswith("IABS") or mnem.startswith("I2FP") or mnem.startswith("SHF") or mnem.startswith("SGXT"):
        if is_r(args[0]): regs_w.add(args[0])
        for a in args[1:]:
            if is_r(a): regs_r_lo.add(a)
    elif mnem.startswith("LEA") or mnem.startswith("VIMNMX"):
        is_sel = True  # LEA.HI -> VIMNMX needs 5 cy on SM120!
        if is_r(args[0]): regs_w.add(args[0])
        for a in args[1:]:
            if is_r(a): regs_r_lo.add(a)
    elif mnem.startswith("IMAD") and not mnem.startswith("IMAD.WIDE"):
        is_sel = True  # ALU -> IMAD needs 5 cy, IMAD -> ALU needs 5 cy!
        if is_r(args[0]): regs_w.add(args[0])
        for a in args[1:]:
            if is_r(a): regs_r_lo.add(a)
            elif is_p(a): p_r.add(pn(a))
    elif mnem.startswith("LOP3"):
        # LOP3.LUT [Pd,] Rd, Ra, Rb, Rc, lut, Pin
        idx = 0
        if is_p(args[0]) or args[0] == "PT":
            if is_p(args[0]): p_w.add(pn(args[0]))
            idx += 1
        if is_r(args[idx]): regs_w.add(args[idx])
        for a in args[idx+1:idx+4]:
            if is_r(a): regs_r_lo.add(a)
        if idx + 5 < len(args) and is_p(args[idx+5]):
            p_r.add(pn(args[idx+5]))
    elif mnem.startswith("ISETP"):
        is_sel = True  # IADD3 -> ISETP takes 5 cycles on SM120!
        if is_p(args[0]): p_w.add(pn(args[0]))
        if is_p(args[1]): p_w.add(pn(args[1]))
        for a in args[2:4]:
            if is_r(a): regs_r_lo.add(a)
        if len(args) > 4 and is_p(args[4]): p_r.add(pn(args[4]))
    else:
        raise ValueError(f"parse_rw unhandled: {op}")
    return regs_w, (regs_r_lo | regs_r_src), regs_r_src, hi_w, is_wide, is_sel, p_w, p_r, guard


def exact_schedule(ops, apply_reuse=True, tail_stall=4):
    """
    Exact SM120 silicon-law dependency scheduler for fixed-latency arithmetic blocks.
    Respects all measured dep_latency_sm120.json & certified RD14 (Wave 10) floors:
      - guard (@P): 13
      - IMAD.WIDE -> IADD3.X predicate (dmix): 5
      - IMAD.WIDE 3-tier asymmetric bypass (RD14 LL-11 / LL-S7):
          * Rd -> Rc (64-bit accumulator chain): 4.24c (legal down to S01; scheduled r3: 4)
          * Rd_lo -> Ra/Rb (low 32-bit -> multiplier): 7.14c (interlocked down to S01; scheduled r1/r2: 6)
          * Rd_hi -> Ra/Rb (high 32-bit -> multiplier): 9.14c with P0 hard S >= 4 floor
            (S01..S03 silently corrupts 26/32 lanes on B300 & 11-26/32 on SM120; scheduled r1/r2: 6,
            high reg -> ALU: 5, low reg -> ALU: 4); IMAD.HI* also requires even Rc (odd non-RZ -> Trap 715!)
      - P0-carry bypass floors (zero hardware interlock, RD14 LL-9 / LL-10 / LL-S6):
          * IADD3 / IADD3.X -> IADD3.X: >= S04 (SM120 & B300)
          * Cross-pipe IADD3 -> IMAD.X on B300: >= S05 (fails 32/32 at S04; IMAD sets is_sel=True -> 5c,
            enabling B300 terminal-limb IMAD.X dual-pipe carry offload: +32% carry128!)
          * SM120 Explorer-measured native IADD/IADD.X -> IADD.X/IADD3.X: >= S05 (IADD -> IMAD.X: >= S04)
      - Uniform bit-op UDP offload guidance (RD14 LL-12 / LL-13 / LL-S8):
          * Vector POPC/FLO/BREV share the 0.125/cy (18c) SFU/XU pipe; offload uniform bit-counting to
            UPOPC/UFLO/UBREV in UDP for 3.85x tput (0.481/cy, 4.25c) & 23-56x lower pJ_dyn on B300,
            and 7.64x tput (0.955/cy, max_src_URFq=1) on SM120 (Explorer-measured: set bit 109 = 0
            yield `Y=0` if paired with co-resident vector SFU to avoid ptxas S01 Y=1 starvation!).
      - ALU -> IMAD.WIDE: 5
      - SEL producer or consumer: 5
      - ALU -> ALU: 4
    Applies SM120 flag_rule (Y on stall 1..2, flagless on stall >= 3) and legal .reuse (only when Y=1).
    """
    info = [parse_rw(op) for op in ops]
    n = len(ops)
    stalls = [1] * n
    if n > 0:
        stalls[-1] = tail_stall
    for _ in range(14):
        changed = False
        for i in range(n):
            rw_i, _, _, hi_i, isw_i, iss_i, pw_i, _, g_i = info[i]
            live_r = set(rw_i)
            live_p = set(pw_i)
            dist = 0
            for j in range(i + 1, min(n, i + 24)):
                dist += stalls[j - 1]
                rw_j, rr_j, rsrc_j, _, isw_j, iss_j, pw_j, pr_j, g_j = info[j]
                need = 0
                if g_j and g_j in live_p:
                    need = max(need, 13)
                if pr_j & live_p:
                    need = max(need, 5 if (isw_i and not isw_j) or iss_j else 4)
                hit_r = rr_j & live_r
                if hit_r:
                    if isw_i and isw_j and (rsrc_j & live_r):
                        need = max(need, 6)
                    elif hi_i and hi_i in hit_r:
                        need = max(need, 5 if not isw_j else 4)
                    elif isw_i and not isw_j:
                        need = max(need, 4)
                    elif not isw_i and isw_j:
                        need = max(need, 5)
                    elif iss_i or iss_j:
                        need = max(need, 5)
                    else:
                        need = max(need, 4)
                if need > dist:
                    add = need - dist
                    for _ in range(add):
                        best_k = min(range(i, j), key=lambda k: (stalls[k], -k))
                        stalls[best_k] = min(15, stalls[best_k] + 1)
                    dist += add
                    changed = True
                # Only kill overwritten reg/pred if instruction j is UNCONDITIONAL
                if g_j is None:
                    live_r -= rw_j
                    live_p -= pw_j
                if not live_r and not live_p:
                    break
        if not changed:
            break

    ops_tagged = list(ops)
    yields = ["Y" if s <= 2 else "-" for s in stalls]
    if apply_reuse:
        def parse_reuse_info(op):
            """Return (guard, mnem, parts, slot_indices) where slot_indices maps RF slot (0,1,2) -> parts idx.
            Only plain R<n> operands (no ~/-, no RZ, no UR, no imm) are eligible."""
            s = op.strip()
            guard = ""
            m = re.match(r"(@!?U?P\d+)\s+(.*)", s)
            if m:
                guard = m.group(1)
                s = m.group(2)
            if " " not in s:
                return None
            mnem, rest = s.split(" ", 1)
            parts = [p.strip() for p in rest.split(",")]
            if mnem.startswith("IMAD.WIDE"):
                idx = 2 if (parts[1].startswith("P") or parts[1] == "PT") else 1
                # Only Ra (slot 0) and Rb (slot 1); Rc is 64-bit pair so skip slot 2!
                return guard, mnem, parts, {0: idx, 1: idx + 1}, True
            elif mnem.startswith("IMAD") and not mnem.startswith("IMAD.MOV"):
                return guard, mnem, parts, {0: 1, 1: 2, 2: 3}, False
            elif mnem.startswith("IADD3"):
                return guard, mnem, parts, {0: 3, 1: 4, 2: 5}, False
            elif mnem.startswith("LOP3"):
                idx = 1 if (parts[0].startswith("P") or parts[0] == "PT") else 0
                return guard, mnem, parts, {0: idx + 1, 1: idx + 2, 2: idx + 3}, False
            elif mnem.startswith("SHF"):
                return guard, mnem, parts, {0: 1, 1: 2, 2: 3}, False
            elif mnem.startswith("SEL"):
                return guard, mnem, parts, {0: 1, 1: 2}, False
            return None

        def is_plain_r(tok):
            t = tok.split(".")[0]
            return (not tok.startswith(("~", "-"))) and t.startswith("R") and t[1:].isdigit() and ".reuse" not in tok

        for i in range(n - 1):
            if not (1 <= stalls[i] <= 11):
                continue
            r1 = parse_reuse_info(ops_tagged[i])
            if not r1:
                continue
            g1, mn1, p1, sl1, is_wide1 = r1
            written1 = info[i][0]
            changed_op = False

            if is_wide1:
                # Preserve exact proven IMAD.WIDE lookahead up to 2 instructions (skipping non-IMAD.WIDE that don't kill ra/rb)
                killed = set()
                p_killed = set()
                for j in range(i + 1, min(n, i + 3)):
                    r2 = parse_reuse_info(ops_tagged[j])
                    if r2 and r2[4]:  # IMAD.WIDE
                        g2, _, p2, sl2, _ = r2
                        g1_p = g1.lstrip("@!") if g1 else None
                        if (g1 == "" or g1 == g2) and (g1_p is None or g1_p not in p_killed):
                            for slot in (0, 1):
                                tok1 = p1[sl1[slot]]
                                tok2 = p2[sl2[slot]].split(".")[0]
                                if is_plain_r(tok1) and tok1 == tok2 and tok1 not in written1 and tok1 not in killed:
                                    p1[sl1[slot]] = tok1 + ".reuse"
                                    changed_op = True
                        break
                    killed |= info[j][0]
                    p_killed |= info[j][6]
            else:
                # For IADD3, IMAD, LOP3, SHF, SEL: strict immediate next instruction (j = i + 1)
                # (guarantees same RF slot is never clobbered by intervening instruction!)
                # Also only when Y=1 is legal (stall <= 2 for non-IMAD.WIDE or <= 5 if yield-safe).
                # Strict rule: only when stalls[i] <= 2 (so Y=1 is ALREADY set without altering scheduler yield!)
                # OR wait: for IMAD (32-bit, like opt_inv divstep loop), stalls[i] <= 5 is also safe!
                r2 = parse_reuse_info(ops_tagged[i + 1])
                max_s = 5 if mn1.startswith("IMAD") else 2
                if r2 and stalls[i] <= max_s:
                    g2, _, p2, sl2, _ = r2
                    if g1 == "" or g1 == g2:
                        for slot, idx1 in sl1.items():
                            if slot not in sl2:
                                continue
                            tok1 = p1[idx1]
                            tok2 = p2[sl2[slot]].split(".")[0]
                            if (is_plain_r(tok1) and tok1 == tok2
                                    and tok1 not in written1
                                    and not p2[sl2[slot]].startswith(("~", "-"))):
                                p1[idx1] = tok1 + ".reuse"
                                changed_op = True

            if changed_op:
                prefix = (g1 + " ") if g1 else ""
                ops_tagged[i] = prefix + mn1 + " " + ", ".join(p1)
                yields[i] = "Y"
    sch = [f"[B------:R-:W-:{y}:S{s:02d}] {op} ;" for op, s, y in zip(ops_tagged, stalls, yields)]
    verify_zero_write_snoop_rfc(sch, context="exact_schedule")
    return sch, sum(stalls)


_RFC_LINE_RE = re.compile(
    r"\[B[0-5-]{6}:R[0-5-]:W[0-5-]:([Y-]):S(\d\d)(?::[A-Za-z0-9_=]+)?\]\s+(.*?)\s*;"
)
_RFC_GUARD_RE = re.compile(r"^(@!?U?P\d+)\s+(.*)$")
_RFC_BRACKET_REG_RE = re.compile(r"\[[^\]]*\bR(\d+)\b")


def _rfc_reg_num(tok):
    t = tok.strip().lstrip("~-").split(".")[0]
    if t.startswith("R") and t[1:].isdigit():
        return int(t[1:])
    return None


def _parse_rfc_insn(line):
    """Parse a scheduled SASS line for RD7 #024 6-entry zero-write-snoop RFC verification.

    Returns None for labels/directives/blank lines, or:
      (y_flag, stall, mnem, guard, dsts: set[int], src_slots: dict[int, list[tuple[int, bool]]])
    where src_slots maps RF collector slot in {0, 1, 2} -> [(reg_num, has_reuse), ...].
    """
    m = _RFC_LINE_RE.search(line)
    if not m:
        return None
    y_flag = (m.group(1) == "Y")
    stall = int(m.group(2))
    body = m.group(3).strip()
    guard = None
    gm = _RFC_GUARD_RE.match(body)
    if gm:
        guard = gm.group(1)
        body = gm.group(2).strip()
    mnem, rest = body.split(" ", 1) if " " in body else (body, "")
    raw_args = [a.strip() for a in rest.split(",")] if rest else []

    dsts = set()
    src_slots = {}

    def add_src(slot, tok):
        r = _rfc_reg_num(tok)
        if r is not None:
            src_slots.setdefault(slot, []).append((r, ".reuse" in tok))

    def add_src_pair(slot, tok):
        r = _rfc_reg_num(tok)
        if r is not None:
            is_r = ".reuse" in tok
            src_slots.setdefault(slot, []).append((r, is_r))
            src_slots.setdefault(slot, []).append((r + 1, is_r))

    # Uniform / control / barrier / no-GPR-write ops
    if mnem.startswith((
        "BRA", "BRX", "EXIT", "RET", "BAR", "MEMBAR", "DEPBAR", "LDGDEPBAR", "NOP", "NANOSLEEP",
        "LDCU", "S2UR", "UMOV", "UIADD", "UIMAD", "ULOP", "USHF", "USEL", "UISETP", "UPLOP",
        "PLOP3",
    )):
        return y_flag, stall, mnem, guard, dsts, src_slots

    if mnem.startswith("IMAD.WIDE"):
        rd = _rfc_reg_num(raw_args[0])
        if rd is not None:
            dsts.add(rd)
            dsts.add(rd + 1)
        idx = 2 if (raw_args[1].startswith("P") or raw_args[1] == "PT") else 1
        add_src(0, raw_args[idx])
        add_src(1, raw_args[idx + 1])
        add_src_pair(2, raw_args[idx + 2])
    elif mnem.startswith("IMAD.MOV"):
        rd = _rfc_reg_num(raw_args[0])
        if rd is not None:
            dsts.add(rd)
        for sl, tok in enumerate(raw_args[1:4]):
            add_src(sl, tok)
    elif mnem.startswith("IMAD"):
        rd = _rfc_reg_num(raw_args[0])
        if rd is not None:
            dsts.add(rd)
        for sl, tok in enumerate(raw_args[1:4]):
            add_src(sl, tok)
    elif mnem.startswith("IADD3"):
        rd = _rfc_reg_num(raw_args[0])
        if rd is not None:
            dsts.add(rd)
        for sl, tok in enumerate(raw_args[3:6]):
            add_src(sl, tok)
    elif mnem.startswith("LOP3"):
        idx = 1 if (raw_args[0].startswith("P") or raw_args[0] == "PT") else 0
        rd = _rfc_reg_num(raw_args[idx])
        if rd is not None:
            dsts.add(rd)
        for sl, tok in enumerate(raw_args[idx + 1:idx + 4]):
            add_src(sl, tok)
    elif mnem.startswith("MOV"):
        rd = _rfc_reg_num(raw_args[0])
        if rd is not None:
            dsts.add(rd)
        # MOV Rd, Rb encodes its GPR source on RF collector slot 1 on Blackwell SM120.
        if len(raw_args) > 1:
            add_src(1, raw_args[1])
    elif mnem.startswith(("SHF", "SEL", "VIMNMX", "IMNMX", "LEA", "FFMA", "FADD", "FMUL", "PRMT")):
        rd = _rfc_reg_num(raw_args[0])
        if rd is not None:
            dsts.add(rd)
        for sl, tok in enumerate(raw_args[1:4]):
            add_src(sl, tok)
    elif mnem.startswith(("SGXT", "IABS", "I2FP", "MUFU", "I2I", "F2F", "F2I", "POPC", "FLO", "BREV")):
        rd = _rfc_reg_num(raw_args[0])
        if rd is not None:
            dsts.add(rd)
        for sl, tok in enumerate(raw_args[1:3]):
            add_src(sl, tok)
    elif mnem.startswith("ISETP"):
        for sl, tok in enumerate(raw_args[2:4]):
            add_src(sl, tok)
    elif mnem.startswith("SHFL"):
        rd = _rfc_reg_num(raw_args[1])
        if rd is not None:
            dsts.add(rd)
        for sl, tok in enumerate(raw_args[2:5]):
            add_src(sl, tok)
    elif mnem.startswith("LDGSTS"):
        for bm in re.finditer(r"\[([^\]]+)\]", rest):
            for reg_s in re.findall(r"\bR(\d+)\b", bm.group(1)):
                src_slots.setdefault(0, []).append((int(reg_s), False))
    elif mnem.startswith(("LDG", "LDS")) and raw_args:
        if ".256" in mnem:
            rA, rB = _rfc_reg_num(raw_args[0]), _rfc_reg_num(raw_args[1])
            if rA is not None:
                dsts.update(range(rA, rA + 4))
            if rB is not None:
                dsts.update(range(rB, rB + 4))
        elif ".128" in mnem:
            rA = _rfc_reg_num(raw_args[0])
            if rA is not None:
                dsts.update(range(rA, rA + 4))
        elif ".64" in mnem:
            rA = _rfc_reg_num(raw_args[0])
            if rA is not None:
                dsts.update(range(rA, rA + 2))
        else:
            rA = _rfc_reg_num(raw_args[0])
            if rA is not None:
                dsts.add(rA)
        bm = _RFC_BRACKET_REG_RE.search(rest)
        if bm:
            src_slots.setdefault(0, []).append((int(bm.group(1)), False))
    elif mnem.startswith(("STG", "STS", "REDG")):
        bm = _RFC_BRACKET_REG_RE.search(rest)
        if bm:
            src_slots.setdefault(0, []).append((int(bm.group(1)), False))
        for tok in raw_args[1:]:
            if "[" in tok:
                continue
            r = _rfc_reg_num(tok)
            if r is not None:
                width = 4 if (".128" in mnem or ".256" in mnem) else (2 if ".64" in mnem else 1)
                for off in range(width):
                    src_slots.setdefault(1, []).append((r + off, ".reuse" in tok))
    elif mnem.startswith(("S2R", "CS2R")):
        rA = _rfc_reg_num(raw_args[0])
        if rA is not None:
            dsts.add(rA)
            if mnem.startswith("CS2R") and ".32" not in mnem:
                dsts.add(rA + 1)
    elif mnem.startswith("ATOMG"):
        rA = _rfc_reg_num(raw_args[1])
        if rA is not None:
            dsts.add(rA)
        bm = _RFC_BRACKET_REG_RE.search(rest)
        if bm:
            src_slots.setdefault(0, []).append((int(bm.group(1)), False))
        if len(raw_args) > 3:
            add_src(1, raw_args[3])
    else:
        # Conservative fallback for any other GPR instruction: treat arg0 as dst, rest as src0..2
        if raw_args:
            rd = _rfc_reg_num(raw_args[0])
            if rd is not None:
                dsts.add(rd)
            for sl, tok in enumerate(raw_args[1:4]):
                add_src(sl, tok)

    return y_flag, stall, mnem, guard, dsts, src_slots


def check_predicated_rfc_reuse_d8(lines, context="schedule"):
    """Diagnostic RD8 Front U C2 (`rt_d8_off_reuse`) checker for predicated `.reuse` operands.

    Blackwell SM120 / B300 silicon law (RD8 Front U C1-C4):
      - A conditionally predicated instruction (`@P`/`@!P`, excluding `@PT`/`@!PT`/`@UPT`/`@!UPT`)
        executing with 0/32 active lanes does NOT allocate `.reuse` AND evicts its own `(port, bank)`
        even when carrying `.reuse`, breaking downstream `.reuse` chains without caching.
      - Conversely, >= 1/32 active lanes allocates all 32 lanes (so `verify_zero_write_snoop_rfc`
        conservatively models may-allocate & poison-on-write, which remains sound even at W=32).

    Returns a list of diagnostic warning strings (empty if no conditionally predicated `.reuse` found).
    """
    warnings = []
    for idx, line in enumerate(lines):
        parsed = _parse_rfc_insn(line)
        if parsed is None:
            continue
        _y_flag, _stall, _mnem, guard, _dsts, src_slots = parsed
        if guard is None or guard in ("@PT", "@!PT", "@UPT", "@!UPT"):
            continue
        for slot, rlist in src_slots.items():
            for r, has_reuse in rlist:
                if has_reuse:
                    warnings.append(
                        f"RD8_PRED_RFC_REUSE_D8 [{context}] insn#{idx} "
                        f"({guard}, slot={slot}, bank={r % 2}, R{r}.reuse): "
                        f"0/32 lanes evict (port={slot}, bank={r % 2}) without allocating .reuse "
                        f"(RD8 Front U C2): {line.strip()}"
                    )
    return warnings


def verify_zero_write_snoop_rfc(sch_lines, context="schedule", warn_predicated_d8=False):
    """Fail-closed RD7 #024 6-entry (slot in {0,1,2} x bank in {0,1}) zero-write-snoop RFC verifier.

    Blackwell SM120 / SM103a silicon law (#024 & RD8 Front U C1-C4):
      - The 6-entry RFC (3 collector slots x 2 parity banks r%2) has ZERO write-snooping across ALL pipes
        (MOV, FADD, FFMA, IADD3, IMAD, IMAD.WIDE, LDS, LDG, SHFL, MUFU, self-overwriting .reuse).
      - A .reuse + Y=1 (hi[45]=1) entry on (slot, r%2) remains live until EITHER:
          (a) a DIFFERENT register r' != r with r'%2 == r%2 is read on the same slot (read-eviction), OR
          (b) any instruction executes with Y=0 (hi[45]=0, flag `-`), flushing all 6 entries unconditionally
              across S01..S05 (RD11 Front BB: verified by W=1 iso-IPC NVML +65..+132 pJ_dyn SM120 / +98.8 pJ_dyn B300).
      - Multi-warp SMSP sharing (W >= 2, RD11 Front BB): the 6-entry RFC is shared per SMSP and indexed by
        `(Slot in {Ra,Rb,Rc}, Bank in {Even,Odd})`, so Warp B non-.reuse reads to `(s, b)` evict Warp A's `(s, b)`
        while opposite-bank or Slot-C reads preserve 100%.
      - Overwriting `r` on ANY pipe marks the RFC entry dirty; any subsequent read of `r` on `slot`
        (especially at S >= 6 or self-overwriting .reuse) silently returns stale pre-write data!
      - Conditionally predicated ops (`@P`/`@!P`): >= 1/32 lanes allocates all 32 lanes (conservatively
        modeled here as may-allocate & poison-on-write, sound at W=32); call `check_predicated_rfc_reuse_d8`
        (or pass `warn_predicated_d8=True`) for diagnostic Front U C2 `d8` 0/32 eviction warnings.

    Raises RuntimeError (fail-closed) on any violation. Returns total `.reuse` operands audited.
    """
    rfc = {}  # (slot, bank) -> dict(reg, set_idx, set_stall, set_line, dirty_by, dist_since_dirty)
    violations = []
    reuse_audited = 0

    for idx, line in enumerate(sch_lines):
        parsed = _parse_rfc_insn(line)
        if parsed is None:
            continue
        y_flag, stall, mnem, guard, dsts, src_slots = parsed

        # 1. Self-overwriting .reuse & stale RFC hit check (read phase happens BEFORE write phase)
        for slot, rlist in src_slots.items():
            for r, has_reuse in rlist:
                bk = r % 2
                if has_reuse:
                    reuse_audited += 1
                    if r in dsts:
                        violations.append(
                            f"SELF_OVERWRITE_REUSE [{context}] insn#{idx}: "
                            f"R{r}.reuse overwritten by same insn: {line.strip()}"
                        )
                ent = rfc.get((slot, bk))
                if ent is not None:
                    if ent["reg"] == r:
                        if ent["dirty_by"] is not None:
                            d_idx, d_line = ent["dirty_by"]
                            violations.append(
                                f"ZERO_WRITE_SNOOP_RFC_HAZARD [{context}] insn#{idx} "
                                f"(slot={slot}, bank={bk}, R{r}, dist_since_dirty={ent['dist_since_dirty']}c, "
                                f"set_stall=S{ent['set_stall']:02d}): cached at #{ent['set_idx']} "
                                f"`{ent['set_line']}`, overwritten at #{d_idx} `{d_line}`, "
                                f"stale read at #{idx} `{line.strip()}`"
                            )
                    else:
                        # Different register on same (slot, bank) -> read-evicts cached entry
                        del rfc[(slot, bk)]

        # 2. Install new .reuse entries (when Y=1; if Y=0 it flushes immediately at step 4)
        for slot, rlist in src_slots.items():
            for r, has_reuse in rlist:
                if has_reuse and y_flag:
                    rfc[(slot, r % 2)] = {
                        "reg": r,
                        "set_idx": idx,
                        "set_stall": stall,
                        "set_line": line.strip(),
                        "dirty_by": None,
                        "dist_since_dirty": 0,
                    }

        # 3. Write phase: ZERO write-snooping across ALL pipes -> mark any matching live RFC entry dirty
        if dsts:
            for ent in rfc.values():
                if ent["reg"] in dsts and ent["dirty_by"] is None:
                    ent["dirty_by"] = (idx, line.strip())
                    ent["dist_since_dirty"] = 0

        # 4. Flush on Y=0 (hi[45]=0) or unconditional control transfer / barrier; else advance cycle distance
        is_uncond_ctrl = (
            (mnem in ("BRA", "BRA.U", "BRXU.U", "EXIT", "RET") and guard is None)
            or mnem.startswith("BAR")
        )
        if (not y_flag) or is_uncond_ctrl:
            rfc.clear()
        else:
            for ent in rfc.values():
                if ent["dirty_by"] is not None:
                    ent["dist_since_dirty"] += stall

    if violations:
        summary = "\n  ".join(violations[:8])
        raise RuntimeError(
            f"RD7 #024 Zero-Write-Snoop 6-Entry RFC verification FAILED ({len(violations)} finding(s)):\n  {summary}"
        )
    if warn_predicated_d8:
        d8_warns = check_predicated_rfc_reuse_d8(sch_lines, context=context)
        if d8_warns:
            import sys
            for w in d8_warns[:8]:
                sys.stderr.write(f"WARN: {w}\n")
            if len(d8_warns) > 8:
                sys.stderr.write(
                    f"WARN: ... ({len(d8_warns) - 8} more RD8_PRED_RFC_REUSE_D8 diagnostic(s) in {context})\n"
                )
    return reuse_audited


def emit_submod_ops(X, Y, Out, p_borrow, p_add):
    """Return (sub_8_ops, corr_8_ops) for Out = (X - Y) mod P."""
    sub = [
        f"IADD3.X {Out[0]}, {p_borrow}, PT, {X[0]}, ~{Y[0]}, RZ, !PT, PT",
        f"IADD3.X {Out[1]}, {p_borrow}, PT, {X[1]}, ~{Y[1]}, RZ, {p_borrow}, !PT",
        f"IADD3.X {Out[2]}, {p_borrow}, PT, {X[2]}, ~{Y[2]}, RZ, {p_borrow}, !PT",
        f"IADD3.X {Out[3]}, {p_borrow}, PT, {X[3]}, ~{Y[3]}, RZ, {p_borrow}, !PT",
        f"IADD3.X {Out[4]}, {p_borrow}, PT, {X[4]}, ~{Y[4]}, RZ, {p_borrow}, !PT",
        f"IADD3.X {Out[5]}, {p_borrow}, PT, {X[5]}, ~{Y[5]}, RZ, {p_borrow}, !PT",
        f"IADD3.X {Out[6]}, {p_borrow}, PT, {X[6]}, ~{Y[6]}, RZ, {p_borrow}, !PT",
        f"IADD3.X {Out[7]}, {p_borrow}, PT, {X[7]}, ~{Y[7]}, RZ, {p_borrow}, !PT",
    ]
    corr = [
        f"@!{p_borrow} IADD3.X {Out[0]}, {p_add}, PT, {Out[0]}, 0xFFFFFC2F, RZ, !PT, !PT",
        f"@!{p_borrow} IADD3.X {Out[1]}, {p_add}, PT, {Out[1]}, 0xFFFFFFFE, RZ, {p_add}, !PT",
        f"@!{p_borrow} IADD3.X {Out[2]}, {p_add}, PT, {Out[2]}, 0xFFFFFFFF, RZ, {p_add}, !PT",
        f"@!{p_borrow} IADD3.X {Out[3]}, {p_add}, PT, {Out[3]}, 0xFFFFFFFF, RZ, {p_add}, !PT",
        f"@!{p_borrow} IADD3.X {Out[4]}, {p_add}, PT, {Out[4]}, 0xFFFFFFFF, RZ, {p_add}, !PT",
        f"@!{p_borrow} IADD3.X {Out[5]}, {p_add}, PT, {Out[5]}, 0xFFFFFFFF, RZ, {p_add}, !PT",
        f"@!{p_borrow} IADD3.X {Out[6]}, {p_add}, PT, {Out[6]}, 0xFFFFFFFF, RZ, {p_add}, !PT",
        f"@!{p_borrow} IADD3.X {Out[7]}, PT, PT, {Out[7]}, 0xFFFFFFFF, RZ, {p_add}, !PT",
    ]
    return sub, corr


def emit_2p_sub2_ops(X, Y, Out, NineTen0, p0, p1):
    """Out[0..7] + NineTen0*2^256 = 2P - X - Y (9 ops)."""
    return [
        f"IADD3.X {Out[0]}, {p0}, {p1}, ~{X[0]}, 0xFFFFF85E, ~{Y[0]}, PT, PT",
        f"IADD3.X {Out[1]}, {p0}, {p1}, ~{X[1]}, 0xFFFFFFFD, ~{Y[1]}, {p0}, {p1}",
        f"IADD3.X {Out[2]}, {p0}, {p1}, ~{X[2]}, 0xFFFFFFFF, ~{Y[2]}, {p0}, {p1}",
        f"IADD3.X {Out[3]}, {p0}, {p1}, ~{X[3]}, 0xFFFFFFFF, ~{Y[3]}, {p0}, {p1}",
        f"IADD3.X {Out[4]}, {p0}, {p1}, ~{X[4]}, 0xFFFFFFFF, ~{Y[4]}, {p0}, {p1}",
        f"IADD3.X {Out[5]}, {p0}, {p1}, ~{X[5]}, 0xFFFFFFFF, ~{Y[5]}, {p0}, {p1}",
        f"IADD3.X {Out[6]}, {p0}, {p1}, ~{X[6]}, 0xFFFFFFFF, ~{Y[6]}, {p0}, {p1}",
        f"IADD3.X {Out[7]}, {p0}, {p1}, ~{X[7]}, 0xFFFFFFFF, ~{Y[7]}, {p0}, {p1}",
        f"IADD3.X {NineTen0}, PT, PT, ~RZ, 0x00000001, ~RZ, {p0}, {p1}",
    ]


def gen_row_major_mulmod(A, B, Ro, Rt, add_reg=None,
                         pre_sub_corr=None, pre_sub_pred=None,
                         side_ops=None, side_preds=None,
                         tail_return=False):
    """
    Row-Major Dual-Chain .reuse MulMod256 / MadMod256!
    Computes Ro = (A * B + (add_reg if given else 0)) mod P.
    Uses 24 temp regs Rt[0..23] (all even-aligned pairs!).
    Predicates used internally:
      - Row loop: P0 (odd mul), P4 (even mul), P1 (odd stray), P2 (even stray), P3 (fold tmp), P5 (Ro merge)
      - If `pre_sub_corr` is given: `pre_sub_pred` (say P6! NO, P6 is half-group flag in KernelA!)
        HOLD ON: In KernelA, **P6 is NOT free** (P6 holds the half-group selector)!
        Wait: during Row 0 (`i=0`), ZERO predicates are used by the 8 `IMAD.WIDE`s!!
        So `pre_sub_corr` (using e.g. P0 as borrow, P1 as add-carry) finishes 100% BEFORE Row 1 even needs P0/P1!!
        WAIT A SECOND!! CHECK THAT!!
          - Row 0 (`i=0`, 8 `IMAD.WIDE`) uses **ZERO PREDICATES** (all 8 write `RZ` addend, 0 carry-in, 0 carry-out)!!
          - Even with `add_reg` (MadMod256): Row 0 only writes carries into `P0, P1, P2, P3`? Wait: for `add_reg`:
            In Row 0, we add `add_reg[0..7]` into `E0, E2, E4, E6` (`add_reg[0]:add_reg[1]`, `add_reg[2]:add_reg[3]`, `add_reg[4]:add_reg[5]`, `add_reg[6]:add_reg[7]`)!
            Each of those 4 `IMAD.WIDE`s (`A0*B0 + add0:1`, `A0*B2 + add2:3`, `A0*B4 + add4:5`, `A0*B6 + add6:7`) can carry by 1!
            Where do those 4 carries go?
              - `cr0` (from E0, limb 2) -> consumed immediately by `E2 = A0*B2 + add2:3 + cr0`!!
              - `cr2` (from E2, limb 4) -> consumed immediately by `E4 = A0*B4 + add4:5 + cr2`!!
              - `cr4` (from E4, limb 6) -> consumed immediately by `E6 = A0*B6 + add6:7 + cr4`!!
              - `cr6` (from E6, limb 8) -> consumed immediately at `i=1, j=7`: `E8 = A1*B7 + RZ + P4`? Wait: `cr6` goes to limb 8 (`E8`), which ALSO gets `P4` from `i=1, j=5`!
                So just fold `cr6` into `E8` via `IADD3.X` right after `i=1, j=7` (1 op, or save in `P2` which isn't used until `i=2, j=6`!!)!
            LOOK AT THAT: `add_reg` ONLY NEEDS ONE PREDICATE (`P4`) IN ROW 0 AND SAVES `cr6` IN `P2`!
            So `P0, P1, P3, P5` are STILL 100% FREE IN ROW 0 for `pre_sub_corr` (`@!P3` borrow, `P5` add-carry)!!
      - What about `side_ops` (e.g. computing `SubMod256` or `2P - x1 - x2` for the NEXT stage in the shadow of `IMAD.WIDE`s)?
        Wait: in `gen_row_major_mulmod`, `P0, P1, P2, P3, P4, P5` are all used by the row loop — EXCEPT:
        Look at **`P3`**: `P3` is ONLY used for 1 instruction during `i >= 3, j=1` (`IADD3.X clo, P3, ...` -> `IADD3.X chi, ... P3`), AND **`P5`** is ONLY used once per row at `j=0` (`Ro[i]`)!
        Wait: if `side_ops` needs 1 or 2 predicates (like `2P - x1 - x2` needs 2 preds `p0, p1`, or `SubMod256` needs `p_borrow, p_add`), where can `side_ops` run WITHOUT predicate conflicts?!
          1. **During Row 0 (`i=0`, 8 `IMAD.WIDE`s):** `P0, P1, P2, P3, P5` (5 preds!) are 100% FREE!
             -> ALL 8 ops of `SubMod` (part 1) OR ALL 9 ops of `2P - x1 - x2` can run RIGHT INSIDE ROW 0!!
          2. **During the reduction (`8 IMAD.WIDE`s + `Ro[0..7]`):** `P3, P4` are 100% FREE during all 8 `IMAD.WIDE`s (Wait: `P3` only used at the very end `IMAD.WIDE Ro[0], P3, ...` -> before that, `P3, P4` are 100% FREE across `18` instructions!!)!
             -> ALL 8 ops of `SubMod` (part 1) OR ALL 8 ops of `SubMod` correction OR ALL 9 ops of `2P - x1 - x2` run 100% FOR FREE INSIDE THE REDUCTION!!
          3. **If `tail_return=True`**: returns `(main_ops, tail_ops)` where `tail_ops` is the 10-op `Ro[1..7]` final carry-prop tail (which only uses `P0`!) so the CALLER can interleave `tail_ops` RIGHT INSIDE THE NEXT `MulMod`'s Row 0 (`8 IMAD.WIDE`s, where `P0` is 100% FREE!!)!
             **OH!! MY!! GOD!! THAT'S SO CLEAN!!**
             Look at what `tail_return=True` achieves between `Mul 1` and `Mul 2`:
               - `Mul 1` finishes its final `IMAD.WIDE Ro[0]` and hands its 9-op `Ro[1..7]` ALU tail to `Mul 2`!
               - `Mul 2` runs Row 0 (`8 IMAD.WIDE`, uses ZERO preds or only `P4`) INTERLEAVED 1:1 WITH `Mul 1`'s 9-op ALU tail!
               - **ALL 9 TRAILING `S04` OPS OF `Mul 1` BECOME 100% FREE!!**
    """
    E = {0: Ro[0], 2: Ro[2], 4: Ro[4], 6: Ro[6], 8: Rt[12], 10: Rt[14], 12: Rt[16], 14: Rt[18]}
    E_hi = {0: Ro[1], 2: Ro[3], 4: Ro[5], 6: Ro[7], 8: Rt[13], 10: Rt[15], 12: Rt[17], 14: Rt[19]}
    O = {1: Rt[0], 3: Rt[2], 5: Rt[4], 7: Rt[6], 9: Rt[8], 11: Rt[20], 13: Rt[22]}
    O_hi = {1: Rt[1], 3: Rt[3], 5: Rt[5], 7: Rt[7], 9: Rt[9], 11: Rt[21], 13: Rt[23]}

    ops = []
    # Build Row 0 (8 IMAD.WIDE). Notice: A[0] is read in all 8 -> if pre_sub_corr is given,
    # A[0] must be corrected BEFORE Row 0 starts (pre_sub_corr[0]), while A[1..7] are corrected
    # DURING Row 0 (pre_sub_corr[1..7]) so A[1..7] are ready well before Row 1..7!!
    r0_side = list(pre_sub_corr[1:]) if pre_sub_corr else []
    if side_ops and not pre_sub_corr:
        r0_side = list(side_ops)

    if pre_sub_corr:
        ops.append(pre_sub_corr[0])  # A[0] ready before Row 0!

    si = 0
    for j in range(8):
        col = j
        is_ev = (col % 2 == 0)
        dst = E[col] if is_ev else O[col]
        if add_reg is not None and is_ev:
            # Add add_reg[col]:add_reg[col+1] into E[col] with carry chain P4; save final cr6 in P2!
            if col == 0:
                ops.append(f"IMAD.WIDE.U32 {dst}, P4, {A[0]}, {B[0]}, {add_reg[0]}")
            elif col < 6:
                ops.append(f"IMAD.WIDE.U32.X {dst}, P4, {A[0]}, {B[col]}, {add_reg[col]}, P4")
            else: # col == 6: carry goes to limb 8 -> save in P2!
                ops.append(f"IMAD.WIDE.U32.X {dst}, P2, {A[0]}, {B[6]}, {add_reg[6]}, P4")
        else:
            ops.append(f"IMAD.WIDE.U32 {dst}, {A[0]}, {B[j]}, RZ")
        if si < len(r0_side):
            ops.append(r0_side[si]); si += 1
    while si < len(r0_side):
        ops.append(r0_side[si]); si += 1

    # Rows 1..7!
    for i in range(1, 8):
        for j in range(8):
            col = i + j
            is_ev = (col % 2 == 0)
            dst = E[col] if is_ev else O[col]
            p = "P4" if is_ev else "P0"
            if j == 0:
                ops.append(f"IMAD.WIDE.U32 {dst}, {p}, {A[i]}, {B[0]}, {dst}")
                if i == 1:
                    ops.append(f"IADD3 {Ro[1]}, P5, PT, {Ro[1]}, {O[1]}, RZ")
                elif i == 2:
                    ops.append(f"IADD3.X {Ro[2]}, P5, PT, {Ro[2]}, {O_hi[1]}, RZ, P5, !PT")
                elif i == 3:
                    ops.append(f"IADD3.X {Ro[3]}, P5, PT, {Ro[3]}, {O[3]}, RZ, P5, !PT")
                elif i == 4:
                    ops.append(f"IADD3.X {Ro[4]}, P5, PT, {Ro[4]}, {O_hi[3]}, RZ, P5, !PT")
                elif i == 5:
                    ops.append(f"IADD3.X {Ro[5]}, P5, PT, {Ro[5]}, {O[5]}, RZ, P5, !PT")
                elif i == 6:
                    ops.append(f"IADD3.X {Ro[6]}, P5, PT, {Ro[6]}, {O_hi[5]}, RZ, P5, !PT")
                elif i == 7:
                    ops.append(f"IADD3.X {Ro[7]}, P5, PT, {Ro[7]}, {O[7]}, RZ, P5, !PT")
            elif j == 1:
                ops.append(f"IMAD.WIDE.U32 {dst}, {p}, {A[i]}, {B[1]}, {dst}")
                # Fold cr6 (P2 from add_reg) into E8 right at i=2, j=1 (before i=2, j=6 writes P2!)
                if i == 2 and add_reg is not None:
                    ops.append(f"IADD3.X {E[8]}, P3, PT, {E[8]}, RZ, RZ, P2, !PT")
                    ops.append(f"IADD3.X {E_hi[8]}, PT, PT, {E_hi[8]}, RZ, RZ, P3, !PT")
                if i >= 3:
                    c_col = i + 6
                    cp = "P1" if (i % 2 == 1) else "P2"
                    clo = E[c_col] if c_col % 2 == 0 else O[c_col]
                    chi = E_hi[c_col] if c_col % 2 == 0 else O_hi[c_col]
                    ops.append(f"IADD3.X {clo}, P3, PT, {clo}, RZ, RZ, {cp}, !PT")
                    ops.append(f"IADD3.X {chi}, PT, PT, {chi}, RZ, RZ, P3, !PT")
            elif j < 6:
                ops.append(f"IMAD.WIDE.U32.X {dst}, {p}, {A[i]}, {B[j]}, {dst}, {p}")
            elif j == 6:
                cp = "P1" if (i % 2 == 1) else "P2"
                ops.append(f"IMAD.WIDE.U32.X {dst}, {cp}, {A[i]}, {B[6]}, {dst}, {p}")
            elif j == 7:
                ops.append(f"IMAD.WIDE.U32.X {dst}, {A[i]}, {B[7]}, RZ, {p}")

    # Fold last two stray carries + merge Hi + interleaved secp256k1 reduction!
    ops += [
        f"IADD3.X {Rt[18]}, P3, PT, {Rt[18]}, RZ, RZ, P2, !PT",
        f"IADD3.X {Rt[19]}, PT, PT, {Rt[19]}, RZ, RZ, P3, P1",
        f"IADD3.X {Rt[12]}, P5, PT, {Rt[12]}, {O_hi[7]}, RZ, P5, !PT",
        f"IADD3.X {Rt[13]}, P5, PT, {Rt[13]}, {O[9]}, RZ, P5, !PT",
        f"IMAD.WIDE.U32 {Rt[0]}, {Rt[12]}, 0x3D1, RZ",
        f"IADD3.X {Rt[14]}, P5, PT, {Rt[14]}, {O_hi[9]}, RZ, P5, !PT",
        f"IMAD.WIDE.U32.X {Rt[2]}, P2, {Rt[13]}, 0x3D1, {Rt[12]}, !PT",
        f"IADD3.X {Rt[15]}, P5, PT, {Rt[15]}, {O[11]}, RZ, P5, !PT",
        f"IADD3.X {Ro[0]}, P0, P1, {Ro[0]}, {Rt[0]}, RZ, !PT, !PT",
        f"IMAD.WIDE.U32 {Rt[4]}, {Rt[14]}, 0x3D1, RZ",
        f"IADD3.X {Rt[16]}, P5, PT, {Rt[16]}, {O_hi[11]}, RZ, P5, !PT",
        f"IADD3.X {Ro[1]}, P0, P1, {Rt[1]}, {Rt[2]}, {Ro[1]}, P0, P1",
        f"IMAD.WIDE.U32.X {Rt[6]}, P2, {Rt[15]}, 0x3D1, {Rt[14]}, P2",
        f"IADD3.X {Rt[17]}, P5, PT, {Rt[17]}, {O[13]}, RZ, P5, !PT",
        f"IADD3.X {Ro[2]}, P0, P1, {Rt[3]}, {Rt[4]}, {Ro[2]}, P0, P1",
        f"IMAD.WIDE.U32 {Rt[8]}, {Rt[16]}, 0x3D1, RZ",
        f"IADD3.X {Rt[18]}, P5, PT, {Rt[18]}, {O_hi[13]}, RZ, P5, !PT",
        f"IADD3.X {Ro[3]}, P0, P1, {Rt[5]}, {Rt[6]}, {Ro[3]}, P0, P1",
        f"IMAD.WIDE.U32.X {Rt[4]}, P2, {Rt[17]}, 0x3D1, {Rt[16]}, P2",
        f"IADD3.X {Rt[19]}, PT, PT, {Rt[19]}, RZ, RZ, P5, !PT",
        f"IMAD.WIDE.U32 {Rt[0]}, {Rt[18]}, 0x3D1, RZ",
        f"IADD3.X {Ro[4]}, P0, P1, {Rt[7]}, {Rt[8]}, {Ro[4]}, P0, P1",
        f"IMAD.WIDE.U32.X {Rt[2]}, P2, {Rt[19]}, 0x3D1, {Rt[18]}, P2",
        f"IADD3.X {Ro[5]}, P0, P1, {Rt[9]}, {Rt[4]}, {Ro[5]}, P0, P1",
        f"IADD3.X {Ro[6]}, P0, P1, {Rt[5]}, {Rt[0]}, {Ro[6]}, P0, P1",
        f"IADD3.X {Ro[7]}, P0, P1, {Rt[1]}, {Rt[2]}, {Ro[7]}, P0, P1",
        f"IADD3.X {Rt[8]}, P0, PT, {Rt[3]}, RZ, RZ, P0, P1",
        f"PLOP3.LUT P1, PT, P0, P2, PT, 0xFC, 0x0",
        f"IMAD.WIDE.U32.X {Ro[0]}, P3, {Rt[8]}, 0x3D1, {Ro[0]}, !PT",
        f"SEL {Rt[9]}, RZ, 0x3D1, !P1",
        f"IADD3 {Rt[8]}, PT, PT, {Rt[8]}, {Rt[9]}, RZ",
        f"IADD3.X {Rt[9]}, PT, PT, RZ, RZ, RZ, P3, P1",
    ]
    tail = [
        f"IADD3.X {Ro[1]}, P0, PT, {Ro[1]}, {Rt[8]}, RZ, !PT, !PT",
        f"IADD3.X {Ro[2]}, P0, PT, {Ro[2]}, {Rt[9]}, RZ, P0, !PT",
        f"IADD3.X {Ro[3]}, P0, PT, {Ro[3]}, RZ, RZ, P0, !PT",
        f"IADD3.X {Ro[4]}, P0, PT, {Ro[4]}, RZ, RZ, P0, !PT",
        f"IADD3.X {Ro[5]}, P0, PT, {Ro[5]}, RZ, RZ, P0, !PT",
        f"IADD3.X {Ro[6]}, P0, PT, {Ro[6]}, RZ, RZ, P0, !PT",
        f"IADD3.X {Ro[7]}, PT, PT, {Ro[7]}, RZ, RZ, P0, !PT",
    ]
    if tail_return:
        return ops, tail
    return ops + tail


def gen_folded_sqraddmod(A, Ro, Rt, add_reg=None, nine_ten=None):
    """
    45-IMAD.WIDE Folded Direct SqrMod256 / SqrAddMod256!
    Computes Ro = (A^2 + (add_reg + nine_ten*2^256 if given else 0)) mod P.
    Uses 26 temp regs Rt[0..25] (same as RetiredCoder!).
    Notice:
      - If `add_reg` & `nine_ten` are provided (nine_ten is an even pair `[nt0, nt1]` with `nt1 == 0`):
        We add `add_reg[0..7]` directly into the 4 low diagonal `IMAD.WIDE`s (carry chain `P5`),
        and add `nine_ten[0]:nine_ten[1] + P5` into `Hi[0]:Hi[1] = A[4]*A[4] + nine_ten + P5`!
        CHECK MAX VALUE OF `A[4]*A[4] + nine_ten + P5`:
          `A[4] <= 2^32 - 1` -> `A[4]^2 <= 2^64 - 2^33 + 1`.
          `nine_ten <= 2` (from `2P - x1 - x2`), `P5 <= 1`.
          Sum `<= 2^64 - 2^33 + 4 < 2^64` -> **ZERO OVERFLOW GUARANTEED!!**
        ZERO EXTRA INSTRUCTIONS FOR ADDING `2P - x1 - x2`!!
    """
    E = Rt[0:12]   # E[0]=col2 .. E[11]=col13
    O = Rt[12:26]  # O[0]=col1 .. O[13]=col14
    Hi = E[0:8]    # reused after E+O merge!

    ev_ops = [
        f"IMAD.WIDE.U32 {E[0]}, {A[0]}, {A[2]}, RZ",
        f"IMAD.WIDE.U32 {E[2]}, {A[0]}, {A[4]}, RZ",
        f"IMAD.WIDE.U32 {E[4]}, {A[0]}, {A[6]}, RZ",
        f"IMAD.WIDE.U32 {E[6]}, {A[1]}, {A[7]}, RZ",
        f"IMAD.WIDE.U32 {E[8]}, {A[3]}, {A[7]}, RZ",
        f"IMAD.WIDE.U32 {E[10]}, {A[5]}, {A[7]}, RZ",
        f"IMAD.WIDE.U32 {E[2]}, P4, {A[1]}, {A[3]}, {E[2]}",
        f"IMAD.WIDE.U32.X {E[4]}, P4, {A[1]}, {A[5]}, {E[4]}, P4",
        f"IMAD.WIDE.U32.X {E[6]}, P4, {A[2]}, {A[6]}, {E[6]}, P4",
        f"IMAD.WIDE.U32.X {E[8]}, P4, {A[4]}, {A[6]}, {E[8]}, P4",
        f"IMAD.WIDE.U32 {E[4]}, P0, {A[2]}, {A[4]}, {E[4]}",
        f"IMAD.WIDE.U32.X {E[6]}, P0, {A[3]}, {A[5]}, {E[6]}, P0",
    ]
    od_ops = [
        f"IMAD.WIDE.U32 {O[0]}, {A[0]}, {A[1]}, RZ",
        f"IMAD.WIDE.U32 {O[2]}, {A[0]}, {A[3]}, RZ",
        f"IMAD.WIDE.U32 {O[4]}, {A[0]}, {A[5]}, RZ",
        f"IMAD.WIDE.U32 {O[6]}, {A[0]}, {A[7]}, RZ",
        f"IMAD.WIDE.U32 {O[8]}, {A[2]}, {A[7]}, RZ",
        f"IMAD.WIDE.U32 {O[10]}, {A[4]}, {A[7]}, RZ",
        f"IMAD.WIDE.U32 {O[12]}, {A[6]}, {A[7]}, RZ",
        f"IMAD.WIDE.U32 {O[2]}, P1, {A[1]}, {A[2]}, {O[2]}",
        f"IMAD.WIDE.U32.X {O[4]}, P1, {A[1]}, {A[4]}, {O[4]}, P1",
        f"IMAD.WIDE.U32.X {O[6]}, P1, {A[1]}, {A[6]}, {O[6]}, P1",
        f"IMAD.WIDE.U32.X {O[8]}, P1, {A[3]}, {A[6]}, {O[8]}, P1",
        f"IMAD.WIDE.U32.X {O[10]}, P1, {A[5]}, {A[6]}, {O[10]}, P1",
        f"IMAD.WIDE.U32 {O[4]}, P2, {A[2]}, {A[3]}, {O[4]}",
        f"IMAD.WIDE.U32.X {O[6]}, P2, {A[2]}, {A[5]}, {O[6]}, P2",
        f"IMAD.WIDE.U32.X {O[8]}, P2, {A[4]}, {A[5]}, {O[8]}, P2",
        f"IMAD.WIDE.U32 {O[6]}, P3, {A[3]}, {A[4]}, {O[6]}",
    ]
    if add_reg is not None:
        # Use P5 for carry across the 4 low diagonal IMAD.WIDE -> save carry into nine_ten[0] BEFORE P5 is reused for merge!
        diag_lo = [
            f"IMAD.WIDE.U32 {Ro[0]}, P5, {A[0]}, {A[0]}, {add_reg[0]}",
            f"IMAD.WIDE.U32.X {Ro[2]}, P5, {A[1]}, {A[1]}, {add_reg[2]}, P5",
            f"IMAD.WIDE.U32.X {Ro[4]}, P5, {A[2]}, {A[2]}, {add_reg[4]}, P5",
            f"IMAD.WIDE.U32.X {Ro[6]}, P5, {A[3]}, {A[3]}, {add_reg[6]}, P5",
        ]
    else:
        diag_lo = [
            f"IMAD.WIDE.U32 {Ro[0]}, {A[0]}, {A[0]}, RZ",
            f"IMAD.WIDE.U32 {Ro[2]}, {A[1]}, {A[1]}, RZ",
            f"IMAD.WIDE.U32 {Ro[4]}, {A[2]}, {A[2]}, RZ",
            f"IMAD.WIDE.U32 {Ro[6]}, {A[3]}, {A[3]}, RZ",
        ]

    ops = []
    left = ev_ops + diag_lo
    for i in range(16):
        ops.append(left[i])
        ops.append(od_ops[i])

    # If add_reg, immediately fold P5 (carry out of Ro[6]:Ro[7]) into nine_ten[0] (1 op, frees P5 for merge!)
    if add_reg is not None:
        ops.append(f"IADD3.X {nine_ten[0]}, PT, PT, {nine_ten[0]}, RZ, RZ, P5, !PT")

    merge_a = [
        f"IADD3 {O[1]}, P5, PT, {O[1]}, {E[0]}, RZ",
        f"IADD3.X {O[2]}, P5, PT, {O[2]}, {E[1]}, RZ, P5, !PT",
        f"IADD3.X {O[3]}, P5, PT, {O[3]}, {E[2]}, RZ, P5, !PT",
        f"IADD3.X {O[4]}, P5, PT, {O[4]}, {E[3]}, RZ, P5, !PT",
        f"IADD3.X {O[5]}, P5, PT, {O[5]}, {E[4]}, RZ, P5, !PT",
        f"IADD3.X {O[6]}, P5, PT, {O[6]}, {E[5]}, RZ, P5, !PT",
        f"IADD3.X {O[7]}, P5, PT, {O[7]}, {E[6]}, RZ, P5, !PT",
    ]
    stray_b = [
        f"IADD3.X {O[8]}, P3, PT, {O[8]}, RZ, RZ, P3, !PT",
        f"IADD3.X {O[9]}, P3, PT, {O[9]}, RZ, RZ, P3, P0",
        f"IADD3.X {O[10]}, P3, PT, {O[10]}, RZ, RZ, P3, P2",
        f"IADD3.X {O[11]}, P3, PT, {O[11]}, RZ, RZ, P3, P4",
        f"IADD3.X {O[12]}, P3, PT, {O[12]}, RZ, RZ, P3, P1",
        f"IADD3.X {O[13]}, PT, PT, {O[13]}, RZ, RZ, P3, !PT",
    ]
    for i in range(6):
        ops.append(merge_a[i])
        ops.append(stray_b[i])
    ops.append(merge_a[6])

    hi0_add = nine_ten[0] if add_reg is not None else "RZ"
    T = O[0:8]
    U = E[8:12]
    W = O[8:12]
    ops += [
        # Phase 1: Interleave 4 upper diagonals + O[8..13] merge (P5) WITH Ro[1..7] += 2*O[0..6] (P3, P4)!
        f"IMAD.WIDE.U32 {Hi[0]}, {A[4]}, {A[4]}, {hi0_add}",
        f"IADD3.X {O[8]}, P5, PT, {O[8]}, {E[7]}, RZ, P5, !PT",
        f"IADD3.X {Ro[1]}, P3, P4, {Ro[1]}, {O[0]}, {O[0]}, !PT, !PT",
        f"IMAD.WIDE.U32 {Hi[2]}, {A[5]}, {A[5]}, RZ",
        f"IADD3.X {O[9]}, P5, PT, {O[9]}, {E[8]}, RZ, P5, !PT",
        f"IADD3.X {Ro[2]}, P3, P4, {Ro[2]}, {O[1]}, {O[1]}, P3, P4",
        f"IMAD.WIDE.U32 {Hi[4]}, {A[6]}, {A[6]}, RZ",
        f"IADD3.X {O[10]}, P5, PT, {O[10]}, {E[9]}, RZ, P5, !PT",
        f"IADD3.X {Ro[3]}, P3, P4, {Ro[3]}, {O[2]}, {O[2]}, P3, P4",
        f"IMAD.WIDE.U32 {Hi[6]}, {A[7]}, {A[7]}, RZ",
        f"IADD3.X {O[11]}, P5, PT, {O[11]}, {E[10]}, RZ, P5, !PT",
        f"IADD3.X {Ro[4]}, P3, P4, {Ro[4]}, {O[3]}, {O[3]}, P3, P4",
        f"IADD3.X {O[12]}, P5, PT, {O[12]}, {E[11]}, RZ, P5, !PT",
        f"IADD3.X {Ro[5]}, P3, P4, {Ro[5]}, {O[4]}, {O[4]}, P3, P4",
        f"IADD3.X {O[13]}, PT, PT, {O[13]}, RZ, RZ, P5, !PT",
        f"IADD3.X {Ro[6]}, P3, P4, {Ro[6]}, {O[5]}, {O[5]}, P3, P4",
        f"IADD3.X {Ro[7]}, P3, P4, {Ro[7]}, {O[6]}, {O[6]}, P3, P4",
        # Phase 2: 3-way parallel! Hi[0..7] += 2*O[7..13] (P3, P4) || Hi*0x3D1 (P2) || Ro[0..7] += T+U+W (P0, P1)!
        # Careful: T[0..7] aliases O[0..7] (already consumed above!), U[0..3] aliases E[8..11] (already consumed!),
        #          W[0..3] aliases O[8..11] (ONLY write W[0..3] AFTER Hi[1..4] have read O[8..11]!).
        f"IADD3.X {Hi[0]}, P3, P4, {Hi[0]}, {O[7]}, {O[7]}, P3, P4",
        f"IADD3.X {Hi[1]}, P3, P4, {Hi[1]}, {O[8]}, {O[8]}, P3, P4",
        f"IMAD.WIDE.U32 {T[0]}, {Hi[0]}, 0x3D1, RZ",
        f"IADD3.X {Hi[2]}, P3, P4, {Hi[2]}, {O[9]}, {O[9]}, P3, P4",
        f"IMAD.WIDE.U32.X {T[2]}, P2, {Hi[1]}, 0x3D1, {Hi[0]}, !PT",
        f"IADD3.X {Hi[3]}, P3, P4, {Hi[3]}, {O[10]}, {O[10]}, P3, P4",
        f"IADD3.X {Ro[0]}, P0, P1, {Ro[0]}, {T[0]}, RZ, !PT, !PT",
        f"IMAD.WIDE.U32 {T[4]}, {Hi[2]}, 0x3D1, RZ",
        f"IADD3.X {Hi[4]}, P3, P4, {Hi[4]}, {O[11]}, {O[11]}, P3, P4",
        f"IADD3.X {Ro[1]}, P0, P1, {T[1]}, {T[2]}, {Ro[1]}, P0, P1",
        f"IMAD.WIDE.U32.X {T[6]}, P2, {Hi[3]}, 0x3D1, {Hi[2]}, P2",
        f"IADD3.X {Hi[5]}, P3, P4, {Hi[5]}, {O[12]}, {O[12]}, P3, P4",
        f"IADD3.X {Ro[2]}, P0, P1, {T[3]}, {T[4]}, {Ro[2]}, P0, P1",
        f"IMAD.WIDE.U32 {U[0]}, {Hi[4]}, 0x3D1, RZ",
        f"IADD3.X {Hi[6]}, P3, P4, {Hi[6]}, {O[13]}, {O[13]}, P3, P4",
        f"IADD3.X {Ro[3]}, P0, P1, {T[5]}, {T[6]}, {Ro[3]}, P0, P1",
        f"IMAD.WIDE.U32.X {U[2]}, P2, {Hi[5]}, 0x3D1, {Hi[4]}, P2",
        f"IADD3.X {Hi[7]}, PT, PT, {Hi[7]}, RZ, RZ, P3, P4",
        f"IADD3.X {Ro[4]}, P0, P1, {T[7]}, {U[0]}, {Ro[4]}, P0, P1",
        f"IMAD.WIDE.U32 {W[0]}, {Hi[6]}, 0x3D1, RZ",
        f"IADD3.X {Ro[5]}, P0, P1, {U[1]}, {U[2]}, {Ro[5]}, P0, P1",
        f"IMAD.WIDE.U32.X {W[2]}, P2, {Hi[7]}, 0x3D1, {Hi[6]}, P2",
        f"IADD3.X {Ro[6]}, P0, P1, {U[3]}, {W[0]}, {Ro[6]}, P0, P1",
        f"IADD3.X {Ro[7]}, P0, P1, {W[1]}, {W[2]}, {Ro[7]}, P0, P1",
        f"IADD3.X {T[0]}, P0, PT, {W[3]}, RZ, RZ, P0, P1",
        f"PLOP3.LUT P1, PT, P0, P2, PT, 0xFC, 0x0",
        f"IMAD.WIDE.U32.X {Ro[0]}, P3, {T[0]}, 0x3D1, {Ro[0]}, !PT",
        f"SEL {T[1]}, RZ, 0x3D1, !P1",
        f"IADD3 {T[0]}, PT, PT, {T[0]}, {T[1]}, RZ",
        f"IADD3.X {Ro[1]}, P0, PT, {Ro[1]}, {T[0]}, RZ, !PT, !PT",
        f"IADD3.X {T[1]}, PT, PT, RZ, RZ, RZ, P3, P1",
        f"IADD3.X {Ro[2]}, P0, PT, {Ro[2]}, {T[1]}, RZ, P0, !PT",
        f"IADD3.X {Ro[3]}, P0, PT, {Ro[3]}, RZ, RZ, P0, !PT",
        f"IADD3.X {Ro[4]}, P0, PT, {Ro[4]}, RZ, RZ, P0, !PT",
        f"IADD3.X {Ro[5]}, P0, PT, {Ro[5]}, RZ, RZ, P0, !PT",
        f"IADD3.X {Ro[6]}, P0, PT, {Ro[6]}, RZ, RZ, P0, !PT",
        f"IADD3.X {Ro[7]}, PT, PT, {Ro[7]}, RZ, RZ, P0, !PT",
    ]
    return ops


if __name__ == "__main__":
    # Verify ALL 3 fused blocks (MadMod256, Fused Sub+Mul, Folded SqrAddMod256) on GPU 4!
    import ctypes, subprocess, tempfile, os, random
    from toolchain import find_cubit, find_table
    CUBIT = find_cubit()
    TABLE = find_table(CUBIT)
    libcuda = ctypes.CDLL("libcuda.so.1")
    assert libcuda.cuInit(0) == 0
    dev = ctypes.c_int()
    assert libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
    ctx = ctypes.c_void_p()
    assert libcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0

    A = [f"R{8+i}" for i in range(8)]
    B = [f"R{16+i}" for i in range(8)]
    C = [f"R{24+i}" for i in range(8)]
    Ro = [f"R{32+i}" for i in range(8)]
    Rt = [f"R{40+i}" for i in range(26)]
    NT = ["R66", "R67"]

    def verify_block(name, ops, expected_fn, pre_init=None):
        sch, ssum = exact_schedule(ops, apply_reuse=True)
        N_VEC = 256
        rng = random.Random(123)
        va = [0, 1, P-1, P-2, 12345, P-12345] + [rng.randrange(0, P) for _ in range(N_VEC-6)]
        vb = [0, 1, P-1, P-2, 54321, P-54321] + [rng.randrange(0, P) for _ in range(N_VEC-6)]
        vc = [0, 1, P-1, P-2, 99999, P-99999] + [rng.randrange(0, P) for _ in range(N_VEC-6)]
        ba = (ctypes.c_uint32 * (N_VEC*8))()
        bb = (ctypes.c_uint32 * (N_VEC*8))()
        bc = (ctypes.c_uint32 * (N_VEC*8))()
        for t in range(N_VEC):
            for k in range(8):
                ba[t*8+k] = (va[t] >> (32*k)) & 0xFFFFFFFF
                bb[t*8+k] = (vb[t] >> (32*k)) & 0xFFFFFFFF
                bc[t*8+k] = (vc[t] >> (32*k)) & 0xFFFFFFFF
        da, db, dc, do = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
        for d, b in ((da, ba), (db, bb), (dc, bc)):
            libcuda.cuMemAlloc_v2(ctypes.byref(d), N_VEC*32)
            libcuda.cuMemcpyHtoD_v2(d, b, N_VEC*32)
        libcuda.cuMemAlloc_v2(ctypes.byref(do), N_VEC*32)
        body = "\n".join("    " + l for l in sch)
        pre = "\n".join("    " + l for l in (pre_init or []))
        sass = f"""
.entry test
    .reg R0-R79
    .param ptr pa
    .param ptr pb
    .param ptr pc
    .param ptr po
    [B------:R-:W0:-:S02] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W0:-:S02] LDCU.64 UR6, c[0x0][0x380] ;
    [B------:R-:W0:-:S02] LDCU.64 UR8, c[0x0][0x388] ;
    [B------:R-:W0:-:S02] LDCU.64 UR10, c[0x0][0x390] ;
    [B------:R-:W0:-:S02] LDCU.64 UR12, c[0x0][0x398] ;
    [B------:R-:W0:-:S02] S2R R6, SR_TID.X ;
    [B0-----:R-:W-:-:S05] IMAD.U32 R74, R6, 0x20, RZ ;
    [B------:R-:W0:-:S02] LDG.E.128 R8, [R74.U32+UR6] ;
    [B------:R-:W0:-:S02] LDG.E.128 R12, [R74.U32+UR6+0x10] ;
    [B------:R-:W0:-:S02] LDG.E.128 R16, [R74.U32+UR8] ;
    [B------:R-:W0:-:S02] LDG.E.128 R20, [R74.U32+UR8+0x10] ;
    [B------:R-:W0:-:S02] LDG.E.128 R24, [R74.U32+UR10] ;
    [B------:R-:W0:-:S02] LDG.E.128 R28, [R74.U32+UR10+0x10] ;
    [B0-----:R-:W-:-:S02] MOV R67, 0x0 ;
{pre}
{body}
    [B------:R0:W-:-:S02] STG.E.128 [R74.U32+UR12], R32 ;
    [B------:R0:W-:-:S02] STG.E.128 [R74.U32+UR12+0x10], R36 ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".sass", delete=False) as f:
            f.write(sass); sp = f.name
        cp = sp + ".cubin"
        r = subprocess.run([CUBIT, "asm", "--table", TABLE, sp, "-o", cp], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        mod = ctypes.c_void_p()
        assert libcuda.cuModuleLoad(ctypes.byref(mod), cp.encode()) == 0
        fn = ctypes.c_void_p()
        assert libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"test") == 0
        a0,a1,a2,a3 = ctypes.c_uint64(da.value), ctypes.c_uint64(db.value), ctypes.c_uint64(dc.value), ctypes.c_uint64(do.value)
        args = (ctypes.c_void_p * 4)(ctypes.addressof(a0), ctypes.addressof(a1), ctypes.addressof(a2), ctypes.addressof(a3))
        assert libcuda.cuLaunchKernel(fn, 1,1,1, 256,1,1, 0, None, args, None) == 0
        assert libcuda.cuCtxSynchronize() == 0
        ob = (ctypes.c_uint32 * (N_VEC*8))()
        libcuda.cuMemcpyDtoH_v2(ob, do, N_VEC*32)
        bad = 0
        for t in range(N_VEC):
            got = sum(ob[t*8+k] << (32*k) for k in range(8))
            exp = expected_fn(va[t], vb[t], vc[t]) % P
            if got % P != exp:
                if bad < 3: print(f"  [{name}] MISMATCH {t}: got={hex(got%P)} exp={hex(exp)}")
                bad += 1
        print(f"VERIFY {name:32s}: {N_VEC-bad}/{N_VEC} OK ({len(sch)} insts, sum_stalls={ssum})")
        libcuda.cuModuleUnload(mod)
        for d in (da,db,dc,do): libcuda.cuMemFree_v2(d)
        os.unlink(sp); os.unlink(cp)

    # 1. MadMod256: (A*B + C) mod P
    verify_block("MadMod256 (A*B + C)",
                 gen_row_major_mulmod(A, B, Ro, Rt, add_reg=C),
                 lambda a, b, c: (a * b + c) % P)

    # 2. Fused Sub+Mad: ((A - B) * C + A) mod P (uses A as sub-out? Use C as B_mul, out=Ro!)
    sub_ops, corr_ops = emit_submod_ops(A, B, A, "P3", "P5")
    verify_block("Fused Sub+Mad ((A-B)*C + B)",
                 sub_ops + gen_row_major_mulmod(A, C, Ro, Rt, add_reg=B, pre_sub_corr=corr_ops),
                 lambda a, b, c: ((a - b) * c + b) % P)

    # 3. Folded SqrAddMod256: (A^2 + (2P - B - C)) mod P
    sub2 = emit_2p_sub2_ops(B, C, B, NT[0], "P0", "P1")
    verify_block("Folded SqrAddMod (A^2 - B - C)",
                 sub2 + gen_folded_sqraddmod(A, Ro, Rt, add_reg=B, nine_ten=NT),
                 lambda a, b, c: (a * a - b - c) % P)

def delay_row_finalizers(ops, Ro):
    """Delay `IADD3[.X] Ro[1..7], P5, ...` by up to 3 ops inside 256x256 -> eliminates all 7 S04 stalls!"""
    out = list(ops)
    red_i = next((i for i, o in enumerate(out) if "0x3D1" in o), len(out))
    ro_set = set(Ro[1:8])
    for i in range(red_i - 1, -1, -1):
        o = out[i]
        if o.startswith("IADD3") and ", P5, PT," in o:
            dst = o.split()[1].rstrip(",")
            if dst in ro_set:
                rw0 = parse_rw(o)
                srcs = rw0[1]
                pos = i
                for _ in range(3):
                    if pos + 1 >= red_i: break
                    nxt = parse_rw(out[pos + 1])
                    if (nxt[0] & srcs) or ("P5" in nxt[6]) or ("P5" in nxt[7]) or (dst in nxt[1]) or (dst in nxt[0]):
                        break
                    out[pos], out[pos + 1] = out[pos + 1], out[pos]
                    pos += 1
    return out
