"""CPU-only unit & regression tests for kangaroo-sm120 RD7-RD14 SASS verifiers."""
from __future__ import annotations

from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "gen") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gen"))

import fused_blocks as fb  # noqa: E402
import toolchain as tc  # noqa: E402

COMMITTED_SASS_FILES = [
    "dist/champion_kb_turbo_gs28_sm120.sass",
    "dist/champion_inv_w8k2_sm120.sass",
    "dist/champion_ka_gs28_sm120.sass",
    "dist/kb_gs24_164.sass",
    "dist/inv_s6_w47_mw2k.sass",
    "dist/ka5090_fast.sass",
    "dist/kernel_sm120_stage10_5090.sass",
    "sass/kernelB_base.sass",
]


# ---------------------------------------------------------------------------
# 1. All 8 committed .sass files pass BOTH RFC & RD8/RD9 verifiers (0 errors)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rel_path", COMMITTED_SASS_FILES)
def test_committed_sass_zero_rd7_rd8_rd9_errors(rel_path: str) -> None:
    p = REPO_ROOT / rel_path
    assert p.is_file(), f"missing committed SASS file: {rel_path}"
    lines = p.read_text(encoding="utf-8").splitlines()
    n_reuse = fb.verify_zero_write_snoop_rfc(lines, context=rel_path)
    n_insns = tc.verify_rd8_scoreboard_and_war(lines, context=rel_path)
    assert n_insns > 0
    assert n_reuse >= 0


# ---------------------------------------------------------------------------
# 2. RD9 Rule 5: Fail-closed universal [Y=1, S12..S15] ban (RD9_Y1_STALL_GE12)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stall", [12, 13, 14, 15])
def test_rd9_y1_stall_ge12_rejected_fail_closed(stall: int) -> None:
    sass = [
        ".entry rd9_y1_bad",
        f"    [B------:R-:W-:Y:S{stall:02d}] IADD3 R4, R4, 0x1, RZ ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    with pytest.raises(RuntimeError, match="RD9_Y1_STALL_GE12"):
        tc.verify_rd8_scoreboard_and_war(sass, context=f"y1_s{stall}")


@pytest.mark.parametrize("stall", [12, 13, 14, 15])
def test_rd9_y0_stall_ge12_allowed(stall: int) -> None:
    sass = [
        ".entry rd9_y0_ok",
        f"    [B------:R-:W-:-:S{stall:02d}] IADD3 R4, R4, 0x1, RZ ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    assert tc.verify_rd8_scoreboard_and_war(sass, context=f"y0_s{stall}") == 2


def test_rd9_y1_stall_11_boundary_allowed() -> None:
    sass = [
        ".entry rd9_y1_s11_ok",
        "    [B------:R-:W-:Y:S11] IADD3 R4, R4, 0x1, RZ ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    assert tc.verify_rd8_scoreboard_and_war(sass, context="y1_s11") == 2


def test_assemble_cubin_fails_closed_before_cubit_on_y1_s12(tmp_path: Path) -> None:
    sass = [
        ".entry rd9_assemble_guard",
        "    [B------:R-:W-:Y:S12] NOP ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    with pytest.raises(RuntimeError, match="RD9_Y1_STALL_GE12"):
        tc.assemble_cubin(sass, str(tmp_path / "should_not_exist.cubin"))
    assert not (tmp_path / "should_not_exist.cubin").exists()


# ---------------------------------------------------------------------------
# 3. RD8 Rule 1: [Wx/Rx:Y:S01] -> [Bx] ban (exempting LDGDEPBAR)
# ---------------------------------------------------------------------------
def test_rd8_wx_y_s01_to_bx_rejected() -> None:
    sass = [
        "    [B------:R-:W0:Y:S01] S2R R4, SR_TID.X ;",
        "    [B0-----:R-:W-:-:S02] IADD3 R5, R4, 0x1, RZ ;",
    ]
    with pytest.raises(RuntimeError, match="RD8_WX_Y_S01_TO_BX"):
        tc.verify_rd8_scoreboard_and_war(sass)


def test_rd8_rx_y_s01_to_bx_rejected() -> None:
    sass = [
        "    [B------:R2:W-:Y:S01] STS [R8], R4 ;",
        "    [B--2---:R-:W-:-:S02] MOV R4, 0x0 ;",
    ]
    with pytest.raises(RuntimeError, match="RD8_WX_Y_S01_TO_BX"):
        tc.verify_rd8_scoreboard_and_war(sass)


def test_rd8_wx_noy_s01_to_bx_allowed() -> None:
    sass = [
        "    [B------:R-:W0:-:S01] S2R R4, SR_TID.X ;",
        "    [B0-----:R-:W-:-:S02] IADD3 R5, R4, 0x1, RZ ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(sass) == 2


def test_rd8_wx_y_s02_to_bx_allowed() -> None:
    sass = [
        "    [B------:R-:W0:Y:S02] S2R R4, SR_TID.X ;",
        "    [B0-----:R-:W-:-:S02] IADD3 R5, R4, 0x1, RZ ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(sass) == 2


def test_rd8_ldgdepbar_y_s01_to_bx_exempt() -> None:
    sass = [
        "    [B------:R-:W0:Y:S01] LDGDEPBAR ;",
        "    [B0-----:R-:W-:-:S04] DEPBAR.LE SB0, 0x0 ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(sass) == 2


# ---------------------------------------------------------------------------
# 4. RD8 Rule 2: Unconditional DEPBAR.LE S >= 4 (both Y=0 and Y=1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("y_ch,stall", [("-", 1), ("-", 2), ("-", 3), ("Y", 1), ("Y", 2), ("Y", 3)])
def test_rd8_depbar_le_lt4_rejected(y_ch: str, stall: int) -> None:
    sass = [f"    [B------:R-:W-:{y_ch}:S{stall:02d}] DEPBAR.LE SB0, 0x0 ;"]
    with pytest.raises(RuntimeError, match="RD8_DEPBAR_LE_STALL_LT4"):
        tc.verify_rd8_scoreboard_and_war(sass)


@pytest.mark.parametrize("y_ch,stall", [("-", 4), ("Y", 4), ("-", 6), ("Y", 6)])
def test_rd8_depbar_le_ge4_allowed(y_ch: str, stall: int) -> None:
    sass = [f"    [B------:R-:W-:{y_ch}:S{stall:02d}] DEPBAR.LE SB0, 0x0 ;"]
    assert tc.verify_rd8_scoreboard_and_war(sass) == 1


# ---------------------------------------------------------------------------
# 5. RD8 Rule 3: S2UR non-uniform SR ban
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sr", ["SR_TID.X", "SR_TID.Y", "SR_TID.Z", "SR_LANEID", "SR_VIRTID"])
def test_rd8_s2ur_nonuniform_sr_rejected(sr: str) -> None:
    sass = [f"    [B------:R-:W0:-:S02] S2UR UR4, {sr} ;"]
    with pytest.raises(RuntimeError, match="RD8_S2UR_NONUNIFORM_SR"):
        tc.verify_rd8_scoreboard_and_war(sass)


def test_rd8_s2ur_uniform_ctaid_allowed() -> None:
    sass = ["    [B------:R-:W0:-:S02] S2UR UR4, SR_CTAID.X ;"]
    assert tc.verify_rd8_scoreboard_and_war(sass) == 1


# ---------------------------------------------------------------------------
# 6. RD8 Rule 4: Post-FIFO LDS_ADDR WAR ban
# ---------------------------------------------------------------------------
def test_rd8_lds_addr_war_unwaited_overwrite_rejected() -> None:
    sass = [
        "    [B------:R1:W0:-:S02] LDS.128 R4, [R10] ;",
        "    [B------:R-:W-:-:S02] IADD3 R10, R10, 0x10, RZ ;",
    ]
    with pytest.raises(RuntimeError, match="RD8_LDS_ADDR_WAR"):
        tc.verify_rd8_scoreboard_and_war(sass)


def test_rd8_lds_addr_war_waited_rbar_allowed() -> None:
    sass = [
        "    [B------:R1:W0:-:S02] LDS.128 R4, [R10] ;",
        "    [B-1----:R-:W-:-:S02] IADD3 R10, R10, 0x10, RZ ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(sass) == 2


def test_rd8_lds_addr_war_waited_wbar_allowed() -> None:
    sass = [
        "    [B------:R1:W0:-:S02] LDS.128 R4, [R10] ;",
        "    [B0-----:R-:W-:-:S02] IADD3 R10, R10, 0x10, RZ ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(sass) == 2


# ---------------------------------------------------------------------------
# 7. RD7 #024 RFC zero-write-snoop & RD8 predicated d8 helper
# ---------------------------------------------------------------------------
def test_rd7_rfc_self_overwrite_reuse_rejected() -> None:
    sass = [
        "    [B------:R-:W-:Y:S06] IADD3 R16, PT, PT, R16.reuse, R18, RZ ;",
        "    [B------:R-:W-:-:S02] IADD3 R20, PT, PT, R16, R18, RZ ;",
    ]
    with pytest.raises(RuntimeError, match="SELF_OVERWRITE_REUSE"):
        fb.verify_zero_write_snoop_rfc(sass)


def test_rd7_rfc_cross_pipe_overwrite_stale_read_rejected() -> None:
    sass = [
        "    [B------:R-:W-:Y:S02] IADD3 R22, PT, PT, R16.reuse, R18, RZ ;",
        "    [B------:R-:W-:Y:S06] MOV R16, 0x10 ;",
        "    [B------:R-:W-:-:S02] IADD3 R24, PT, PT, R16, R18, RZ ;",
    ]
    with pytest.raises(RuntimeError, match="ZERO_WRITE_SNOOP_RFC_HAZARD"):
        fb.verify_zero_write_snoop_rfc(sass)


def test_rd7_rfc_yield_flush_clears_dirty_entry() -> None:
    sass = [
        "    [B------:R-:W-:Y:S02] IADD3 R22, PT, PT, R16.reuse, R18, RZ ;",
        "    [B------:R-:W-:-:S06] MOV R16, 0x10 ;",
        "    [B------:R-:W-:-:S02] IADD3 R24, PT, PT, R16, R18, RZ ;",
    ]
    assert fb.verify_zero_write_snoop_rfc(sass) == 1


def test_rd8_predicated_rfc_reuse_d8_diagnostic() -> None:
    sass = [
        "    [B------:R-:W-:Y:S02] @P0 IADD3 R22, PT, PT, R16.reuse, R18, RZ ;",
    ]
    warns = fb.check_predicated_rfc_reuse_d8(sass)
    assert len(warns) == 1
    assert "RD8_PRED_RFC_REUSE_D8" in warns[0]


# ---------------------------------------------------------------------------
# 8. RD10 P0 CCTL.E.RML2 dirty-write silent-obliteration ban
# ---------------------------------------------------------------------------
def test_rd10_cctl_rml2_rejected_fail_closed() -> None:
    sass = [
        "    [B------:R-:W-:-:S02] CCTL.E.RML2 [R4.64] ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD10_CCTL_RML2_DIRTY_DISCARD"):
        tc.verify_rd8_scoreboard_and_war(sass)
    # Explicit opt-in allowlist for verified 128B-aligned dead scratch
    assert tc.verify_rd8_scoreboard_and_war(sass, allow_cctl_rml2=True) == 2


def test_rd10_cctl_ivall_not_flagged_as_rml2() -> None:
    sass = [
        "    [B------:R-:W-:-:S04] CCTL.IVALL ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(sass) == 2


# ---------------------------------------------------------------------------
# 9. RD11 P0 54-op SB0..SB5 cap (54 allowed, 55 fail-closed)
# ---------------------------------------------------------------------------
def test_rd11_sb_54_allowed_and_55_rejected_fail_closed() -> None:
    body_54 = [
        f"    [B------:R-:W5:-:S02] LDG.E.128 R4, [R2.64+0x{i * 16:x}] ;"
        for i in range(54)
    ] + ["    [B-----5:R-:W-:-:S05] EXIT ;"]
    assert tc.verify_rd8_scoreboard_and_war(body_54) == 55

    body_55 = [
        f"    [B------:R-:W5:-:S02] LDG.E.128 R4, [R2.64+0x{i * 16:x}] ;"
        for i in range(55)
    ] + ["    [B-----5:R-:W-:-:S05] EXIT ;"]
    with pytest.raises(RuntimeError, match="RD11_SB_OVERFLOW_54"):
        tc.verify_rd8_scoreboard_and_war(body_55)


def test_rd11_sb_striped_w4_w5_64_ops_allowed() -> None:
    striped = [
        f"    [B------:R-:W{4 + (i & 1)}:-:S02] LDG.E.128 R4, [R2.64+0x{i * 16:x}] ;"
        for i in range(64)
    ] + ["    [B----45:R-:W-:-:S05] EXIT ;"]
    assert tc.verify_rd8_scoreboard_and_war(striped) == 65


# ---------------------------------------------------------------------------
# 10. RD10 P0 UMEMSETS URZ-only & FENCE.VIEW.ASYNC.S guards
# ---------------------------------------------------------------------------
def test_rd10_umemsets_non_urz_rejected_fail_closed() -> None:
    sass = [
        "    [B------:R-:W-:-:S02] UMEMSETS.64 [UR4], UR6, UR8 ;",
        "    [B------:R-:W-:-:S02] FENCE.VIEW.ASYNC.S ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD10_UMEMSETS_NON_URZ"):
        tc.verify_rd8_scoreboard_and_war(sass)


def test_rd10_umemsets_missing_fence_view_rejected_and_fenced_allowed() -> None:
    bad = [
        "    [B------:R-:W-:-:S02] UMEMSETS.64 [UR4], URZ, UR8 ;",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
        "    [B------:R-:W0:-:S02] LDS.128 R4, [R10] ;",
        "    [B0-----:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD10_UMEMSETS_NO_FENCE_VIEW"):
        tc.verify_rd8_scoreboard_and_war(bad)

    good = [
        "    [B------:R-:W-:-:S02] UMEMSETS.64 [UR4], URZ, UR8 ;",
        "    [B------:R-:W-:-:S02] FENCE.VIEW.ASYNC.S ;",
        "    [B------:R-:W0:-:S02] LDS.128 R4, [R10] ;",
        "    [B0-----:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(good) == 4


# ---------------------------------------------------------------------------
# 11. RD10/RD11 P0 UFHADD/UFHFMA .FTZ/.FMZ & Trap 715 guards
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("insn", [
    "UFHADD.FTZ UR4, UR5, UR6 ;",
    "UFHADD.FMZ UR4, UR5, UR6 ;",
    "UFHFMA.FTZ UR4, UR5, UR6, UR7 ;",
    "UFHFMA.FMZ UR4, UR5, UR6, UR7 ;",
])
def test_rd10_ufh_ftz_fmz_trap715_rejected(insn: str) -> None:
    sass = [f"    [B------:R-:W-:-:S04] {insn}"]
    with pytest.raises(RuntimeError, match="RD10_UFH_FTZ_FMZ_TRAP715"):
        tc.verify_rd8_scoreboard_and_war(sass)


def test_rd10_ufh_clean_and_uf2fp_urz_rules() -> None:
    ok = [
        "    [B------:R-:W-:-:S04] UFHADD.BF16 UR4, UR5, UR6 ;",
        "    [B------:R-:W-:-:S04] UFHFMA.F16 UR4, UR5, UR6, UR7 ;",
        "    [B------:R-:W-:-:S04] UF2FP.F16.F32.PACK_AB UR4, UR5, UR6, URZ ;",
        "    [B------:R-:W-:-:S04] UF2FP.BF16.F32.MERGE_C UR4, URZ, UR6, UR7 ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok) == 4

    bad_pack = ["    [B------:R-:W-:-:S04] UF2FP.F16.F32.PACK_AB UR4, UR5, UR6, UR7 ;"]
    with pytest.raises(RuntimeError, match="RD10_UF2FP_TRAP715"):
        tc.verify_rd8_scoreboard_and_war(bad_pack)

    bad_merge = ["    [B------:R-:W-:-:S04] UF2FP.F16.F32.MERGE_C UR4, UR5, UR6, UR7 ;"]
    with pytest.raises(RuntimeError, match="RD10_UF2FP_TRAP715"):
        tc.verify_rd8_scoreboard_and_war(bad_merge)


@pytest.mark.parametrize("insn", [
    "UTCATOMSWS.FIND_AND_SET.ALIGN UR4, [R6], UR8 ;",
    "CREDUX.MAX.F32 UR4, R6 ;",
    "FFMA2 R4, R6, R8, R10 ;",
    "MUFU.EX2.F16X2 R4, R6 ;",
])
def test_rd10_rd11_sm120_trap715_opcodes_rejected(insn: str) -> None:
    sass = [f"    [B------:R-:W-:-:S04] {insn}"]
    with pytest.raises(RuntimeError, match="RD10_SM120_TRAP715"):
        tc.verify_rd8_scoreboard_and_war(sass)


# ---------------------------------------------------------------------------
# 12. RD11/RD12 B300 portability checks (BAR.SYNC >= S08, BRA >= S04, Traps, STSM.x4)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stall", [1, 6, 7])
def test_rd11_b300_bar_defer_lt8_rejected(stall: int) -> None:
    sass = [
        f"    [B------:R-:W-:Y:S{stall:02d}] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W-:-:S02] MEMBAR.SC.CTA ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD11_B300_BAR_DEFER_STALL_LT8"):
        tc.verify_b300_portability(sass)


def test_rd11_b300_bar_defer_s08_and_bra_s04_allowed() -> None:
    sass = [
        "    [B------:R-:W-:Y:S08] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W-:-:S02] MEMBAR.SC.CTA ;",
        "    [B------:R-:W-:Y:S04] @P0 BRA L_loop ;",
        "    [B------:R-:W-:Y:S05] BRA.U L_done ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_b300_portability(sass) == 5


@pytest.mark.parametrize("stall", [1, 2, 3])
def test_rd11_b300_bra_lt4_rejected(stall: int) -> None:
    sass = [f"    [B------:R-:W-:Y:S{stall:02d}] BRA.U L_loop ;"]
    with pytest.raises(RuntimeError, match="RD11_B300_BRA_STALL_LT4"):
        tc.verify_b300_portability(sass)


def test_rd10_rd11_b300_trap715_ufpu_and_packed_mufu() -> None:
    with pytest.raises(RuntimeError, match="RD10_B300_SM120_UFPU_TRAP715"):
        tc.verify_b300_portability(["    [B------:R-:W-:-:S04] UFFMA UR4, UR5, UR6, UR7 ;"])
    with pytest.raises(RuntimeError, match="RD11_B300_MUFU_PACKED_TRAP715"):
        tc.verify_b300_portability(["    [B------:R-:W-:-:S04] MUFU.TANH.BF16X2 R4, R6 ;"])
    # Packed EX2 is LIVE on B300
    assert tc.verify_b300_portability(["    [B------:R-:W-:-:S04] MUFU.EX2.BF16X2 R4, R6 ;"]) == 1


def test_rd12_b300_smem_portability_warnings() -> None:
    sass = [
        "    [B------:R0:W-:-:S04] STSM.16.M88.4 [R10], R4 ;",
        "    [B------:R0:W-:-:S04] STSM.16.M88.4 [R10+0x10], R8 ;",
        "    [B------:R-:W0:-:S04] ATOMS.CAST.SPIN.64 R4, [R12], R6 ;",
    ]
    warns = tc.check_rd12_b300_smem_portability_warnings(sass)
    assert any("RD12_B300_STSM4_THROTTLE" in w for w in warns)
    assert any("RD12_ATOMS_CAST_SPIN" in w for w in warns)


def test_assemble_cubin_fails_closed_before_cubit_on_rd10_cctl_rml2(tmp_path: Path) -> None:
    sass = [
        ".entry rd10_assemble_guard",
        "    [B------:R-:W-:-:S02] CCTL.E.RML2 [R4.64] ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    with pytest.raises(RuntimeError, match="RD10_CCTL_RML2_DIRTY_DISCARD"):
        tc.assemble_cubin(sass, str(tmp_path / "should_not_exist.cubin"))
    assert not (tmp_path / "should_not_exist.cubin").exists()


# ---------------------------------------------------------------------------
# 13. RD13 P0 guards: CS2R.64 (lo/hi S>=6), CS2UR (SM120 S>=6 non-ALU / B300 trap),
#     BAR 0 partial-count Trap 715, ungated USETMAXREG.TRY_ALLOC spin, 3-WG 504 cap,
#     & SM120 UTMALDG.3D.W128 Trap 715 (with live SCATTER4/UTMAPF.GATHER4 allowed!)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("reg_read", ["R4", "R5"])
@pytest.mark.parametrize("stall", [1, 4, 5])
def test_rd13_cs2r64_symmetric_lo_hi_stall_lt6_rejected_both_arches(reg_read: str, stall: int) -> None:
    sass = [
        f"    [B------:R-:W-:-:S{stall:02d}] CS2R R4, SR_CLOCKLO ;",
        f"    [B------:R-:W-:-:S02] MOV R6, {reg_read} ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD13_CS2R64_STALL_LT6"):
        tc.verify_rd8_scoreboard_and_war(sass)
    with pytest.raises(RuntimeError, match="RD13_CS2R64_STALL_LT6"):
        tc.verify_b300_portability(sass)


def test_rd13_cs2r64_s06_and_cs2r32_s04_allowed() -> None:
    sass = [
        "    [B------:R-:W-:-:S06] CS2R R4, SR_CLOCKLO ;",
        "    [B------:R-:W-:-:S02] IADD3 R6, R4, R5, RZ ;",
        "    [B------:R-:W-:-:S03] CS2R R10, SR_GLOBALTIMERLO ;",
        "    [B------:R-:W-:-:S03] NOP ;",
        "    [B------:R-:W-:-:S02] MOV R12, R11 ;",
        "    [B------:R-:W-:-:S04] CS2R.32 R14, SR_CLOCKLO ;",
        "    [B------:R-:W-:-:S02] MOV R15, R14 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(sass) == 8
    assert tc.verify_b300_portability(sass) == 8


@pytest.mark.parametrize("consumer", [
    "UMOV UR8, UR4 ;",
    "UMOV UR8, UR5 ;",
    "MOV R6, UR4 ;",
    "MOV R6, UR5 ;",
])
@pytest.mark.parametrize("stall", [4, 5])
def test_rd13_sm120_cs2ur_non_alu_stall_lt6_rejected(consumer: str, stall: int) -> None:
    sass = [
        f"    [B------:R-:W-:-:S{stall:02d}] CS2UR UR4, SR_CLOCKLO ;",
        f"    [B------:R-:W-:-:S02] {consumer}",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD13_CS2UR_NON_ALU_STALL_LT6"):
        tc.verify_rd8_scoreboard_and_war(sass)


def test_rd13_sm120_cs2ur_uiadd3_s04_and_non_alu_s06_allowed_and_b300_traps() -> None:
    ok_sm120 = [
        "    [B------:R-:W-:-:S04] CS2UR.32 UR4, SR_CLOCKLO ;",
        "    [B------:R-:W-:-:S02] UIADD3 UR6, UR4, 0x1, URZ ;",
        "    [B------:R-:W-:-:S06] CS2UR UR8, SR_CLOCKLO ;",
        "    [B------:R-:W-:-:S02] MOV R6, UR9 ;",
        "    [B------:R-:W-:-:S02] UMOV UR10, UR8 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_sm120) == 6

    bad_alu_s03 = [
        "    [B------:R-:W-:-:S03] CS2UR.32 UR4, SR_CLOCKLO ;",
        "    [B------:R-:W-:-:S02] UIADD3 UR6, UR4, 0x1, URZ ;",
    ]
    with pytest.raises(RuntimeError, match="RD13_CS2UR_ALU_STALL_LT4"):
        tc.verify_rd8_scoreboard_and_war(bad_alu_s03)

    # On B300, CS2UR is ABSENT from sm_103a ISA -> fail-closed Trap 715
    with pytest.raises(RuntimeError, match="RD13_B300_CS2UR_ABSENT_TRAP"):
        tc.verify_b300_portability(ok_sm120)


def test_rd13_bar0_partial_count_trap715_and_bar1_clean() -> None:
    bad_bar0 = [
        ".entry bar0_partial_bad",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x0, 0x80 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    with pytest.raises(RuntimeError, match="RD13_BAR0_PARTIAL_COUNT_TRAP715"):
        tc.verify_rd8_scoreboard_and_war(bad_bar0)
    with pytest.raises(RuntimeError, match="RD13_BAR0_PARTIAL_COUNT_TRAP715"):
        tc.verify_b300_portability(bad_bar0)

    ok_bar1 = [
        ".entry bar1_ok",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x1, 0x80 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_bar1) == 3
    assert tc.verify_b300_portability(ok_bar1) == 3


def test_rd13_usetmaxnreg_ungated_spin_warning_and_3wg_504_cap() -> None:
    ungated = [
        ".entry umr_ungated",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
        "L_spin: [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x68 ;",
        "    [B------:R-:W-:-:S05] @!UP0 BRA L_spin ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    warns = tc.check_rd13_usetmaxnreg_spin_warnings(ungated)
    assert len(warns) == 1 and "RD13_USETMAXREG_UNGATED_SPIN" in warns[0]
    with pytest.warns(RuntimeWarning, match="RD13_USETMAXREG_UNGATED_SPIN"):
        tc.verify_rd8_scoreboard_and_war(ungated)
    with pytest.raises(RuntimeError, match="RD13_USETMAXREG_UNGATED_SPIN"):
        tc.verify_rd8_scoreboard_and_war(ungated, strict_usetmaxnreg_spin=True)

    gated = [
        ".entry umr_gated",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x2, 0x180 ;",
        "L_spin: [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x68 ;",
        "    [B------:R-:W-:-:S05] @!UP0 BRA L_spin ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    assert tc.check_rd13_usetmaxnreg_spin_warnings(gated) == []
    assert tc.verify_rd8_scoreboard_and_war(gated, strict_usetmaxnreg_spin=True) == 5

    bad_504 = [
        ".entry umr_3wg_512",
        "    [B------:R-:W-:-:S02] USETMAXREG.DEALLOC.CTAPOOL 0xa0 ;",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x2, 0x180 ;",
        "    [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xb0 ;",
        "    [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xb0 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    with pytest.raises(RuntimeError, match="RD13_3WG_CTAPOOL_504_CAP"):
        tc.verify_rd8_scoreboard_and_war(bad_504)


def test_rd13_sm120_w128_trap715_and_live_scatter4_utmapf_allowed() -> None:
    w128_sass = [
        "    [B------:R-:W-:-:S02] UTMALDG.3D.W128 [UR4], desc[UR6], UR8 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD13_SM120_W128_TRAP715"):
        tc.verify_rd8_scoreboard_and_war(w128_sass)
    # LIVE on B300!
    assert tc.verify_b300_portability(w128_sass) == 2

    # LIVE on BOTH SM120 & B300: UTMASTG.2D.SCATTER4 & UTMAPF.L2.2D.GATHER4!
    live_sm120_tma = [
        "    [B------:R-:W-:-:S02] UTMASTG.2D.SCATTER4 [UR4], desc[UR6], UR8 ;",
        "    [B------:R-:W-:-:S02] UTMAPF.L2.2D.GATHER4 desc[UR6], UR8 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(live_sm120_tma) == 3
    assert tc.verify_b300_portability(live_sm120_tma) == 3


# ---------------------------------------------------------------------------
# 14. RD14 Wave-10 P0 guards: BAR d>=6 arming, BAR.* [EXEMPT] clobber & dual-EXEMPT
#     async proxy, P0-carry stall floors (IADD3->IMAD.X S05 B300, IADD->IADD.X S05 SM120),
#     IMAD.WIDE Rd_hi S>=4 & IMAD.HI odd-Rc Trap 715, unified SB FIRST_N 53->54,
#     & same-kernel SUST -> TLD/TEX/TLD4 stale-L1 hazard
# ---------------------------------------------------------------------------
def test_rd14_bar_defer_arm_d6_cumulative_spacers_and_hard_drain() -> None:
    # S=1 + 4x ALU [S01] -> d=5 < 6 slips 99.87% -> REJECTED on BOTH SM120 & B300!
    bad_d5_spacers = [
        "    [B------:R-:W-:Y:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W-:Y:S01] IADD3 R4, PT, PT, R4, 0x1, RZ ;",
        "    [B------:R-:W-:Y:S01] IADD3 R5, PT, PT, R5, 0x1, RZ ;",
        "    [B------:R-:W-:Y:S01] IADD3 R6, PT, PT, R6, 0x1, RZ ;",
        "    [B------:R-:W-:Y:S01] IADD3 R7, PT, PT, R7, 0x1, RZ ;",
        "    [B------:R-:W0:-:S02] LDS.128 R8, [R10] ;",
        "    [B0-----:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD14_BAR_DEFER_ARM_D6"):
        tc.verify_rd8_scoreboard_and_war(bad_d5_spacers)
    with pytest.raises(RuntimeError, match="RD14_BAR_DEFER_ARM_D6"):
        tc.verify_b300_portability(bad_d5_spacers)

    # UMOV is Class 2 (BBBP), NOT a Class 0 ALU spacer! S=5 -> UMOV must fail!
    bad_umov_class2 = [
        "    [B------:R-:W-:-:S05] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W-:-:S02] UMOV UR4, 0x42 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD14_BAR_DEFER_ARM_D6"):
        tc.verify_rd8_scoreboard_and_war(bad_umov_class2)
    with pytest.raises(RuntimeError, match="RD14_BAR_DEFER_ARM_D6"):
        tc.verify_b300_portability(bad_umov_class2)

    # S=1 + ALU [S05] -> d=6 >= 6 before LDS -> ALLOWED on BOTH SM120 & B300!
    ok_d6_spacers = [
        "    [B------:R-:W-:Y:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W-:-:S05] IADD3 R4, PT, PT, R4, 0x1, RZ ;",
        "    [B------:R-:W0:-:S02] LDS.128 R8, [R10] ;",
        "    [B0-----:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_d6_spacers) == 4
    assert tc.verify_b300_portability(ok_d6_spacers) == 4

    # [S00, Y=0] hard drain (ptxas -O0) allowed; [S00, Y=1] does NOT drain -> rejected!
    ok_hard_drain = [
        "    [B------:R-:W-:-:S00] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W0:-:S02] LDS.128 R8, [R10] ;",
        "    [B0-----:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_hard_drain) == 3
    assert tc.verify_b300_portability(ok_hard_drain) == 3

    bad_s00_y1 = [
        "    [B------:R-:W-:Y:S00] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W0:-:S02] LDS.128 R8, [R10] ;",
        "    [B0-----:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD14_BAR_DEFER_ARM_D6"):
        tc.verify_rd8_scoreboard_and_war(bad_s00_y1)

    # Preserved B300 >= S08 guard before MEMBAR.SC.CTA (even when d=6 passes d>=6!)
    b300_d6_membar = [
        "    [B------:R-:W-:Y:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W-:-:S05] IADD3 R4, PT, PT, R4, 0x1, RZ ;",
        "    [B------:R-:W-:-:S02] MEMBAR.SC.CTA ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(b300_d6_membar) == 4  # SM120 d=6 OK
    with pytest.raises(RuntimeError, match="RD11_B300_BAR_DEFER_STALL_LT8"):
        tc.verify_b300_portability(b300_d6_membar)


def test_rd14_decode_sched_mark_and_bar_exempt_clobber() -> None:
    assert tc.decode_rd14_sched_mark(0x0000000000000000) == (0, "NONE")
    assert tc.decode_rd14_sched_mark(0x0400000000000000) == (1, "START")
    assert tc.decode_rd14_sched_mark(0x0800000000000000) == (2, "TILE")
    assert tc.decode_rd14_sched_mark(0x1000000000000000) == (4, "END")
    assert tc.decode_rd14_sched_mark(0x1400000000000000) == (5, "EXEMPT")

    bad_variants = [
        "    [B------:R-:W-:-:S06:EXEMPT] BAR.SYNC 0x1, 0x40 ;",
        "    [B------:R-:W-:Y:S08:EX] @P2 BAR.ARV 0x1, 0x40 ;",
        "    [B------:R-:W-:-:S06] @P2 BAR.RED.POPC P0, 0x2, 0x40, PT [EXEMPT] ;",
        "    [B------:R-:W-:Y:S08] @P2 BAR.ARV 0x1, 0x40 ; /* hi=0x1400000000000c00 */",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x1, 0x40 bits[124:122]=101 ;",
    ]
    for bad_line in bad_variants:
        sass = [bad_line, "    [B------:R-:W-:-:S05] EXIT ;"]
        with pytest.raises(RuntimeError, match="RD14_BAR_EXEMPT_CLOBBER"):
            tc.verify_rd8_scoreboard_and_war(sass)
        with pytest.raises(RuntimeError, match="RD14_BAR_EXEMPT_CLOBBER"):
            tc.verify_b300_portability(sass)

    # SYNCS.ARRIVE [EXEMPT] is 100% hardware-disjoint from BAR.* (0/444 stale; RD14 KK-3)!
    ok_syncs_ex = [
        "    [B------:R-:W-:-:S06] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W-:-:S02:EXEMPT] SYNCS.ARRIVE.TRANS64 [UR4], UR6 ;",
        "    [B------:R-:W-:-:S02] SYNCS.ARRIVE [UR4] [EX] ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_syncs_ex) == 4
    assert tc.verify_b300_portability(ok_syncs_ex) == 4


def test_rd14_async_proxy_dual_exempt_without_membar_all_cta() -> None:
    bad_dual_ex = [
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
        "    [B------:R-:W-:-:S02:EXEMPT] FENCE.VIEW.ASYNC.S ;",
        "    [B------:R-:W-:-:S02:EXEMPT] UBLKCP.G.S [UR4], [UR6] ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD14_ASYNC_PROXY_DUAL_EXEMPT"):
        tc.verify_rd8_scoreboard_and_war(bad_dual_ex)
    with pytest.raises(RuntimeError, match="RD14_ASYNC_PROXY_DUAL_EXEMPT"):
        tc.verify_b300_portability(bad_dual_ex)

    # Protected by MEMBAR.ALL.CTA (even when all words marked EXEMPT, since MEMBAR is BBBB!)
    ok_ptxas_all_ex = [
        "    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "    [B------:R-:W-:-:S02:EXEMPT] MEMBAR.ALL.CTA ;",
        "    [B------:R-:W-:-:S02:EXEMPT] FENCE.VIEW.ASYNC.S ;",
        "    [B------:R-:W-:-:S02:EXEMPT] UBLKCP.G.S [UR4], [UR6] ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_ptxas_all_ex) == 5
    assert tc.verify_b300_portability(ok_ptxas_all_ex) == 5

    # Single-EXEMPT (only FENCE or only UBLKCP) is 0/444 safe (KK-4)
    ok_single_ex = [
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
        "    [B------:R-:W-:-:S02:EXEMPT] FENCE.VIEW.ASYNC.S ;",
        "    [B------:R-:W-:-:S02] UBLKCP.G.S [UR4], [UR6] ;",
        "    [B------:R-:W-:-:S02] FENCE.VIEW.ASYNC.S ;",
        "    [B------:R-:W-:-:S02:EXEMPT] UBLKCP.G.S [UR8], [UR10] ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_single_ex) == 6
    assert tc.verify_b300_portability(ok_single_ex) == 6


@pytest.mark.parametrize("stall", [1, 2, 3])
def test_rd14_p0_carry_iadd3_to_iadd3x_lt4_rejected_both_arches(stall: int) -> None:
    sass = [
        f"    [B------:R-:W-:-:S{stall:02d}] IADD3 R4, P0, PT, R6, R7, RZ ;",
        "    [B------:R-:W-:-:S04] IADD3.X R5, PT, PT, R8, R9, RZ, P0, !PT ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD14_P0_CARRY_STALL_FLOOR"):
        tc.verify_rd8_scoreboard_and_war(sass)
    with pytest.raises(RuntimeError, match="RD14_P0_CARRY_STALL_FLOOR"):
        tc.verify_b300_portability(sass)


def test_rd14_p0_carry_b300_iadd3_imadx_s05_and_sm120_native_iadd_s05() -> None:
    # B300 cross-pipe IADD3 -> IMAD.X FAILS 32/32 at S04, passes at S05 (RD14 LL-9)!
    iadd3_imadx_s04 = [
        "    [B------:R-:W-:-:S04] IADD3 R4, P0, PT, R6, R7, RZ ;",
        "    [B------:R-:W-:-:S04] IMAD.X R5, R8, R9, R10, P0 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD14_P0_CARRY_STALL_FLOOR"):
        tc.verify_b300_portability(iadd3_imadx_s04)

    iadd3_imadx_s05 = [
        "    [B------:R-:W-:-:S05] IADD3 R4, P0, PT, R6, R7, RZ ;",
        "    [B------:R-:W-:-:S04] IMAD.X R5, R8, R9, R10, P0 ;",
        "    [B------:R-:W-:-:S04] IADD3 R12, P1, PT, R14, R15, RZ ;",
        "    [B------:R-:W-:-:S04] IADD3.X R13, PT, PT, R16, R17, RZ, P1, !PT ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_b300_portability(iadd3_imadx_s05) == 5
    assert tc.verify_rd8_scoreboard_and_war(iadd3_imadx_s05) == 5

    # SM120 Explorer-measured (LL-S6): native IADD/IADD.X -> IADD.X/IADD3.X requires S05,
    # whereas IADD -> IMAD.X passes at S04!
    for bad_sm120_iadd in (
        [
            "    [B------:R-:W-:-:S04] IADD R4, P0, R6, R7 ;",
            "    [B------:R-:W-:-:S04] IADD.X R5, PT, R8, R9, P0 ;",
        ],
        [
            "    [B------:R-:W-:-:S04] IADD.X R4, P0, R6, R7, PT ;",
            "    [B------:R-:W-:-:S04] IADD.X R5, PT, R8, R9, P0 ;",
        ],
        [
            "    [B------:R-:W-:-:S04] IADD R4, P0, R6, R7 ;",
            "    [B------:R-:W-:-:S04] IADD3.X R5, PT, PT, R8, R9, RZ, P0, !PT ;",
        ],
    ):
        with pytest.raises(RuntimeError, match="RD14_P0_CARRY_STALL_FLOOR"):
            tc.verify_rd8_scoreboard_and_war(bad_sm120_iadd)

    ok_sm120_iadd = [
        "    [B------:R-:W-:-:S05] IADD R4, P0, R6, R7 ;",
        "    [B------:R-:W-:-:S05] IADD.X R5, P0, R8, R9, P0 ;",
        "    [B------:R-:W-:-:S04] IADD3.X R10, PT, PT, R11, R12, RZ, P0, !PT ;",
        "    [B------:R-:W-:-:S04] IADD R14, P1, R15, R16 ;",
        "    [B------:R-:W-:-:S04] IMAD.X R17, R18, R19, R20, P1 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_sm120_iadd) == 6


@pytest.mark.parametrize("stall", [1, 2, 3])
@pytest.mark.parametrize("consumer", [
    "IMAD.WIDE.U32 R8, R5, R12, RZ ;",
    "IMAD.WIDE.U32 R8, R12, R5, RZ ;",
    "IMAD.U32 R8, R5, R12, RZ ;",
    "IADD3 R8, PT, PT, R5, R12, RZ ;",
])
def test_rd14_imad_wide_rdhi_lt4_rejected_both_arches(stall: int, consumer: str) -> None:
    sass = [
        f"    [B------:R-:W-:-:S{stall:02d}] IMAD.WIDE.U32 R4, R10, R11, RZ ;",
        f"    [B------:R-:W-:-:S04] {consumer}",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    with pytest.raises(RuntimeError, match="RD14_IMAD_WIDE_RDHI_S04"):
        tc.verify_rd8_scoreboard_and_war(sass)
    with pytest.raises(RuntimeError, match="RD14_IMAD_WIDE_RDHI_S04"):
        tc.verify_b300_portability(sass)


def test_rd14_imad_wide_3tier_safe_cases_and_imad_hi_odd_rc_trap715() -> None:
    # Tier-1 Rd->Rc (S01 legal!), Tier-2 Rd_lo->Ra (S01 legal!), Tier-3 Rd_hi->Ra at S04 (legal!)
    ok_wide_3tier = [
        "    [B------:R-:W-:-:S01] IMAD.WIDE.U32 R4, R10, R11, RZ ;",
        "    [B------:R-:W-:-:S01] IMAD.WIDE.U32 R6, R12, R13, R4 ;",
        "    [B------:R-:W-:-:S04] IMAD.WIDE.U32 R8, R6, R14, RZ ;",
        "    [B------:R-:W-:-:S04] IMAD.WIDE.U32 R16, R9, R15, RZ ;",
        "    [B------:R-:W-:-:S04] IMAD.HI.U32 R20, R10, R11, R6 ;",
        "    [B------:R-:W-:-:S04] IMAD.HI.U32 R21, R10, R11, RZ ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_wide_3tier) == 7
    assert tc.verify_b300_portability(ok_wide_3tier) == 7

    for odd_hi in (
        "    [B------:R-:W-:-:S04] IMAD.HI.U32 R20, R10, R11, R7 ;",
        "    [B------:R-:W-:-:S04] IMAD.HI.U32 R20, P0, R10, R11, R9 ;",
    ):
        with pytest.raises(RuntimeError, match="RD14_IMAD_HI_ODD_RC_TRAP715"):
            tc.verify_rd8_scoreboard_and_war([odd_hi])
        with pytest.raises(RuntimeError, match="RD14_IMAD_HI_ODD_RC_TRAP715"):
            tc.verify_b300_portability([odd_hi])


def test_rd14_sb_first_n_53_unified_ldg_tld_suld_cross_barrier_freeze() -> None:
    # Unified 32 LDG + 22 TLD = 54 loads on SB5, followed by 1 load onto EMPTY SB4 -> REJECTED!
    bad_first_54 = (
        [f"    [B------:R-:W5:-:S02] LDG.E.128 R4, [R2.64+0x{i * 16:x}] ;" for i in range(32)]
        + [f"    [B------:R-:W5:-:S02] TLD.LZ.P R8, R10, RZ, 0x0, 2D, 0xf ;" for _ in range(22)]
        + [
            "    [B------:R-:W4:-:S02] SULD.D.BA.2D.STRONG.SM.IGN R12, [R14], UR4 ;",
            "    [B----45:R-:W-:-:S05] EXIT ;",
        ]
    )
    with pytest.raises(RuntimeError, match="RD14_SB_FIRST_N_53"):
        tc.verify_rd8_scoreboard_and_war(bad_first_54)
    with pytest.raises(RuntimeError, match="RD14_SB_FIRST_N_53"):
        tc.verify_b300_portability(bad_first_54)

    # FIRST_53 (32 LDG + 21 TLD = 53 on SB5, then SULD onto SB4) -> ALLOWED!
    ok_first_53 = (
        [f"    [B------:R-:W5:-:S02] LDG.E.128 R4, [R2.64+0x{i * 16:x}] ;" for i in range(32)]
        + [f"    [B------:R-:W5:-:S02] TLD4.R.2D R8, R10, RZ, 0x0 ;" for _ in range(21)]
        + [
            "    [B------:R-:W4:-:S02] SULD.D.BA.2D.STRONG.SM.IGN R12, [R14], UR4 ;",
            "    [B----45:R-:W-:-:S05] EXIT ;",
        ]
    )
    assert tc.verify_rd8_scoreboard_and_war(ok_first_53) == 55
    assert tc.verify_b300_portability(ok_first_53) == 55

    # Draining SB5 before issuing onto SB4 -> ALLOWED!
    ok_drained_54 = (
        [f"    [B------:R-:W5:-:S02] LDG.E.128 R4, [R2.64+0x{i * 16:x}] ;" for i in range(32)]
        + [f"    [B------:R-:W5:-:S02] TLD.LZ.P R8, R10, RZ, 0x0, 2D, 0xf ;" for _ in range(22)]
        + [
            "    [B-----5:R-:W4:-:S02] SULD.D.BA.2D.STRONG.SM.IGN R12, [R14], UR4 ;",
            "    [B----4-:R-:W-:-:S05] EXIT ;",
        ]
    )
    assert tc.verify_rd8_scoreboard_and_war(ok_drained_54) == 56


@pytest.mark.parametrize("reader", [
    "TLD.LZ.P R8, R10, RZ, 0x0, 2D, 0xf ;",
    "TLD4.R.2D R8, R10, RZ, 0x0 ;",
    "TEX.B.2D R8, R10, RZ, 0x0 ;",
])
def test_rd14_sust_to_tld_stale_l1_rejected_across_membar_and_cctl_ivall(reader: str) -> None:
    bad = [
        ".entry sust_tld_hazard",
        "    [B------:R0:W-:-:S02] SUST.D.BA.2D.STRONG.SM.IGN [R4], R6, UR4 ;",
        "    [B0-----:R-:W-:-:S04] MEMBAR.SC.GPU ;",
        "    [B------:R-:W-:-:S04] CCTL.IVALL ;",
        "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
        f"    [B------:R-:W1:-:S02] {reader}",
        "    [B-1----:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    with pytest.raises(RuntimeError, match="RD14_SUST_TO_TLD_STALE_L1"):
        tc.verify_rd8_scoreboard_and_war(bad)
    with pytest.raises(RuntimeError, match="RD14_SUST_TO_TLD_STALE_L1"):
        tc.verify_b300_portability(bad)


def test_rd14_sust_cures_suld_and_next_kernel_boundary_allowed() -> None:
    # Cure 1: SULD in the same kernel (16/16 NEW)
    ok_suld = [
        ".entry sust_suld_ok",
        "    [B------:R0:W-:-:S02] SUST.D.BA.2D.STRONG.SM.IGN [R4], R6, UR4 ;",
        "    [B0-----:R-:W1:-:S02] SULD.D.BA.2D.STRONG.SM.IGN R8, [R4], UR4 ;",
        "    [B-1----:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_suld) == 3
    assert tc.verify_b300_portability(ok_suld) == 3

    # Cure 2: Next kernel launch boundary (.entry k1 -> .entry k2)
    ok_two_kernels = [
        ".entry k1_writer",
        "    [B------:R0:W-:-:S02] SUST.D.BA.2D.STRONG.SM.IGN [R4], R6, UR4 ;",
        "    [B0-----:R-:W-:-:S05] EXIT ;",
        ".endentry",
        ".entry k2_reader",
        "    [B------:R-:W1:-:S02] TLD.LZ.P R8, R10, RZ, 0x0, 2D, 0xf ;",
        "    [B-1----:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    assert tc.verify_rd8_scoreboard_and_war(ok_two_kernels) == 4
    assert tc.verify_b300_portability(ok_two_kernels) == 4


def test_rd14_fused_blocks_exact_schedule_clean_on_sm120_and_b300() -> None:
    A = [f"R{8 + i}" for i in range(8)]
    B = [f"R{16 + i}" for i in range(8)]
    Ro = [f"R{32 + i}" for i in range(8)]
    Rt = [f"R{40 + i}" for i in range(26)]
    mul_sch, _ = fb.exact_schedule(fb.gen_row_major_mulmod(A, B, Ro, Rt))
    sqr_sch, _ = fb.exact_schedule(fb.gen_folded_sqraddmod(A, Ro, Rt))
    assert tc.verify_rd8_scoreboard_and_war(mul_sch, context="mulmod") == len(mul_sch)
    assert tc.verify_b300_portability(mul_sch, context="mulmod_b300") == len(mul_sch)
    assert tc.verify_rd8_scoreboard_and_war(sqr_sch, context="sqraddmod") == len(sqr_sch)
    assert tc.verify_b300_portability(sqr_sch, context="sqraddmod_b300") == len(sqr_sch)


def test_assemble_cubin_fails_closed_before_cubit_on_rd14_bar_exempt(tmp_path: Path) -> None:
    sass = [
        ".entry rd14_assemble_guard",
        "    [B------:R-:W-:Y:S08:EXEMPT] @P2 BAR.ARV 0x1, 0x40 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    with pytest.raises(RuntimeError, match="RD14_BAR_EXEMPT_CLOBBER"):
        tc.assemble_cubin(sass, str(tmp_path / "should_not_exist.cubin"))
    assert not (tmp_path / "should_not_exist.cubin").exists()
