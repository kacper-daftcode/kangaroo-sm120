"""CPU-only unit & regression tests for kangaroo-sm120 RD7/RD8/RD9 SASS verifiers."""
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
