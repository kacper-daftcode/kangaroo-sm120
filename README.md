# `kangaroo-sm120`

**Open-source bare-metal Blackwell (`SM120`) SASS kernels and full-stack Pollard's Kangaroo `secp256k1` ECDLP solver — beating closed-source `RCKangaroo v4.0` assembly by +20.5%–21.8% on RTX 5090 and +26.74% iso-clock on RTX PRO 6000, with `0` OPEX encoding errors.**

Built from Python SASS generators assembled directly into standalone ELF `.cubin`s via [`cubit`](https://github.com/kacper-daftcode/cubit) + [`blackwell-isa`](https://github.com/kacper-daftcode/blackwell-isa) (zero `nvcc` / `ptxas` in `KernelA`, `KernelInv`, or `KernelB`).

- **Writeup & Silicon Deep-Dive:** [blackwellsmatter.com — Note #003: Hitting 25.36 GH/s on RTX 5090](https://blackwellsmatter.com/posts/25gh-rtx5090-open-sass.html)
- **Prebuilt Verified `.cubin`s:** [GitHub Releases (`v1.0.0`)](https://github.com/kacper-daftcode/kangaroo-sm120/releases)
- **Toolchain:** [`cubit`](https://github.com/kacper-daftcode/cubit) · [`blackwell-isa`](https://github.com/kacper-daftcode/blackwell-isa)

---

## Verified Benchmark Results

### RTX 5090 (`GB202`, 170 SM, 96 MB L2, 600 W cap)

Counter-ordered interleaved 3-round A/B/C/D/E runs on thermally warmed silicon + live `-dp 14` 78-bit ECDLP solving:

| Configuration (RTX 5090, 600 W) | Iso 2400 MHz (Tot / A-only) | 600 W Boost (3-rd avg) | 600 W Steady (Tot / A-only) | Live `-dp 14` | vs RC (Steady / Live) | `nvdisasm` OPEX |
|---|---:|---:|---:|---:|---:|---:|
| RetiredCoder v4.0 (`kernel_sm120.cubin`, `inv=7`) | `17.71 / 18.22` | `20.78 / 21.43` | `19.48 / 20.05` | `18,998 MKeys/s` | baseline | `171` |
| **Stage 10 Drop-in** (`kernel_sm120_stage10_5090.cubin`) | **`21.56 / 22.30`** | **`24.87 / 25.80`** | **`23.16 / 23.97`** | **`22,475 MKeys/s`** | **`+18.9% / +18.3%`** | **`0`** |
| **Stage 10 Full-Stack** (`rckangaroo_5090_full`, `s2000`, 2-stream `inv=6, 47w`) | **`21.90 / 22.59`** | **`25.17 / 26.02*`** | **`23.48 / 24.22*`** | **`23,130 MKeys/s*`** | **`+20.5% / +21.8%`** | **`0`** |

*\*Cool-start peaks: **25.360 GH/s Boost** (`26.230` KernelA-only), **23.619 GH/s Steady** (`24.373` A-only), and **23,368 MKeys/s** live `-dp 14` with `Err: 0`.*

### RTX PRO 6000 Blackwell Workstation (`GB202`, 188 SM, 128 MB L2) — Pure Iso-Clock

| Configuration (RTX PRO 6000) | 1582 MHz (0% drift) | 1672 MHz | vs RC (Iso Tot) | `nvdisasm` OPEX |
|---|---:|---:|---:|---:|
| RetiredCoder v4.0 (`BS=256, GS=24, inv=7`) | `13.027 / 13.378` | `13.809 / 14.179` | baseline | `171` |
| **Stage 10 Drop-in** (`kernel_sm120_stage10_5090.cubin`) | **`15.900 / 16.331`** | **`16.805 / 17.260`** | **`+22.05%`** | **`0`** |
| **Track B v2** (`GS=28, inv=4`, 376-CTA `KernelB_turbo`) | **`16.511 / 16.860`** | **`17.450 / 17.819`** | **`+26.74%`** | **`0`** |

### 2026-12-13 Refresh — `cubit` A113 (`7209e59`) & RD3–RD6 SM120 Silicon Law Audit (RTX PRO 6000, 400 W Cap)

Paired 6-round counter-ordered `AB/BA` live-silicon measurements on RTX PRO 6000 Blackwell (`188` SMs, `400 W` workstation cap) after pre-timed thermal & VRM/PID warmup (`>= 500 ms` clearing the `175 µs` SM120 VRM ramp and `58–250 ms` cold-boost PID undershoot), comparing baseline `7241ca3` cubins vs refreshed `cubit` A113 + RD5/RD6 cubins:

| Stack (RTX PRO 6000, 400 W cap, 6-rd AB/BA) | Baseline `7241ca3` (med / mean) | Refreshed `A113+RD6` (med / mean) | Delta (med / mean / Iso) | Steady SM / Power | EC / Legality |
|---|---:|---:|---:|---:|---|
| **Stage 10 Drop-in** (`GS=24, inv=7, step=1000`) | `16.767 / 16.778 GH/s` | **`16.793 / 16.802 GH/s`** (`16,802 MKeys/s`) | **`+0.149% / +0.146% / +0.295%`** | `1680 MHz / 387 W` (`10.003 MK/s/MHz`) | `4104/4104` EXACT, `0` findings |
| **Full-Stack 2-Stream** (`GS=24, inv=6, 47w, step=2000`) | `16.650 / 16.646 GH/s` | **`16.655 / 16.662 GH/s`** (`16,662 MKeys/s`) | **`+0.030% / +0.096% / +0.329%`** | `1650 MHz / 400 W` (`10.100 MK/s/MHz`) | `4096/4096` EXACT, `0` findings |
| **Track B v2** (`GS=28, inv=4, 376-CTA KB, step=2000`) | `16.491 / 16.495 GH/s` | **`16.492 / 16.488 GH/s`** (`16,488 MKeys/s`) | **`+0.009% / -0.045%` (`KernelB -0.05%`)** | `1606 MHz / 400 W` (`10.265 MK/s/MHz`) | `4096/4096` EXACT, `0` findings |
| **Live `-dp 14` 74-bit ECDLP Solve** (`rckangaroo_5090_full`) | — | **`16,456–16,545 MKeys/s`** | `19.91M` DPs, known key recovered bit-exact | `400 W` steady | **`Err: 0`** |

**Verified RD3–RD6 & `cubit` A113 (`7209e59`) upgrades included in this refresh:**
- **43-cycle Hoisted-`ISETP` `opt_inv.py` Divstep Loop (`46 → 43 cy/divstep`, `42,262 SM cy/inv @ w=8`):** Unpredicated `VIMNMX.U32 zeros, zeros, bc, PT` preserves the exact `!P0 ⇒ bc == 0 ⇒ zeros == 0` invariant so `ISETP.LT.U32.AND P0, PT, zeros, bc, P0` hoists 5 cycles ahead of `IADD3 bc`, simultaneously accelerating `InvMod256` and eliminating every `IADD3 → ISETP` (`4 < 5`) and `ISETP → BRA.CONV` (`12 < 13`) `DEP_VERIFY` finding (`4096/4096` + `32/32` `w=1` adversarial exact).
- **Zero-Finding `cubit` A113 Strict Legality Across All 7 Cubit-Assembled Cubins (`CUBIT_STRICT_VERIFY=1`):** Closed the latent hot-loop `IADD3 R26 → IADD3 R25` (`3 < 4`) RAW in `gen_stage10_5090.py`, the `LDCU UR3 → [B0] IMAD` (`1 < 2`) barrier-arm race in `sass/kernelB_base.sass`, all 10 `ISETP P3 → PLOP3` (`4 < 5`) fast-path cells in `KernelB_turbo`, all prologue/epilogue `MOV`/`SGXT` → `ISETP` cells, and the `.cold_lpx` `R5` WAR (`B----4- → B----45`). Result: `0` RAW, `0` `dep_cell`, `0` `dep_arm`, `0` `.reuse` rewrites, `0` `nvdisasm` OPEX errors across all 8 kernels.
- **SM120 Single 128-bit Aligned Quad URF Read Port (`#024`, sharpening `#020`):** Replaced legacy Ada synthetic zero `UR63` with hardware `URZ` across all kernels, and co-allocated simultaneously-read uniform operands inside single 128-bit aligned quads `UR[4k:4k+3]` (`UR >> 2`, `cyc = max(II_ALU, |{UR_i >> 2}|)`):
  - `KernelB_turbo`: `Q12 = {UR48:UR49, UR50, UR51}` collapses `UIMAD.WIDE.U32 UR16, UR50, UR51, UR48` to `1q` (preserving live `DPTable` in `UR38:UR39`), `Q11 = {UR44..47}` keeps the task-loop division/stride ops `1q`, and `Q7 = {UR28, UR29, UR30}` (reclaiming dead `BRXU` target `UR30` for `IterCnt - 1`) collapses the hot step-loop `UISETP.GE.AND` from `2q → 1q` (`3 → 1` total multi-quad ops).
  - `KernelA` (`gen_pro6000_ka.py`, `gen_ka_5090.py`, `gen_stage10_5090.py`): `Q11 = {uTwoThrCnt=UR44, uKangGrInd=UR45, uKangCnt=UR46, uThrCnt=UR47}`, `Q10 = {uDP_Mask=UR40, uOne=UR41, JumpsListBase=UR42:43}`, and `Q0 = {CPolicy=UR0:1, IterCnt=UR2, uItLoopInd=UR3}` collapse every hot-loop uniform read to `1q` (plus `Q14 = {..., uBlockID=UR59}` collapses prologue `JumpsListBase` init from `3q → 2q` in `gen_pro6000_ka.py` / `gen_ka_5090.py`).
- **RD7 `#024` Zero-Write-Snoop 6-Entry RFC Verifier Guardrail (`KNG-P0-1`):** `verify_zero_write_snoop_rfc()` in `gen/fused_blocks.py` is enforced fail-closed at the end of `exact_schedule()`, `gen/power_diet.py:apply_full_reuse()`, and `gen/toolchain.py:assemble_cubin()`, rejecting self-overwriting `.reuse` or any cross-pipe overwrite of a live `(slot ∈ {0,1,2} × bank ∈ {0,1})` `.reuse + Y=1` entry without intervening read-eviction on `(slot, r%2)` or `Y=0` flush (`0` findings across all 7 cubit-assembled cubins and `0` `cubit` A113 `CUBIT_VERIFY=1 CUBIT_DEP_VERIFY=1` findings).
- **RD7 `#024` `IMAD.WIDE.U32` Parity-Adaptive Gate (`KNG-P1-1`, RTX PRO 6000 6-rd AB/BA):**
  - **Kept (`gen/opt_inv.py`):** Even-`ri` odd-first pair ordering in `emit_mul_256_by_*` (where `src2 = RZ`) eliminates all `16 → 0` uncached `EE` bank clashes across all 5 `InvMod256` binaries with neutral live throughput (`42,691.3 vs 42,693.0 SM cy/inv @ w=8`; 6-round AB/BA vs `5dd306f`: Stage 10 `iso +0.116% / KB -0.086%`, Full-Stack `mean +0.000% / KB -0.064%`, Track B v2 `med +0.031% / mean -0.039%`, plus live `-dp 14` 74-bit/75-bit/76-bit `secp256k1` solves at `17,973–18,075 MKeys/s` with `Err: 0`).
  - **Honest Revert (`gen/twostream_blocks.py`):** Flipping odd rows `i ∈ {1,3,5,7}` to even-`B` first eliminated `614` static `OO` pairs in `champion_ka_gs28` (`626 → 12`), **but** live SM120 silicon measurements proved it disturbed the `w=8` 2-warp SMSP `3-2-3-2` carry/stall phase (`gen_2way_mulmod`: `620.38 → 621.87 SM cy/op`, `+1.50 cy/op = +0.24%`; 6-rd AB/BA: Full-Stack `iso -0.218%` in 6/6 rounds, Track B v2 `iso -0.151%` in 5/6 rounds) because `src2 = Rc:Rc+1` already reads both banks under the `4c` `IMAD.WIDE` pipe ceiling; reverted `twostream_blocks.py` to its verified `620.38 SM cy/op` schedule.
- **Standalone Harness RD5/RD6 Hygiene:** Upgraded `gen/{fused_blocks,twostream_blocks,power_diet}.py` prologues from `LDC.64` (`28c`) to `LDCU.64` (`10c`), added `MEMBAR.ALL.CTA` after `BAR.SYNC.DEFER_BLOCKING 0x0` before `CS2R.32` (`#017`) and removed spurious `:W0` on fixed-latency `CS2R.32`, and upgraded `bench/{bench_ab,bench_fullstack}.cpp` with pre-timed `>= 500 ms` VRM/PID warmup + PCI-matched NVML telemetry (`SM MHz`, `Power W`, `MKeys/s/MHz`).
- **RD5–RD7 Hazard Audit Verdict:** `0` Zero-Write-Snoop RFC hazards, `0` `R2UR`, `0` `ISETP.*.S64/U64`, `0` `LDCU.256`, and `0` `BAR.SYNC.DEFER_BLOCKING + CS2R` hazards in any production kernel.

---

## Quick Start

### Option 1 — 100% Drop-in Replacement for Stock `./rckangaroo` v4.0

No host rebuild required. Download `kernel_sm120_stage10_5090.cubin` from [Releases](https://github.com/kacper-daftcode/kangaroo-sm120/releases) (or assemble it via `make dropin`) and replace RetiredCoder's `kernel_sm120.cubin`:

```bash
cp dist/kernel_sm120_stage10_5090.cubin /path/to/RCKangaroo/kernel_sm120.cubin
cd /path/to/RCKangaroo && ./rckangaroo -dp 14
```

- 100% ABI-compatible with unmodified `RCKangaroo v4.0` (`BS=256, GS=24, inv=7`).
- Bit-exact `DPs` and `Looped` parity with stock `kernel_sm120.cubin`, `0` OPEX errors (vs 171 in RC).

### Option 2 — Build Everything from Source (`cubit` SASS Generators + Async Full-Stack Solver)

#### Prerequisites
- NVIDIA Blackwell `SM120` GPU (RTX 5090, RTX PRO 6000 Blackwell, RTX 5080, etc.) with CUDA 13.0+ driver/toolkit
- [`cubit`](https://github.com/kacper-daftcode/cubit) built from source (`cargo build --release`)
- Python 3.10+ and `g++` (C++17)

```bash
# 1. Build cubit (the open-source Blackwell SASS assembler)
git clone https://github.com/kacper-daftcode/cubit.git
(cd cubit && cargo build --release)

# 2. Clone kangaroo-sm120 and assemble all cubins + solver + verifiers
git clone https://github.com/kacper-daftcode/kangaroo-sm120.git
cd kangaroo-sm120
export CUBIT_BIN="$(pwd)/../cubit/target/release/cubit"
export CUBIT_TABLE="$(pwd)/../cubit/tables/sm120.json.gz"

make all
```

#### Run the Double-Buffered 2-Stream Async Full-Stack Solver (`rckangaroo_5090_full`)

```bash
# Automatically loads dist/{ka5090_fast,inv_s6_w47_mw2k,kb_gs24_164,core_trackB_sm120}.cubin
# (override cubin directory via RC_CUBIN_DIR=/path/to/cubins)
RC_STEP_CNT=2000 ./build/rckangaroo_5090_full -dp 14
```

#### Run Five-Gate Silicon Verification

```bash
# Gate 1 (0 OPEX) runs automatically on every cubin build when nvdisasm is installed.
# Gates 2 & 3 (adversarial w=1 256/256 + 4104/4104 drop-in EC exact + 4096/4096 full-stack EC exact):
CUDA_VISIBLE_DEVICES=0 make verify

# Track B v2 RTX PRO 6000 benchmark & 4096/4096 EC verifier (GS=28, inv=4, 376-CTA KernelB_turbo):
CUDA_VISIBLE_DEVICES=0 ./build/bench_fullstack \
    dist/champion_ka_gs28_sm120.cubin \
    dist/champion_inv_w8k2_sm120.cubin \
    dist/core_trackB_sm120.cubin \
    256 28 4 256 30 1 2000 dist/champion_kb_turbo_gs28_sm120.cubin 24 376 0 -1 0 50 4096
```

---

## Repository Layout

| Path | Description |
|---|---|
| `gen/fused_blocks.py` | SM120 cycle-accurate scheduler (`exact_schedule`) with generalized legal `.reuse` across `IMAD.WIDE`, `IMAD`, `IADD3`, `LOP3`, `SHF`, `SEL` |
| `gen/twostream_blocks.py` | v4 Zero-MOD2-Bank-Clash odd-first 2-way `MulMod256` (`620.03 SM cy/op`), folded 45-`IMAD.WIDE` `SqrAddMod256` (`438.02 cy/op`), 1-way `MulMod256`, and adversarial `w=1` GPU verifier |
| `gen/opt_inv.py` | SM120 `InvMod256` (`42,377 cy @ w=8`, `32,183 cy @ w=4`, `IMAD -Rc`, `I2FP+LEA.HI+VIMNMX`, `SGXT.U32`, 60 `.reuse` hits) |
| `gen/gen_stage10_5090.py` | Track A 100% drop-in generator → `dist/kernel_sm120_stage10_5090.cubin` |
| `gen/gen_ka_5090.py` | RTX 5090 Full-Stack `KernelA` (`GS=24`, Compact-C `cSlots=20`, `MAX_WARPS=2048`, `--fast_loop`) → `dist/ka5090_fast.cubin` |
| `gen/gen_inv_5090.py` | RTX 5090 2-stream `KernelInv` (`inv=6`, 47 SM-balanced active warps, `0 KB` LDS, `LDG.E.STRONG.GPU` polling) → `dist/inv_s6_w47_mw2k.cubin` |
| `gen/gen_kb_turbo.py` | 100% bit-exact `KernelB_turbo` (32-bit fast loop filter + exact 64-bit `.slow_k`, 1-cycle `SHF.R.S32.HI` sign-extended 192-bit distance, `STG.E.EF.64`, `.regcount 128`, `0 BRXU.U`, `0 OPEX`) |
| `gen/gen_pro6000_ka.py` | Track B v2 RTX PRO 6000 `KernelA` (`GS=28`, Compact-C `cSlots=24`, 12 `SaveRegs`) → `dist/champion_ka_gs28_sm120.cubin` |
| `gen/gen_pro6000_inv.py` | Track B v2 RTX PRO 6000 2-stream `KernelInv` (`inv=4`, `K=2`, early chunk-0 signal, `0 KB` LDS) → `dist/champion_inv_w8k2_sm120.cubin` |
| `gen/build_core.py` | Compiles auxiliary `core_trackB_sm120.cubin` (`KernelGen` & `KernelC`) via `nvcc` or `libnvrtc` + `ptxas` |
| `gen/power_diet.py` | 4-op `mul_4ch` RF-diet A/B experiment (documented in Note #003 Graveyard) |
| `sass/kernelB_base.sass` | Clean, zero-`__raw__`, zero-OPEX SM120 `KernelB` SASS base (derived from GPLv3 `RCKangaroo v4.0`) |
| `solver/` | Double-buffered 2-in-flight async host DP solver (`rckangaroo_5090_full`, derived from `RCKangaroo v4.0`) |
| `bench/` | `bench_ab.cpp` (drop-in verifier/benchmark) & `bench_fullstack.cpp` (unified 2-stream verifier/benchmark) |

---

## Key SM120 Architectural Upgrades

1. **Zero-Bank-Clash 2-Way `MulMod256` (`620.03 SM cy/op`) & Folded `SqrAddMod256` (`438.02 SM cy/op`):** Odd-first `(1,0), (3,2), (5,4), (7,6)` chunks eliminate 128/128 MOD-2 RF bank clashes; delayed `sc_lo` removes all 14 `S05` carry stalls; `Ro[i]` at `pi=2` locks SM120's 2-warp SMSP scheduler into an out-of-phase `3-2-3-2` rhythm (`94.2%` of the `73× IMAD.WIDE` hardware pipe ceiling).
2. **Inverter Spin-Convoy Elimination (`+11.2%` on RTX 5090):** Capping active inverter warps (42w drop-in / 47w 2-stream `inv=6`), replacing `ATOMG.E.OR` stop polling with `LDG.E.STRONG.GPU`, and raising `StopThr` to 96% kills the 15-warp SMSP convoy storm.
3. **Staying Below RTX 5090's 81 MB DRAM-Power L2 Cliff:** `GS=24` + 12 `SaveRegs` + Compact-C (`cSlots=20`) + `MAX_WARPS=2048` + shifted 60 MB persisting L2 window holds active L2 footprint at `72.5 MB` (sustaining `2610 MHz` at 600 W), whereas RTX PRO 6000's 128 MB L2 comfortably runs `GS=28` (`98.9 MB < 104 MB` cliff).
4. **Zero-Bubble Async Host Pipeline:** `KernelB_turbo` + 2-in-flight double-buffered `DPs_dev[2]` / pinned host buffers / `streamDma` eliminates the ~1.5–2.0 ms synchronous host stall per iteration.

---

## Attribution & License

Released under the **GNU General Public License v3.0 (GPLv3)** — see [`LICENSE`](LICENSE).

Host solver framework (`solver/`), `RCGpuUtils.h`, and the `KernelB` baseline algorithm (`sass/kernelB_base.sass`) are derived from RetiredCoder's open-source GPLv3 [RCKangaroo v4.0](https://github.com/RetiredC/RCKangaroo). All SM120 `KernelA` / `KernelInv` / `MulMod256` / `SqrAddMod256` / `InvMod256` SASS generators, `KernelB_turbo` transformations, 2-stream async host pipeline, and verification harnesses were built from scratch using [`cubit`](https://github.com/kacper-daftcode/cubit) and [`blackwell-isa`](https://github.com/kacper-daftcode/blackwell-isa).
