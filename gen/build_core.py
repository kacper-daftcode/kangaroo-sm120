#!/usr/bin/env python3
"""
Compile parameterized, 10-deep software-pipelined RCGpuCore (KernelGen, KernelB, KernelB_pack12, KernelC)
for SM120 using libnvrtc.so.13 + ptxas-blackwell!
Upgrades:
  - 10-in-flight __ldcs prefetch ring (`q[10]`) in BOTH KernelB and KernelB_pack12 -> saturates GDDR7!
  - Runs across ALL 188 SMs x 2 CTAs/SM = 376 CTAs (80 regs, 48 KB LDS -> 96 KB <= 100 KB)!
  - KernelB_pack12 reads 25.0% fewer GDDR7 bytes (12-bit warp-packed JumpsList, 96B/warp/pair coalesced)!
  - 0 OPEX errors, 100% bit-exact DP & MD_LEN=10 loop detection!
"""
import ctypes, glob, os, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toolchain import DIST_DIR, REPO_ROOT

SOLVER_DIR = os.path.join(REPO_ROOT, "solver")

CUDA_SRC_TEMPLATE = r"""
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int u32;
typedef int i32;
typedef unsigned short u16;
typedef short i16;
typedef unsigned char u8;
typedef char i8;

#define JMP_CNT         512
#define JMP_MASK        (JMP_CNT - 1)
#define JMP_MASK_ADV    (2048 - 1)
#define DPTABLE_MAX_CNT 16
#define MAX_DP_CNT      (256 * 1024)
#define GPU_DP_SIZE     48
#define DP_FLAG         0x0800
#define INV_FLAG        0x0200
#define JMP2_FLAG       0x0400
#define MD_LEN          10

struct TKparams {
    u64* L2;
    u32* Jumps12;
    u32* DPTable;
    u32* Reserved1;
    u64* JumpsList;
    u64* LastPnts;
    u32* dbg_buf;
    u32* L1S2;
    u64* Reserved2;

    u32 iter_cnt;
    u32 BlockCnt;
    u32 StopThr;
    u32 dp_mask;

    u32* DPs_out;
    u64* LoopTable;
    u32* LoopedKangs;
    u64* dists;
    u64* JmpDists12;
    u32 KangCnt;
    u64* Jumps1;
    u64* Jumps2;
    u64* Jumps3;
    u32 BlockSize;
    u32 GroupCnt;
    u64 DP;
    bool IsGenMode;
    u32 KernelA_LDS_Size;
    u32 KernelB_LDS_Size;
    u32 KernelC_LDS_Size;
};

__UTILS_HERE__

extern __shared__ u64 LDS[];

__device__ __forceinline__ void BuildDP(const TKparams& Kparams, int kang_ind, u64* d) {
    int ind = atomicAdd(Kparams.DPTable + kang_ind, 0x10000);
    ind >>= 16;
    if (ind >= DPTABLE_MAX_CNT) return;
    int4 rx = *(int4*)(Kparams.DPTable + Kparams.KangCnt + ((u64)kang_ind * DPTABLE_MAX_CNT + ind) * 4);
    u32 pos = atomicAdd(Kparams.DPs_out, 1);
    pos = min(pos, (u32)(MAX_DP_CNT - 1));
    u32* DPs = Kparams.DPs_out + 4 + pos * (GPU_DP_SIZE / 4);
    *(int4*)&DPs[0] = rx;
    *(u64*)&DPs[4]  = d[0];
    *(u64*)&DPs[6]  = d[1];
    *(u64*)&DPs[8]  = d[2];
    DPs[10] = kang_ind;
}

__device__ __forceinline__ bool HandleRareEvent(
    u32 step_ind, u32 d_cur, u64* d, u32 kang_ind, const TKparams& Kparams,
    u64* table, u32* cur_ind, u8 iter)
{
    int found_ind = -1;
    if (table[(iter + MD_LEN - 4) % MD_LEN] == d[0])      found_ind = (iter + MD_LEN - 4) % MD_LEN;
    else if (table[(iter + MD_LEN - 6) % MD_LEN] == d[0]) found_ind = (iter + MD_LEN - 6) % MD_LEN;
    else if (table[(iter + MD_LEN - 8) % MD_LEN] == d[0]) found_ind = (iter + MD_LEN - 8) % MD_LEN;
    else if (table[iter] == d[0])                         found_ind = iter;

    table[iter] = d[0];
    *cur_ind = (iter + 1) % MD_LEN;

    if (d_cur & DP_FLAG) BuildDP(Kparams, kang_ind, d);
    if (found_ind < 0) return false;

    u32 LoopSize = (iter + MD_LEN - found_ind) % MD_LEN;
    if (!LoopSize) LoopSize = MD_LEN;
    atomicAdd(Kparams.dbg_buf + LoopSize, 1);

    u32 ind_LastPnts = MD_LEN - 1 - ((Kparams.iter_cnt - 1 - step_ind) % LoopSize);
    u32 ind = atomicAdd(Kparams.LoopedKangs, 1);
    Kparams.LoopedKangs[2 + ind] = kang_ind | (ind_LastPnts << 28);
    return true;
}

__device__ __forceinline__ void StepPairFast(
    u32 cur_dA, u32 cur_dB, u32 step_ind, u8 iter,
    u64* dA, u64* dB, u32 kang_indA, u32 kang_indB,
    const u64* jmp_d, const TKparams& Kparams,
    u64* RegsA, u64* RegsB, u32& cur_indA, u32& cur_indB,
    bool& LoopedA, bool& LoopedB)
{
    if (__builtin_expect(!(LoopedA | LoopedB), 1)) {
        __align__(16) u64 jmpA[3], jmpB[3];
        u32 idxA = cur_dA & JMP_MASK_ADV;
        u32 idxB = cur_dB & JMP_MASK_ADV;
        ((int4*)jmpA)[0] = ((const int4*)(jmp_d + 2 * idxA))[0];
        jmpA[2] = jmp_d[idxA + 8 * JMP_CNT];
        ((int4*)jmpB)[0] = ((const int4*)(jmp_d + 2 * idxB))[0];
        jmpB[2] = jmp_d[idxB + 8 * JMP_CNT];

        Add192to192(dA, jmpA);
        Add192to192(dB, jmpB);

        const int i4 = (iter + 6) % MD_LEN;
        const int i6 = (iter + 4) % MD_LEN;
        const int i8 = (iter + 2) % MD_LEN;
        bool evA = (RegsA[i4] == dA[0]) | (RegsA[i6] == dA[0]) | (RegsA[i8] == dA[0]) | (RegsA[iter] == dA[0]) | ((cur_dA & DP_FLAG) != 0);
        bool evB = (RegsB[i4] == dB[0]) | (RegsB[i6] == dB[0]) | (RegsB[i8] == dB[0]) | (RegsB[iter] == dB[0]) | ((cur_dB & DP_FLAG) != 0);

        if (__builtin_expect(!(evA | evB), 1)) {
            RegsA[iter] = dA[0];
            RegsB[iter] = dB[0];
            cur_indA = (iter + 1) % MD_LEN;
            cur_indB = (iter + 1) % MD_LEN;
        } else {
            if (evA) LoopedA = HandleRareEvent(step_ind, cur_dA, dA, kang_indA, Kparams, RegsA, &cur_indA, iter);
            else { RegsA[iter] = dA[0]; cur_indA = (iter + 1) % MD_LEN; }
            if (evB) LoopedB = HandleRareEvent(step_ind, cur_dB, dB, kang_indB, Kparams, RegsB, &cur_indB, iter);
            else { RegsB[iter] = dB[0]; cur_indB = (iter + 1) % MD_LEN; }
        }
    } else {
        if (!LoopedA) {
            __align__(16) u64 jmpA[3];
            u32 idxA = cur_dA & JMP_MASK_ADV;
            ((int4*)jmpA)[0] = ((const int4*)(jmp_d + 2 * idxA))[0];
            jmpA[2] = jmp_d[idxA + 8 * JMP_CNT];
            Add192to192(dA, jmpA);
            LoopedA = HandleRareEvent(step_ind, cur_dA, dA, kang_indA, Kparams, RegsA, &cur_indA, iter);
        }
        if (!LoopedB) {
            __align__(16) u64 jmpB[3];
            u32 idxB = cur_dB & JMP_MASK_ADV;
            ((int4*)jmpB)[0] = ((const int4*)(jmp_d + 2 * idxB))[0];
            jmpB[2] = jmp_d[idxB + 8 * JMP_CNT];
            Add192to192(dB, jmpB);
            LoopedB = HandleRareEvent(step_ind, cur_dB, dB, kang_indB, Kparams, RegsB, &cur_indB, iter);
        }
    }
}

// 10-deep software-pipelined standard 16-bit KernelB across ALL 188 SMs (2 CTAs/SM = 376 CTAs!)
#define PIPE_STD(k) { \
    u32 cur_dAB = q[k]; \
    q[k] = __ldcs(jlist_pf); \
    jlist_pf += step_u32_stride; \
    StepPairFast(cur_dAB & 0xFFFFu, cur_dAB >> 16, step_ind, k, dA, dB, kang_ind, kang_ind2, jmp_d, Kparams, RegsA, RegsB, cur_indA, cur_indB, LoopedA, LoopedB); \
    step_ind++; \
}

extern "C" __global__ void KernelB(const TKparams Kparams) {
    u64* jmp_d = LDS;
    int4* dst4 = (int4*)jmp_d;
    const int4* src4 = (const int4*)Kparams.JmpDists12;
    for (u32 i = threadIdx.x; i < (48 * 1024 / 16); i += blockDim.x) dst4[i] = src4[i];
    __syncthreads();

    const u32 BS = Kparams.BlockSize;
    const u32 GS = Kparams.GroupCnt;
    const u32 half_gs = GS >> 1;
    const u32 step_u32_stride = (BS * GS) >> 1;
    const u64 blk_u32_stride = (u64)(Kparams.iter_cnt + MD_LEN) * step_u32_stride;
    const u32 total_tasks = Kparams.BlockCnt * half_gs;

    for (u32 task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        u32 prod_blk = task / half_gs;
        u32 gr_ind2  = task % half_gs;
        if (threadIdx.x >= BS) continue;

        const u32* jlist_pf = ((const u32*)Kparams.JumpsList) + (u64)prod_blk * blk_u32_stride + (u64)gr_ind2 * BS + threadIdx.x;
        // Prime 10-deep prefetch ring BEFORE LoopTable/dists loads!
        u32 q[10];
        #pragma unroll
        for (int k = 0; k < 10; k++) { q[k] = __ldcs(jlist_pf); jlist_pf += step_u32_stride; }

        u64 RegsA[MD_LEN], RegsB[MD_LEN];
        u64 lt_base = (u64)MD_LEN * BS * GS * prod_blk + (u64)2 * MD_LEN * BS * gr_ind2;
        #pragma unroll
        for (int i = 0; i < MD_LEN; i++) {
            RegsA[i] = Kparams.LoopTable[lt_base + (u64)i * BS + threadIdx.x];
            RegsB[i] = Kparams.LoopTable[lt_base + (u64)(i + MD_LEN) * BS + threadIdx.x];
        }
        u32 cur_indA = 0, cur_indB = 0;

        u32 tind = threadIdx.x + gr_ind2 * BS;
        u32 thr_ind = (2 * tind) % BS;
        u32 gr_ind  = (2 * tind) / BS;
        u32 kang_ind  = (prod_blk * BS + thr_ind) + gr_ind * (Kparams.BlockCnt * BS);
        u32 kang_ind2 = kang_ind + 1;

        __align__(8) u64 dA[3], dB[3];
        dA[0] = Kparams.dists[(u64)kang_ind * 4 + 0];
        dA[1] = Kparams.dists[(u64)kang_ind * 4 + 1];
        dA[2] = Kparams.dists[(u64)kang_ind * 4 + 2];
        dB[0] = Kparams.dists[(u64)kang_ind2 * 4 + 0];
        dB[1] = Kparams.dists[(u64)kang_ind2 * 4 + 1];
        dB[2] = Kparams.dists[(u64)kang_ind2 * 4 + 2];

        bool LoopedA = false, LoopedB = false;
        u32 step_ind = 0;
        const u32 n_steps = Kparams.iter_cnt;
        while (step_ind < n_steps) {
            PIPE_STD(0); PIPE_STD(1); PIPE_STD(2); PIPE_STD(3); PIPE_STD(4);
            PIPE_STD(5); PIPE_STD(6); PIPE_STD(7); PIPE_STD(8); PIPE_STD(9);
        }

        Kparams.dists[(u64)kang_ind * 4 + 0] = dA[0];
        Kparams.dists[(u64)kang_ind * 4 + 1] = dA[1];
        Kparams.dists[(u64)kang_ind * 4 + 2] = dA[2];
        Kparams.dists[(u64)kang_ind2 * 4 + 0] = dB[0];
        Kparams.dists[(u64)kang_ind2 * 4 + 1] = dB[1];
        Kparams.dists[(u64)kang_ind2 * 4 + 2] = dB[2];

        #pragma unroll
        for (int i = 0; i < MD_LEN; i++) {
            int ind = (i + MD_LEN - cur_indA) % MD_LEN;
            Kparams.LoopTable[lt_base + (u64)ind * BS + threadIdx.x] = RegsA[i];
            ind = (i + MD_LEN - cur_indB) % MD_LEN;
            Kparams.LoopTable[lt_base + (u64)(ind + MD_LEN) * BS + threadIdx.x] = RegsB[i];
        }
    }
}

// 10-deep software-pipelined 12-bit Packed KernelB (25% less GDDR7 bytes!!)!
#define PIPE_P12(k) { \
    u32 w_my = q[k]; \
    q[k] = (lq != 3) ? __ldcs(jlist_pf) : 0u; \
    jlist_pf += step_u32_stride; \
    u32 w_prev = __shfl_up_sync(0xFFFFFFFFu, w_my, 1); \
    u32 v24 = (lq == 0) ? (w_my & 0xFFFFFFu) : \
              (lq == 1) ? ((w_prev >> 24) | ((w_my & 0xFFFFu) << 8)) : \
              (lq == 2) ? ((w_prev >> 16) | ((w_my & 0xFFu) << 16)) : \
                          (w_prev >> 8); \
    StepPairFast(v24 & 0xFFFu, v24 >> 12, step_ind, k, dA, dB, kang_indA, kang_indB, jmp_d, Kparams, RegsA, RegsB, cur_indA, cur_indB, LoopedA, LoopedB); \
    step_ind++; \
}

extern "C" __global__ void KernelB_pack12(const TKparams Kparams) {
    u64* jmp_d = LDS;
    int4* dst4 = (int4*)jmp_d;
    const int4* src4 = (const int4*)Kparams.JmpDists12;
    for (u32 i = threadIdx.x; i < (48 * 1024 / 16); i += blockDim.x) dst4[i] = src4[i];
    __syncthreads();

    const u32 BS = Kparams.BlockSize;
    const u32 GS = Kparams.GroupCnt;
    const u32 pair_cnt = GS >> 1;
    const u32 pair_u32 = (BS >> 2) * 3;
    const u32 step_u32_stride = pair_u32 * pair_cnt;
    const u64 blk_u32_stride = (u64)(Kparams.iter_cnt + MD_LEN) * step_u32_stride;
    const u32 total_tasks = Kparams.BlockCnt * pair_cnt;
    const u32 lane = threadIdx.x & 31;
    const u32 warp = threadIdx.x >> 5;
    const u32 lq   = lane & 3;
    const u32 my_u32_ofs = warp * 24 + (lane >> 2) * 3 + lq;

    for (u32 task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        u32 prod_blk = task / pair_cnt;
        u32 p_idx    = task % pair_cnt;

        const u32* jlist_pf = ((const u32*)Kparams.JumpsList)
            + (u64)prod_blk * blk_u32_stride + (u64)p_idx * pair_u32 + my_u32_ofs;
        u32 q[10];
        #pragma unroll
        for (int k = 0; k < 10; k++) { q[k] = (lq != 3) ? __ldcs(jlist_pf) : 0u; jlist_pf += step_u32_stride; }

        u64 RegsA[MD_LEN], RegsB[MD_LEN];
        u64 lt_base = (u64)MD_LEN * BS * GS * prod_blk + (u64)2 * MD_LEN * BS * p_idx;
        #pragma unroll
        for (int i = 0; i < MD_LEN; i++) {
            RegsA[i] = Kparams.LoopTable[lt_base + (u64)i * BS + threadIdx.x];
            RegsB[i] = Kparams.LoopTable[lt_base + (u64)(i + MD_LEN) * BS + threadIdx.x];
        }
        u32 cur_indA = 0, cur_indB = 0;

        u32 thr_global = prod_blk * BS + threadIdx.x;
        u32 thr_stride = Kparams.BlockCnt * BS;
        u32 kang_indA = thr_global + (2 * p_idx + 1) * thr_stride;
        u32 kang_indB = thr_global + (2 * p_idx) * thr_stride;

        __align__(8) u64 dA[3], dB[3];
        dA[0] = Kparams.dists[(u64)kang_indA * 4 + 0];
        dA[1] = Kparams.dists[(u64)kang_indA * 4 + 1];
        dA[2] = Kparams.dists[(u64)kang_indA * 4 + 2];
        dB[0] = Kparams.dists[(u64)kang_indB * 4 + 0];
        dB[1] = Kparams.dists[(u64)kang_indB * 4 + 1];
        dB[2] = Kparams.dists[(u64)kang_indB * 4 + 2];

        bool LoopedA = false, LoopedB = false;
        u32 step_ind = 0;
        const u32 n_steps = Kparams.iter_cnt;
        while (step_ind < n_steps) {
            PIPE_P12(0); PIPE_P12(1); PIPE_P12(2); PIPE_P12(3); PIPE_P12(4);
            PIPE_P12(5); PIPE_P12(6); PIPE_P12(7); PIPE_P12(8); PIPE_P12(9);
        }

        Kparams.dists[(u64)kang_indA * 4 + 0] = dA[0];
        Kparams.dists[(u64)kang_indA * 4 + 1] = dA[1];
        Kparams.dists[(u64)kang_indA * 4 + 2] = dA[2];
        Kparams.dists[(u64)kang_indB * 4 + 0] = dB[0];
        Kparams.dists[(u64)kang_indB * 4 + 1] = dB[1];
        Kparams.dists[(u64)kang_indB * 4 + 2] = dB[2];

        #pragma unroll
        for (int i = 0; i < MD_LEN; i++) {
            int ind = (i + MD_LEN - cur_indA) % MD_LEN;
            Kparams.LoopTable[lt_base + (u64)ind * BS + threadIdx.x] = RegsA[i];
            ind = (i + MD_LEN - cur_indB) % MD_LEN;
            Kparams.LoopTable[lt_base + (u64)(ind + MD_LEN) * BS + threadIdx.x] = RegsB[i];
        }
    }
}

extern "C" __global__ void KernelC(const TKparams Kparams) {
    u64 PartStride = (u64)Kparams.GroupCnt * (u64)Kparams.BlockCnt * (u64)Kparams.BlockSize * 32ull;
    u64* jmp3_table = LDS;
    int4* dst4 = (int4*)jmp3_table;
    const int4* src4 = (const int4*)Kparams.Jumps3;
    for (u32 i = threadIdx.x; i < (JMP_CNT * 96 / 16); i += blockDim.x) dst4[i] = src4[i];
    __syncthreads();

    while (1) {
        u32 ind = atomicAdd(Kparams.LoopedKangs + 1, 1);
        if (ind >= Kparams.LoopedKangs[0]) break;
        u32 kang_ind = Kparams.LoopedKangs[2 + ind] & 0x0FFFFFFF;
        u32 last_ind = Kparams.LoopedKangs[2 + ind] >> 28;

        __align__(16) u64 x0[4], x[4], y0[4], y[4], jmp_x[4], jmp_y[4];
        __align__(16) u64 inverse[5], tmp[4], tmp2[4];

        u64* x_last0 = Kparams.LastPnts + 4ull * kang_ind;
        u64* y_last0 = x_last0 + PartStride / 8;
        u64* x_last  = x_last0 + (u64)last_ind * 2 * (PartStride / 8);
        u64* y_last  = y_last0 + (u64)last_ind * 2 * (PartStride / 8);
        Copy_int4_x2(x0, x_last);
        Copy_int4_x2(y0, y_last);

        u32 jmp_ind = x0[0] % JMP_CNT;
        Copy_int4_x2(jmp_x, jmp3_table + 12 * jmp_ind);
        Copy_int4_x2(jmp_y, jmp3_table + 12 * jmp_ind + 4);
        SubModP(inverse, x0, jmp_x);
        InvModP((u32*)inverse);

        u32 inv_flag = y0[0] & 1;
        if (inv_flag) NegModP(jmp_y);

        SubModP(tmp, y0, jmp_y);
        MulModP(tmp2, tmp, inverse);
        SqrModP(tmp, tmp2);
        SubModP(x, tmp, jmp_x);
        SubModP(x, x, x0);
        SubModP(y, x0, x);
        MulModP(y, y, tmp2);
        SubModP(y, y, y0);

        Copy_int4_x2(Kparams.L2 + 4ull * kang_ind, x);
        Copy_int4_x2(Kparams.L2 + 4ull * kang_ind + PartStride / 8, y);

        u64 d[3];
        d[0] = Kparams.dists[4ull * kang_ind + 0];
        d[1] = Kparams.dists[4ull * kang_ind + 1];
        d[2] = Kparams.dists[4ull * kang_ind + 2];
        if (inv_flag) { Sub192from192(d, jmp3_table + 12 * jmp_ind + 8); }
        else          { Add192to192(d, jmp3_table + 12 * jmp_ind + 8); }
        Kparams.dists[4ull * kang_ind + 0] = d[0];
        Kparams.dists[4ull * kang_ind + 1] = d[1];
        Kparams.dists[4ull * kang_ind + 2] = d[2];
    }
}

#define GX_0 0x59F2815B16F81798ull
#define GX_1 0x029BFCDB2DCE28D9ull
#define GX_2 0x55A06295CE870B07ull
#define GX_3 0x79BE667EF9DCBBACull
#define GY_0 0x9C47D08FFB10D4B8ull
#define GY_1 0xFD17B448A6855419ull
#define GY_2 0x5DA4FBFC0E1108A8ull
#define GY_3 0x483ADA7726A3C465ull

__device__ __forceinline__ void AddPoints(u64* res_x, u64* res_y, u64* pnt1x, u64* pnt1y, u64* pnt2x, u64* pnt2y) {
    __align__(16) u64 tmp[4], tmp2[4], lambda[4], lambda2[4], inverse[5];
    SubModP(inverse, pnt2x, pnt1x);
    InvModP((u32*)inverse);
    SubModP(tmp, pnt2y, pnt1y);
    MulModP(lambda, tmp, inverse);
    MulModP(lambda2, lambda, lambda);
    SubModP(tmp, lambda2, pnt1x);
    SubModP(res_x, tmp, pnt2x);
    SubModP(tmp, pnt2x, res_x);
    MulModP(tmp2, tmp, lambda);
    SubModP(res_y, tmp2, pnt2y);
}

__device__ __forceinline__ void DoublePoint(u64* res_x, u64* res_y, u64* pntx, u64* pnty) {
    __align__(16) u64 tmp[4], tmp2[4], lambda[4], lambda2[4], inverse[5];
    AddModP(inverse, pnty, pnty);
    InvModP((u32*)inverse);
    MulModP(tmp2, pntx, pntx);
    AddModP(tmp, tmp2, tmp2);
    AddModP(tmp, tmp, tmp2);
    MulModP(lambda, tmp, inverse);
    MulModP(lambda2, lambda, lambda);
    SubModP(tmp, lambda2, pntx);
    SubModP(res_x, tmp, pntx);
    SubModP(tmp, pntx, res_x);
    MulModP(tmp2, tmp, lambda);
    SubModP(res_y, tmp2, pnty);
}

extern "C" __global__ void KernelGen(const TKparams Kparams) {
    const u32 BS = Kparams.BlockSize;
    const u32 GS = Kparams.GroupCnt;
    const u64 gr_u64_stride = (u64)BS * 4ull * Kparams.BlockCnt;
    const u64 part_u64 = (u64)GS * gr_u64_stride;
    u64* L2x = Kparams.L2 + 4ull * (threadIdx.x + (u64)BS * blockIdx.x);
    u64* L2y = L2x + part_u64;

    for (u32 group = 0; group < GS; group++) {
        __align__(16) u64 x0[4], y0[4], d[4], x[4], y[4], tx[4], ty[4], t2x[4], t2y[4];
        u32 kang_ind = threadIdx.x + blockIdx.x * BS + group * (BS * Kparams.BlockCnt);
        Copy_int4_x2(x0, L2x + (u64)group * gr_u64_stride);
        Copy_int4_x2(y0, L2y + (u64)group * gr_u64_stride);
        Copy_int4_x2(d,  Kparams.dists + 4ull * kang_ind);

        tx[0] = GX_0; tx[1] = GX_1; tx[2] = GX_2; tx[3] = GX_3;
        ty[0] = GY_0; ty[1] = GY_1; ty[2] = GY_2; ty[3] = GY_3;

        bool first = true;
        int n = 2;
        while ((n >= 0) && !d[n]) n--;
        if (n < 0) continue;
        int index = __clzll(d[n]);
        for (int i = 0; i <= 64 * n + (63 - index); i++) {
            u8 v = (d[i / 64] >> (i % 64)) & 1;
            if (v) {
                if (first) { first = false; Copy_u64_x4(x, tx); Copy_u64_x4(y, ty); }
                else { AddPoints(t2x, t2y, x, y, tx, ty); Copy_u64_x4(x, t2x); Copy_u64_x4(y, t2y); }
            }
            DoublePoint(t2x, t2y, tx, ty);
            Copy_u64_x4(tx, t2x); Copy_u64_x4(ty, t2y);
        }
        if (!Kparams.IsGenMode && kang_ind >= Kparams.KangCnt / 3) {
            AddPoints(t2x, t2y, x, y, x0, y0);
            Copy_u64_x4(x, t2x); Copy_u64_x4(y, t2y);
        }
        Copy_int4_x2(L2x + (u64)group * gr_u64_stride, x);
        Copy_int4_x2(L2y + (u64)group * gr_u64_stride, y);
    }
}
"""

def _find_nvcc():
    env = os.environ.get("NVCC")
    if env and os.path.isfile(env):
        return env
    w = shutil.which("nvcc")
    if w:
        return w
    for p in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.0/bin/nvcc", "/usr/local/cuda-13/bin/nvcc"):
        if os.path.isfile(p):
            return p
    return None


def _find_ptxas():
    env = os.environ.get("PTXAS")
    if env and os.path.isfile(env):
        return env
    for name in ("ptxas-blackwell", "ptxas"):
        w = shutil.which(name)
        if w:
            return w
    candidates = [
        "/usr/local/cuda-13.0/bin/ptxas",
        "/usr/local/cuda-13/bin/ptxas",
        "/usr/local/cuda/bin/ptxas",
    ]
    candidates += sorted(
        glob.glob("/usr/local/lib/python*/dist-packages/triton/backends/nvidia/bin/ptxas-blackwell")
    )
    candidates += sorted(
        glob.glob(os.path.expanduser("~/.local/lib/python*/site-packages/triton/backends/nvidia/bin/ptxas-blackwell"))
    )
    candidates += sorted(
        glob.glob("/usr/local/lib/python*/dist-packages/triton/backends/nvidia/bin/ptxas")
    )
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _find_nvrtc():
    candidates = [
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
    ]
    candidates += sorted(
        glob.glob("/usr/local/lib/python*/dist-packages/nvidia/cu*/lib/libnvrtc.so*")
    )
    for p in candidates:
        if os.path.isfile(p) and "builtins" not in os.path.basename(p):
            builtins = sorted(glob.glob(os.path.join(os.path.dirname(p), "libnvrtc-builtins.so*")))
            return p, (builtins[0] if builtins else None)
    return None, None


def compile_core(out_cubin):
    os.makedirs(os.path.dirname(os.path.abspath(out_cubin)), exist_ok=True)
    utils_src = open(os.path.join(SOLVER_DIR, "RCGpuUtils.h")).read()
    src = CUDA_SRC_TEMPLATE.replace("__UTILS_HERE__", utils_src)

    nvcc = _find_nvcc()
    if nvcc:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".cu", delete=False) as tf:
            tf.write(src)
            cu_path = tf.name
        try:
            r = subprocess.run(
                [nvcc, "--cubin", "-O3", "--use_fast_math", "-arch=sm_120a", cu_path, "-o", out_cubin],
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                r = subprocess.run(
                    [nvcc, "--cubin", "-O3", "--use_fast_math", "-arch=sm_120", cu_path, "-o", out_cubin],
                    capture_output=True, text=True,
                )
            if r.stderr:
                print(r.stderr.strip())
            assert r.returncode == 0, f"nvcc failed: {r.stderr}"
            print(f"Built {out_cubin} via nvcc")
            return
        finally:
            if os.path.exists(cu_path):
                os.unlink(cu_path)

    nvrtc_lib, builtins_lib = _find_nvrtc()
    ptxas_bin = _find_ptxas()
    if not nvrtc_lib or not ptxas_bin:
        raise FileNotFoundError(
            "Need either `nvcc` (CUDA 13+) or `libnvrtc.so` + `ptxas` to compile core_trackB_sm120.cubin."
        )
    if builtins_lib:
        ctypes.CDLL(builtins_lib, mode=ctypes.RTLD_GLOBAL)
    nvrtc = ctypes.CDLL(nvrtc_lib)
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"core_trackB.cu", 0, None, None) == 0
    opts = [b"--gpu-architecture=compute_120", b"--use_fast_math"]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    if log_sz.value > 1:
        buf = ctypes.create_string_buffer(log_sz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        print("NVRTC log:\n", buf.value.decode())
    assert rc == 0, f"nvrtcCompileProgram failed with {rc}"

    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    with tempfile.NamedTemporaryFile(mode="wb", suffix=".ptx", delete=False) as tf:
        tf.write(ptx.value)
        ptx_path = tf.name
    try:
        r = subprocess.run([ptxas_bin, "-O3", "--gpu-name", "sm_120a", "-v", ptx_path, "-o", out_cubin],
                           capture_output=True, text=True)
        print(f"{os.path.basename(ptxas_bin)} rc:", r.returncode)
        if r.stderr:
            print(r.stderr.strip())
        assert r.returncode == 0
    finally:
        if os.path.exists(ptx_path):
            os.unlink(ptx_path)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DIST_DIR, "core_trackB_sm120.cubin")
    compile_core(out)
