// Unified Track B Iso-Clock Full-Stack Benchmark & EC Verifier (GPU 5 @ 1672 MHz)
// Supports:
//   - Arbitrary (BS, GS, STEP_CNT, c_slots)
//   - Single-stream monolithic KernelA OR 2-stream (KernelA Producer + dedicated KernelInv)
//   - Standard 16-bit KernelB (from ka_cubin or core_cubin on up to 376 blocks) & 12-bit packed KernelB_pack12
//   - Zero redundant host syncs, async memsets, persisting L2 window, full 4096+ kangaroo EC verification!
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include "cuda_runtime.h"
#include "cuda.h"
#include "defs.h"
#include "Ec.h"
#include "GpuKang.h"
#include "utils.h"
#include "nvml_telemetry.h"

static void checkCu(CUresult r, const char* msg) {
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr; cuGetErrorString(r, &s);
        fprintf(stderr, "CU err %s: %d (%s)\n", msg, (int)r, s ? s : "?"); exit(1);
    }
}
static void checkCuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA err %s: %s\n", msg, cudaGetErrorString(e)); exit(1);
    }
}

Ec ec;

int main(int argc, char** argv) {
    if (argc < 10) {
        fprintf(stderr, "Usage: %s <ka_cubin> <inv_cubin|NONE> <core_cubin> <BS> <GS> <inv_SM> <BS_inv> <n_iters> <do_verify> [step_cnt=1000] [kb_mode=1] [c_slots=-1] [kb_blocks=-1] [inv_lds=0]\n", argv[0]);
        return 1;
    }
    const char* ka_cubin   = argv[1];
    const char* inv_cubin  = argv[2];
    const char* core_cubin = argv[3];
    int block_size = atoi(argv[4]);
    int group_size = atoi(argv[5]);
    int sm_inv_cnt = atoi(argv[6]);
    int bs_inv     = atoi(argv[7]);
    int n_iters    = atoi(argv[8]);
    int do_verify  = atoi(argv[9]);
    int step_cnt   = (argc > 10) ? atoi(argv[10]) : STEP_CNT;
    const char* kb_arg = (argc > 11) ? argv[11] : "1";
    int kb_mode    = (kb_arg[0] >= '0' && kb_arg[0] <= '2' && kb_arg[1] == '\0') ? atoi(kb_arg) : 3;
    int c_slots    = (argc > 12) ? atoi(argv[12]) : -1;    // -1 => GS (standard 96B/k); e.g. GS-4 for Compact-C
    int kb_blocks  = (argc > 13) ? atoi(argv[13]) : -1;    // -1 => auto (2*mpCnt for core, prod_cnt for ka_cubin)
    int inv_lds    = (argc > 14) ? atoi(argv[14]) : 0;     // dynamic shared mem for KernelInv
    int persist_mb = (argc > 15) ? atoi(argv[15]) : -1;    // -1 => max (80 MB), 0 => disable persisting L2
    int persist_skip_gr = (argc > 16) ? atoi(argv[16]) : 0; // skip first N groups (e.g. 12 SaveRegs X slots!)
    int stop_pct   = (argc > 17) ? atoi(argv[17]) : 50;    // StopThr % of prod warps (e.g. 92 for Smart Shutdown!)
    int max_warps  = (argc > 18) ? atoi(argv[18]) : 4096;  // 2048 (0xA4400) or 4096 (0x128400)
    if (c_slots < 0) c_slots = group_size;

    bool two_stream = (strcmp(inv_cubin, "NONE") != 0);
    int range = 76, dp = 18;

    InitEc();
    checkCuda(cudaSetDevice(0), "setDevice");
    cudaDeviceProp prop;
    checkCuda(cudaGetDeviceProperties(&prop, 0), "props");
    int mpCnt = prop.multiProcessorCount;

    CUmodule modCore = nullptr, modKA = nullptr, modInv = nullptr, modKB = nullptr;
    CUfunction fnGen = nullptr, fnKA = nullptr, fnInv = nullptr, fnKB = nullptr, fnKC = nullptr;
    checkCu(cuModuleLoad(&modCore, core_cubin), "load core");
    checkCu(cuModuleGetFunction(&fnGen, modCore, "KernelGen"), "KernelGen");
    checkCu(cuModuleGetFunction(&fnKC,  modCore, "KernelC"),   "KernelC");

    checkCu(cuModuleLoad(&modKA, ka_cubin), "load ka");
    checkCu(cuModuleGetFunction(&fnKA, modKA, "KernelA"), "KernelA");

    if (kb_mode == 0) {
        checkCu(cuModuleGetFunction(&fnKB, modKA, "KernelB"), "ka KernelB");
    } else if (kb_mode == 1) {
        checkCu(cuModuleGetFunction(&fnKB, modCore, "KernelB"), "core KernelB");
    } else if (kb_mode == 2) {
        checkCu(cuModuleGetFunction(&fnKB, modCore, "KernelB_pack12"), "core KernelB_pack12");
    } else if (kb_mode == 3) {
        checkCu(cuModuleLoad(&modKB, kb_arg), "load external KernelB");
        checkCu(cuModuleGetFunction(&fnKB, modKB, "KernelB"), "ext KernelB");
    } else {
        fprintf(stderr, "Unknown kb_mode %d\n", kb_mode); return 1;
    }

    if (two_stream) {
        checkCu(cuModuleLoad(&modInv, inv_cubin), "load inv");
        checkCu(cuModuleGetFunction(&fnInv, modInv, "KernelInv"), "KernelInv");
    }

    // Deterministic jump tables (exact same seed as bench_ab.cpp!)
    SetRndSeed(0x123456789ABCDEF0ull);
    EcJMP EcJumps1[JMP_CNT], EcJumps2[JMP_CNT], EcJumps3[JMP_CNT];
    EcInt minjump; minjump.Set(1); minjump.ShiftLeft(range / 2 + 3);
    for (int i = 0; i < JMP_CNT; i++) {
        EcJumps1[i].dist.RndMax(minjump); EcJumps1[i].dist.data[0] &= ~1ull; EcJumps1[i].p = ec.MultiplyG(EcJumps1[i].dist);
        EcJumps2[i].dist.RndMax(minjump); EcJumps2[i].dist.data[0] &= ~1ull; EcJumps2[i].p = ec.MultiplyG(EcJumps2[i].dist);
        EcJumps3[i].dist.RndMax(minjump); EcJumps3[i].dist.data[0] &= ~1ull; EcJumps3[i].p = ec.MultiplyG(EcJumps3[i].dist);
    }

    EcInt privKey; privKey.SetHexStr("5A3C91F2B4E80D1763");
    EcPoint PntWild = ec.MultiplyG(privKey); PntWild.y.NegModP();

    TKparams Kparams{};
    Kparams.BlockCnt = mpCnt - sm_inv_cnt;
    Kparams.BlockSize = block_size;
    Kparams.GroupCnt = group_size;
    u32 KangCnt = (u32)block_size * (u32)group_size * Kparams.BlockCnt;
    Kparams.KangCnt = KangCnt;
    Kparams.DP = dp;
    Kparams.KernelA_LDS_Size = 98 * 1024;
    Kparams.KernelB_LDS_Size = 48 * 1024;
    Kparams.KernelC_LDS_Size = 96 * JMP_CNT;
    Kparams.IsGenMode = false;
    Kparams.dp_mask = (u32)((1ull << dp) - 1);
    Kparams.iter_cnt = step_cnt;
    Kparams.StopThr = (int)((stop_pct / 100.0) * (Kparams.BlockCnt * (block_size / 32)));

    // Inv_Header sized for MAX_WARPS (2048 -> 0xA4400 = 0.66 MB, 4096 -> 0x128400 = 1.16 MB)
    u64 Inv_Header = (max_warps == 2048) ? 0xA4400ull : 0x128400ull;
    u64 GrStrideBytes = (u64)Kparams.BlockCnt * (u64)block_size * 32ull;
    u64 PartStrideBytes = (u64)group_size * GrStrideBytes;
    u64 CBytes = (u64)c_slots * GrStrideBytes;
    u64 InvOffsetBytes = 2ull * PartStrideBytes + CBytes;
    u64 L2size = InvOffsetBytes + Inv_Header;

    printf("TrackB [%s | inv=%s] BS=%d GS=%d cSlots=%d invSM=%d(BS_inv=%d) prodSM=%d steps=%d kbMode=%d | Kangs=%u (L2=%.2f MB)\n",
           ka_cubin, two_stream ? inv_cubin : "mono", block_size, group_size, c_slots,
           sm_inv_cnt, bs_inv, Kparams.BlockCnt, step_cnt, kb_mode, KangCnt, L2size / (1024.0 * 1024.0));

    checkCuda(cudaMalloc(&Kparams.L2, L2size), "L2");
    Kparams.Reserved2 = (u64*)(((u8*)Kparams.L2) + InvOffsetBytes); // Exact InvBase pointer for KernelInv/KernelA!

    cudaStream_t streamA, streamInv;
    int lo_prio = 0, hi_prio = 0;
    checkCuda(cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio), "prio");
    checkCuda(cudaStreamCreateWithPriority(&streamA, cudaStreamNonBlocking, lo_prio), "streamA");
    checkCuda(cudaStreamCreateWithPriority(&streamInv, cudaStreamNonBlocking, hi_prio), "streamInv");

    u64 skip_bytes = (u64)persist_skip_gr * GrStrideBytes;
    if (skip_bytes >= L2size) skip_bytes = 0;
    u64 avail_l2 = L2size - skip_bytes;
    u64 psize = (persist_mb >= 0)
        ? std::min<u64>((u64)persist_mb * 1024ull * 1024ull, std::min<u64>(avail_l2, prop.persistingL2CacheMaxSize))
        : std::min<u64>(avail_l2, prop.persistingL2CacheMaxSize);
    checkCuda(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, psize), "L2lim");
    if (psize > 0) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = ((u8*)Kparams.L2) + skip_bytes;
        attr.accessPolicyWindow.num_bytes = psize;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        checkCuda(cudaStreamSetAttribute(streamA, cudaStreamAttributeAccessPolicyWindow, &attr), "L2attrA");
    } else {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        checkCuda(cudaStreamSetAttribute(streamA, cudaStreamAttributeAccessPolicyWindow, &attr), "L2attrA0");
    }
    if (two_stream && psize > 0) {
        cudaStreamAttrValue attrInv{};
        attrInv.accessPolicyWindow.base_ptr = Kparams.Reserved2;
        attrInv.accessPolicyWindow.num_bytes = std::min<u64>(Inv_Header, psize);
        attrInv.accessPolicyWindow.hitRatio = 1.0f;
        attrInv.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attrInv.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        checkCuda(cudaStreamSetAttribute(streamInv, cudaStreamAttributeAccessPolicyWindow, &attrInv), "L2attrInv");
    }

    checkCuda(cudaMalloc(&Kparams.DPs_out, MAX_DP_CNT * GPU_DP_SIZE + 16), "DPs_out");
    checkCuda(cudaMalloc(&Kparams.Jumps1, JMP_CNT * 96), "J1");
    checkCuda(cudaMalloc(&Kparams.Jumps2, JMP_CNT * 96), "J2");
    checkCuda(cudaMalloc(&Kparams.Jumps3, JMP_CNT * 96), "J3");
    u64 jlist_bytes = (kb_mode == 2)
        ? ((u64)Kparams.BlockCnt * (step_cnt + MD_LEN) * (group_size / 2) * (block_size / 4) * 3ull * 4ull)
        : (2ull * KangCnt * (step_cnt + MD_LEN));
    checkCuda(cudaMalloc(&Kparams.JumpsList, jlist_bytes), "JList");
    checkCuda(cudaMalloc(&Kparams.DPTable, (u64)KangCnt * (16 * DPTABLE_MAX_CNT + 4)), "DPTable");
    checkCuda(cudaMalloc(&Kparams.L1S2, (u64)mpCnt * block_size * 8), "L1S2");
    checkCuda(cudaMalloc(&Kparams.LastPnts, (u64)KangCnt * MD_LEN * 64), "LastPnts");
    checkCuda(cudaMalloc(&Kparams.LoopTable, (u64)KangCnt * MD_LEN * 8), "LoopTable");
    checkCuda(cudaMalloc(&Kparams.dbg_buf, 1024), "dbg");
    checkCuda(cudaMalloc(&Kparams.LoopedKangs, sizeof(u32) * KangCnt + 8), "Looped");
    checkCuda(cudaMalloc(&Kparams.dists, 32ull * KangCnt), "dists");
    checkCuda(cudaMalloc(&Kparams.Jumps12, JMP_CNT * 32 * 2 * 3), "J12");
    checkCuda(cudaMalloc(&Kparams.JmpDists12, JMP_CNT * 96), "JD12");

    // Upload Jumps12
    std::vector<u32> pJ12(JMP_CNT * 32 * 2 * 3 / 4, 0);
    int part_ofs = 4 * JMP_CNT;
    for (int i = 0; i < JMP_CNT; i++) {
        memcpy(&pJ12[i*4], EcJumps1[i].p.x.data, 16);
        memcpy(&pJ12[i*4 + part_ofs], EcJumps1[i].p.x.data + 2, 16);
        memcpy(&pJ12[i*4 + 2*part_ofs], EcJumps1[i].p.y.data, 16);
        memcpy(&pJ12[i*4 + 3*part_ofs], EcJumps1[i].p.y.data + 2, 16);
        EcInt ng = EcJumps1[i].p.y; ng.NegModP();
        memcpy(&pJ12[i*4 + 4*part_ofs], ng.data, 16);
        memcpy(&pJ12[i*4 + 5*part_ofs], ng.data + 2, 16);
        int b = 48 * 1024 / 4;
        memcpy(&pJ12[b + i*4], EcJumps2[i].p.x.data, 16);
        memcpy(&pJ12[b + i*4 + part_ofs], EcJumps2[i].p.x.data + 2, 16);
        memcpy(&pJ12[b + i*4 + 2*part_ofs], EcJumps2[i].p.y.data, 16);
        memcpy(&pJ12[b + i*4 + 3*part_ofs], EcJumps2[i].p.y.data + 2, 16);
        ng = EcJumps2[i].p.y; ng.NegModP();
        memcpy(&pJ12[b + i*4 + 4*part_ofs], ng.data, 16);
        memcpy(&pJ12[b + i*4 + 5*part_ofs], ng.data + 2, 16);
    }
    checkCuda(cudaMemcpy(Kparams.Jumps12, pJ12.data(), pJ12.size()*4, cudaMemcpyHostToDevice), "cp J12");

    // Upload JmpDists12
    EcInt val193b; val193b.SetHexStr("1000000000000000000000000000000000000000000000000");
    std::vector<u32> jd12(JMP_CNT * 96 / 4, 0);
    for (int i = 0; i < JMP_CNT; i++) {
        memcpy(&jd12[i*4], EcJumps1[i].dist.data, 16);
        memcpy(&jd12[i*2 + 32*1024/4], EcJumps1[i].dist.data + 2, 8);
        EcInt neg = val193b; neg.Sub(EcJumps1[i].dist);
        memcpy(&jd12[i*4 + 8*1024/4], neg.data, 16);
        memcpy(&jd12[i*2 + 36*1024/4], neg.data + 2, 8);
        memcpy(&jd12[i*4 + 16*1024/4], EcJumps2[i].dist.data, 16);
        memcpy(&jd12[i*2 + 40*1024/4], EcJumps2[i].dist.data + 2, 8);
        neg = val193b; neg.Sub(EcJumps2[i].dist);
        memcpy(&jd12[i*4 + 24*1024/4], neg.data, 16);
        memcpy(&jd12[i*2 + 44*1024/4], neg.data + 2, 8);
    }
    checkCuda(cudaMemcpy(Kparams.JmpDists12, jd12.data(), jd12.size()*4, cudaMemcpyHostToDevice), "cp JD12");

    std::vector<u64> jbuf(JMP_CNT * 12);
    for (int i = 0; i < JMP_CNT; i++) {
        memcpy(&jbuf[i*12], EcJumps1[i].p.x.data, 32); memcpy(&jbuf[i*12+4], EcJumps1[i].p.y.data, 32); memcpy(&jbuf[i*12+8], EcJumps1[i].dist.data, 32);
    }
    checkCuda(cudaMemcpy(Kparams.Jumps1, jbuf.data(), JMP_CNT * 96, cudaMemcpyHostToDevice), "cp J1");
    for (int i = 0; i < JMP_CNT; i++) {
        memcpy(&jbuf[i*12], EcJumps2[i].p.x.data, 32); memcpy(&jbuf[i*12+4], EcJumps2[i].p.y.data, 32); memcpy(&jbuf[i*12+8], EcJumps2[i].dist.data, 32);
    }
    checkCuda(cudaMemcpy(Kparams.Jumps2, jbuf.data(), JMP_CNT * 96, cudaMemcpyHostToDevice), "cp J2");
    for (int i = 0; i < JMP_CNT; i++) {
        memcpy(&jbuf[i*12], EcJumps3[i].p.x.data, 32); memcpy(&jbuf[i*12+4], EcJumps3[i].p.y.data, 32); memcpy(&jbuf[i*12+8], EcJumps3[i].dist.data, 32);
    }
    checkCuda(cudaMemcpy(Kparams.Jumps3, jbuf.data(), JMP_CNT * 96, cudaMemcpyHostToDevice), "cp J3");

    checkCu(cuFuncSetAttribute(fnKA, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, Kparams.KernelA_LDS_Size), "attr A");
    checkCu(cuFuncSetAttribute(fnKB, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, Kparams.KernelB_LDS_Size), "attr B");
    checkCu(cuFuncSetAttribute(fnKC, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, Kparams.KernelC_LDS_Size), "attr C");
    if (two_stream && inv_lds > 0) {
        checkCu(cuFuncSetAttribute(fnInv, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, inv_lds), "attr Inv");
    }

    // Initialize kangaroos (exact same deterministic RNG as bench_ab.cpp!)
    EcInt WildRange, x32; x32.Set(1); x32.ShiftLeft(range - 5); WildRange.Set(0);
    for (int i = 0; i < 34; i++) WildRange.Add(x32);
    u8 buf_PntWild[64]; PntWild.SaveToBuffer64(buf_PntWild);
    std::vector<u8> gpu_xy(64ull * KangCnt, 0);
    std::vector<u8> gpu_d(32ull * KangCnt, 0);
    for (u32 i = 0; i < KangCnt; i++) {
        EcInt d;
        if (i < KangCnt / 3) d.RndMax(x32);
        else { d.RndMax(WildRange); d.data[0] &= ~1ull; }
        if (i >= KangCnt / 3) {
            memcpy(&gpu_xy[32ull*i], buf_PntWild, 32);
            memcpy(&gpu_xy[32ull*i + 32ull*KangCnt], buf_PntWild + 32, 32);
        }
        memcpy(&gpu_d[32ull*i], d.data, 24);
    }
    checkCuda(cudaMemcpy(Kparams.L2, gpu_xy.data(), 64ull * KangCnt, cudaMemcpyHostToDevice), "init L2");
    checkCuda(cudaMemcpy(Kparams.dists, gpu_d.data(), 32ull * KangCnt, cudaMemcpyHostToDevice), "init dists");
    void* gargs[] = { &Kparams };
    checkCu(cuLaunchKernel(fnGen, Kparams.BlockCnt,1,1, block_size,1,1, 0, nullptr, gargs, nullptr), "Gen");
    checkCuda(cudaMemset(Kparams.L1S2, 0, (u64)mpCnt * block_size * 8), "z L1S2");
    checkCuda(cudaMemset(Kparams.dbg_buf, 0, 1024), "z dbg");
    checkCuda(cudaMemset(Kparams.LoopTable, 0, (u64)KangCnt * MD_LEN * 8), "z LT");
    checkCuda(cudaDeviceSynchronize(), "sync init");

    cudaEvent_t eMem0, eA0, eInvDone, eA1, eB1, eC1;
    cudaEventCreate(&eMem0); cudaEventCreate(&eA0); cudaEventCreate(&eInvDone);
    cudaEventCreate(&eA1); cudaEventCreate(&eB1); cudaEventCreate(&eC1);

    int kb_grid = (kb_blocks > 0) ? kb_blocks : (kb_blocks == 0 ? (int)Kparams.BlockCnt : (kb_mode == 0 ? (int)Kparams.BlockCnt : mpCnt * 2));
    int kc_grid = std::min(mpCnt, (int)Kparams.BlockCnt);

    NvmlTelemetry nvml;
    nvml.init(prop);

    int warmup_ms = 500;
    if (const char* env_w = getenv("BENCH_WARMUP_MS")) warmup_ms = atoi(env_w);

    auto run_one_iter = [&](float& msA, float& msB, float& msC, float& msABC, float& msE2E) {
        checkCuda(cudaEventRecord(eMem0, streamA), "eMem0");
        checkCuda(cudaMemsetAsync(Kparams.DPs_out, 0, 4, streamA), "z dp");
        checkCuda(cudaMemsetAsync(Kparams.DPTable, 0, (u64)KangCnt * 4, streamA), "z dpt");
        checkCuda(cudaMemsetAsync(Kparams.LoopedKangs, 0, 8, streamA), "z loop");
        checkCuda(cudaMemsetAsync(Kparams.Reserved2, 0, Inv_Header, streamA), "z inv");
        checkCuda(cudaEventRecord(eA0, streamA), "eA0");

        if (two_stream) {
            checkCuda(cudaStreamWaitEvent(streamInv, eA0, 0), "wait eA0");
            // Launch Inverter SMs first on high-priority stream so they are immediately ready for Producers!
            checkCu(cuLaunchKernel(fnInv, sm_inv_cnt,1,1, bs_inv,1,1, inv_lds, (CUstream)streamInv, gargs, nullptr), "launch Inv");
            checkCuda(cudaEventRecord(eInvDone, streamInv), "eInvDone");
            checkCu(cuLaunchKernel(fnKA, Kparams.BlockCnt,1,1, block_size,1,1, Kparams.KernelA_LDS_Size, (CUstream)streamA, gargs, nullptr), "launch A");
            checkCuda(cudaStreamWaitEvent(streamA, eInvDone, 0), "wait eInvDone");
        } else {
            checkCu(cuLaunchKernel(fnKA, Kparams.BlockCnt + sm_inv_cnt,1,1, block_size,1,1, Kparams.KernelA_LDS_Size, (CUstream)streamA, gargs, nullptr), "launch A mono");
        }
        checkCuda(cudaEventRecord(eA1, streamA), "eA1");

        checkCu(cuLaunchKernel(fnKB, kb_grid,1,1, block_size,1,1, Kparams.KernelB_LDS_Size, (CUstream)streamA, gargs, nullptr), "launch B");
        checkCuda(cudaEventRecord(eB1, streamA), "eB1");

        checkCu(cuLaunchKernel(fnKC, kc_grid,1,1, block_size,1,1, Kparams.KernelC_LDS_Size, (CUstream)streamA, gargs, nullptr), "launch C");
        checkCuda(cudaEventRecord(eC1, streamA), "eC1");
        checkCuda(cudaEventSynchronize(eC1), "sync eC1");

        cudaEventElapsedTime(&msA, eA0, eA1);
        cudaEventElapsedTime(&msB, eA1, eB1);
        cudaEventElapsedTime(&msC, eB1, eC1);
        cudaEventElapsedTime(&msABC, eA0, eC1);
        cudaEventElapsedTime(&msE2E, eMem0, eC1);
    };

    // Pre-timed warmup clearing RD3 #011 VRM ramp (175 us) and RD4 #013 PID undershoot (58-250 ms)
    int warm_iters = 0;
    double warm_elapsed_ms = 0.0;
    if (warmup_ms > 0) {
        auto w0 = std::chrono::steady_clock::now();
        while (warm_iters == 0 || warm_elapsed_ms < (double)warmup_ms) {
            float wA=0, wB=0, wC=0, wABC=0, wE2E=0;
            run_one_iter(wA, wB, wC, wABC, wE2E);
            warm_iters++;
            warm_elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - w0).count();
        }
        printf("Warmup: %d full iter(s), %.1f ms elapsed (VRM ramp + PID undershoot cleared)\n",
               warm_iters, warm_elapsed_ms);
    }

    std::vector<float> tA_v, tB_v, tC_v, tABC_v, tE2E_v;
    u64 pnt_cnt = (u64)KangCnt * (u64)step_cnt;
    u32 total_dps = 0, total_loops = 0;

    nvml.start_sampling(20);
    for (int it = 0; it < n_iters; it++) {
        float msA=0, msB=0, msC=0, msABC=0, msE2E=0;
        run_one_iter(msA, msB, msC, msABC, msE2E);

        u32 dp_cnt = 0, loop_cnt = 0;
        cudaMemcpy(&dp_cnt, Kparams.DPs_out, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&loop_cnt, Kparams.LoopedKangs, 4, cudaMemcpyDeviceToHost);
        total_dps += dp_cnt; total_loops += loop_cnt;

        if (warm_iters > 0 || it >= 3 || n_iters <= 3) {
            tA_v.push_back(msA); tB_v.push_back(msB); tC_v.push_back(msC);
            tABC_v.push_back(msABC); tE2E_v.push_back(msE2E);
        }
        if (it < 4 || it == n_iters - 1) {
            printf("  iter %2d: A=%.3f B=%.3f C=%.3f ABC=%.3f E2E=%.3f ms | ABC=%.3f E2E=%.3f A=%.3f GKeys/s | DPs=%u Loop=%u\n",
                   it, msA, msB, msC, msABC, msE2E,
                   (double)pnt_cnt/(msABC*1e6), (double)pnt_cnt/(msE2E*1e6), (double)pnt_cnt/(msA*1e6),
                   dp_cnt, loop_cnt);
        }
    }
    nvml.stop_sampling();

    auto med = [](std::vector<float> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; };
    float mA = med(tA_v), mB = med(tB_v), mC = med(tC_v), mABC = med(tABC_v), mE2E = med(tE2E_v);
    double gkABC = (double)pnt_cnt / (mABC * 1e6);
    double gkE2E = (double)pnt_cnt / (mE2E * 1e6);
    double gkA   = (double)pnt_cnt / (mA   * 1e6);
    double exp_dps = (double)pnt_cnt * n_iters / (double)(1ull << dp);
    printf("\n=== MEDIAN (%zu steady iters, warmup=%d iters / %.0f ms) ===\n",
           tABC_v.size(), warm_iters, warm_elapsed_ms);
    printf("A=%.3f ms (%.1f%%)  B=%.3f ms (%.2f%%)  C=%.3f ms  Memset=%.3f ms | ABC=%.3f ms  E2E=%.3f ms\n",
           mA, 100.0*mA/mE2E, mB, 100.0*mB/mE2E, mC, mE2E - mABC, mABC, mE2E);
    printf("THROUGHPUT: Total(ABC)=%.3f | End2End=%.3f (%.1f MKeys/s) | A-only=%.3f GKeys/s | PerSM(%d)=%.2f MKeys/s | PerProdSM(%d)=%.2f MKeys/s\n",
           gkABC, gkE2E, gkE2E * 1000.0, gkA, mpCnt, 1000.0*gkE2E/mpCnt, Kparams.BlockCnt, 1000.0*gkA/Kparams.BlockCnt);
    nvml.print_summary(gkE2E, gkA);
    printf("STATS (%d iters): TotalDPs=%u (expected ~%.0f, ratio=%.3f) | TotalLooped=%u\n",
           n_iters, total_dps, exp_dps, total_dps / exp_dps, total_loops);

    if (do_verify) {
        printf("Verifying elliptic-curve invariant on >= 4096 kangaroos across all SMs/groups...\n");
        std::vector<u64> kangs((u64)KangCnt * 8), dists((u64)KangCnt * 4);
        checkCuda(cudaMemcpy(kangs.data(), Kparams.L2, (u64)KangCnt * 64, cudaMemcpyDeviceToHost), "v L2");
        checkCuda(cudaMemcpy(dists.data(), Kparams.dists, (u64)KangCnt * 32, cudaMemcpyDeviceToHost), "v dists");
        int bad = 0, checked = 0;
        u32 stride = std::max<u32>(1, KangCnt / 4096);
        for (u32 i = 0; i < KangCnt; i += stride) {
            EcPoint Pnt, p;
            memcpy(Pnt.x.data, &kangs[(u64)i * 4], 32);
            memcpy(Pnt.y.data, &kangs[(u64)i * 4 + PartStrideBytes / 8], 32);
            EcInt dist; dist.Set(0);
            memcpy(dist.data, &dists[(u64)i * 4], 24);
            bool neg = false;
            if (dist.data[2] >> 63) { neg = true; memset(((u8*)dist.data) + 24, 0xFF, 16); dist.Neg(); }
            p = ec.MultiplyG(dist);
            if (neg) p.y.NegModP();
            if (i >= KangCnt / 3) p = ec.AddPoints(PntWild, p);
            if (!p.IsEqual(Pnt)) {
                if (bad < 5) {
                    printf("  MISMATCH kang %u (grp %u): Pnt.x=%016llx p.x=%016llx dist=%016llx\n",
                           i, i / (Kparams.BlockCnt * block_size),
                           (unsigned long long)Pnt.x.data[0], (unsigned long long)p.x.data[0],
                           (unsigned long long)dists[(u64)i * 4]);
                }
                bad++;
            }
            checked++;
        }
        printf("VERIFY: %d / %d kangaroos EXACT (%d mismatches)\n", checked - bad, checked, bad);
        if (bad > 0) return 99;
    }
    return 0;
}
