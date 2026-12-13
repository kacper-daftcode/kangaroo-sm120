// Precision benchmark & verifier for KernelA / KernelB cubins on SM120.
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
#include "CallCubin.h"
#include "utils.h"
#include "nvml_telemetry.h"

cudaError_t cuSetGpuParams(TKparams Kparams, u64* _jmp2_table);
void CallGpuKernelGen(TKparams Kparams);
void CallGpuKernelC(TKparams Kparams);

// Stubs needed by Ec.cpp / utils.cpp if any
Ec ec;

static void checkCuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        exit(1);
    }
}

int main(int argc, char** argv) {
    const char* cubin_path = (argc > 1) ? argv[1] : "kernel_sm120.cubin";
    int n_iters = (argc > 2) ? atoi(argv[2]) : 25;
    int do_verify = (argc > 3) ? atoi(argv[3]) : 1;
    int sm_inv_override = (argc > 4) ? atoi(argv[4]) : -1;
    int step_override = (argc > 5) ? atoi(argv[5]) : STEP_CNT;
    // RD3 #011 (175 us SM120 VRM ramp) + RD4 #013 (58-250 ms cold-boost PID undershoot):
    // pre-warm GPU with >= 1 full iteration and >= warmup_ms wall time before timing e0..e3.
    int warmup_ms = 500;
    if (const char* env_w = getenv("BENCH_WARMUP_MS")) warmup_ms = atoi(env_w);
    if (argc > 6) warmup_ms = atoi(argv[6]);
    int range = 76;
    int dp = 18;

    InitEc();

    checkCuda(cudaSetDevice(0), "setDevice");
    cudaDeviceProp prop;
    checkCuda(cudaGetDeviceProperties(&prop, 0), "getProps");
    int mpCnt = prop.multiProcessorCount;
    int sm_inv_cnt = (sm_inv_override > 0) ? sm_inv_override : std::max(1, mpCnt / 24);

    printf("Device: %s (%d SMs, cap %d.%d, L2 %d KB)\n",
           prop.name, mpCnt, prop.major, prop.minor, prop.l2CacheSize / 1024);
    printf("Cubin: %s | sm_inv_cnt=%d | prod_blocks=%d | iters=%d\n",
           cubin_path, sm_inv_cnt, mpCnt - sm_inv_cnt, n_iters);

    TCubinCall cc;
    if (!cc.LoadCubin(cubin_path)) {
        fprintf(stderr, "Failed to load cubin %s\n", cubin_path);
        return 1;
    }

    // Deterministic jump tables (seed fixed)
    SetRndSeed(0x123456789ABCDEF0ull);
    EcJMP EcJumps1[JMP_CNT], EcJumps2[JMP_CNT], EcJumps3[JMP_CNT];
    EcInt minjump, t;
    minjump.Set(1);
    minjump.ShiftLeft(range / 2 + 3);
    for (int i = 0; i < JMP_CNT; i++) {
        EcJumps1[i].dist.RndMax(minjump);
        EcJumps1[i].dist.data[0] &= 0xFFFFFFFFFFFFFFFEull;
        EcJumps1[i].p = ec.MultiplyG(EcJumps1[i].dist);
        EcJumps2[i].dist.RndMax(minjump);
        EcJumps2[i].dist.data[0] &= 0xFFFFFFFFFFFFFFFEull;
        EcJumps2[i].p = ec.MultiplyG(EcJumps2[i].dist);
        EcJumps3[i].dist.RndMax(minjump);
        EcJumps3[i].dist.data[0] &= 0xFFFFFFFFFFFFFFFEull;
        EcJumps3[i].p = ec.MultiplyG(EcJumps3[i].dist);
    }

    EcInt privKey;
    privKey.SetHexStr("5A3C91F2B4E80D1763");
    EcPoint PntToSolve = ec.MultiplyG(privKey);
    EcPoint PntWild = PntToSolve;
    PntWild.y.NegModP();

    TKparams Kparams{};
    Kparams.BlockCnt = mpCnt - sm_inv_cnt;
    Kparams.BlockSize = BLOCK_SIZE;
    Kparams.GroupCnt = PNT_GROUP_CNT;
    u32 KangCnt = Kparams.BlockSize * Kparams.GroupCnt * Kparams.BlockCnt;
    Kparams.KangCnt = KangCnt;
    Kparams.DP = dp;
    Kparams.KernelA_LDS_Size = 98 * 1024;
    Kparams.KernelB_LDS_Size = 48 * 1024;
    Kparams.KernelC_LDS_Size = 96 * JMP_CNT;
    Kparams.IsGenMode = false;
    Kparams.dp_mask = (u32)((1ull << dp) - 1);
    Kparams.iter_cnt = step_override;
    Kparams.StopThr = (int)(0.5 * (Kparams.BlockCnt * 8));

    u64 Inv_DataSize = 1024 + 4 * 256 * 8 + 4 * (32 * 1024) + (32 * 4) * 256 * 8 * 2 + 4 * 256 * 8;
    u64 L2size = (u64)KangCnt * (3 * 32) + Inv_DataSize;
    checkCuda(cudaMalloc(&Kparams.L2, L2size), "L2");
    u64 psize = std::min<u64>(L2size, prop.persistingL2CacheMaxSize);
    checkCuda(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, psize), "L2 limit");
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = Kparams.L2;
    attr.accessPolicyWindow.num_bytes = psize;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    checkCuda(cudaStreamSetAttribute(nullptr, cudaStreamAttributeAccessPolicyWindow, &attr), "L2 attr");

    checkCuda(cudaMalloc(&Kparams.DPs_out, MAX_DP_CNT * GPU_DP_SIZE + 16), "DPs_out");
    checkCuda(cudaMalloc(&Kparams.Jumps1, JMP_CNT * 96), "J1");
    checkCuda(cudaMalloc(&Kparams.Jumps2, JMP_CNT * 96), "J2");
    checkCuda(cudaMalloc(&Kparams.Jumps3, JMP_CNT * 96), "J3");
    checkCuda(cudaMalloc(&Kparams.JumpsList, 2ull * KangCnt * (step_override + MD_LEN)), "JList");
    checkCuda(cudaMalloc(&Kparams.DPTable, (u64)KangCnt * (16 * DPTABLE_MAX_CNT + 4)), "DPTable");
    checkCuda(cudaMalloc(&Kparams.L1S2, (u64)mpCnt * BLOCK_SIZE * 8), "L1S2");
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
        memcpy(&pJ12[i * 4], EcJumps1[i].p.x.data, 16);
        memcpy(&pJ12[i * 4 + part_ofs], EcJumps1[i].p.x.data + 2, 16);
        memcpy(&pJ12[i * 4 + 2 * part_ofs], EcJumps1[i].p.y.data, 16);
        memcpy(&pJ12[i * 4 + 3 * part_ofs], EcJumps1[i].p.y.data + 2, 16);
        EcInt ng = EcJumps1[i].p.y; ng.NegModP();
        memcpy(&pJ12[i * 4 + 4 * part_ofs], ng.data, 16);
        memcpy(&pJ12[i * 4 + 5 * part_ofs], ng.data + 2, 16);

        int b = 48 * 1024 / 4;
        memcpy(&pJ12[b + i * 4], EcJumps2[i].p.x.data, 16);
        memcpy(&pJ12[b + i * 4 + part_ofs], EcJumps2[i].p.x.data + 2, 16);
        memcpy(&pJ12[b + i * 4 + 2 * part_ofs], EcJumps2[i].p.y.data, 16);
        memcpy(&pJ12[b + i * 4 + 3 * part_ofs], EcJumps2[i].p.y.data + 2, 16);
        ng = EcJumps2[i].p.y; ng.NegModP();
        memcpy(&pJ12[b + i * 4 + 4 * part_ofs], ng.data, 16);
        memcpy(&pJ12[b + i * 4 + 5 * part_ofs], ng.data + 2, 16);
    }
    checkCuda(cudaMemcpy(Kparams.Jumps12, pJ12.data(), pJ12.size() * 4, cudaMemcpyHostToDevice), "cp J12");

    // Upload JmpDists12
    EcInt val193b;
    val193b.SetHexStr("1000000000000000000000000000000000000000000000000");
    std::vector<u32> jd12(JMP_CNT * 96 / 4, 0);
    for (int i = 0; i < JMP_CNT; i++) {
        memcpy(&jd12[i * 4], EcJumps1[i].dist.data, 16);
        memcpy(&jd12[i * 2 + 32 * 1024 / 4], EcJumps1[i].dist.data + 2, 8);
        EcInt neg = val193b; neg.Sub(EcJumps1[i].dist);
        memcpy(&jd12[i * 4 + 8 * 1024 / 4], neg.data, 16);
        memcpy(&jd12[i * 2 + (32 + 4) * 1024 / 4], neg.data + 2, 8);

        memcpy(&jd12[i * 4 + 16 * 1024 / 4], EcJumps2[i].dist.data, 16);
        memcpy(&jd12[i * 2 + (32 + 8) * 1024 / 4], EcJumps2[i].dist.data + 2, 8);
        neg = val193b; neg.Sub(EcJumps2[i].dist);
        memcpy(&jd12[i * 4 + 24 * 1024 / 4], neg.data, 16);
        memcpy(&jd12[i * 2 + (32 + 12) * 1024 / 4], neg.data + 2, 8);
    }
    checkCuda(cudaMemcpy(Kparams.JmpDists12, jd12.data(), jd12.size() * 4, cudaMemcpyHostToDevice), "cp JD12");

    std::vector<u64> jbuf(JMP_CNT * 12), j2t(JMP_CNT * 8);
    for (int i = 0; i < JMP_CNT; i++) {
        memcpy(&jbuf[i * 12], EcJumps1[i].p.x.data, 32);
        memcpy(&jbuf[i * 12 + 4], EcJumps1[i].p.y.data, 32);
        memcpy(&jbuf[i * 12 + 8], EcJumps1[i].dist.data, 32);
    }
    checkCuda(cudaMemcpy(Kparams.Jumps1, jbuf.data(), JMP_CNT * 96, cudaMemcpyHostToDevice), "cp J1");
    for (int i = 0; i < JMP_CNT; i++) {
        memcpy(&jbuf[i * 12], EcJumps2[i].p.x.data, 32);
        memcpy(&j2t[i * 8], EcJumps2[i].p.x.data, 32);
        memcpy(&jbuf[i * 12 + 4], EcJumps2[i].p.y.data, 32);
        memcpy(&j2t[i * 8 + 4], EcJumps2[i].p.y.data, 32);
        memcpy(&jbuf[i * 12 + 8], EcJumps2[i].dist.data, 32);
    }
    checkCuda(cudaMemcpy(Kparams.Jumps2, jbuf.data(), JMP_CNT * 96, cudaMemcpyHostToDevice), "cp J2");
    checkCuda(cuSetGpuParams(Kparams, j2t.data()), "cuSetGpuParams");
    for (int i = 0; i < JMP_CNT; i++) {
        memcpy(&jbuf[i * 12], EcJumps3[i].p.x.data, 32);
        memcpy(&jbuf[i * 12 + 4], EcJumps3[i].p.y.data, 32);
        memcpy(&jbuf[i * 12 + 8], EcJumps3[i].dist.data, 32);
    }
    checkCuda(cudaMemcpy(Kparams.Jumps3, jbuf.data(), JMP_CNT * 96, cudaMemcpyHostToDevice), "cp J3");

    // Initialize kangaroos
    EcInt WildRange, x32;
    x32.Set(1); x32.ShiftLeft(range - 5);
    WildRange.Set(0);
    for (int i = 0; i < 34; i++) WildRange.Add(x32);

    u8 buf_PntWild[64];
    PntWild.SaveToBuffer64(buf_PntWild);
    std::vector<u8> gpu_pnts(96ull * KangCnt, 0);
    for (u32 i = 0; i < KangCnt; i++) {
        EcInt d;
        if (i < KangCnt / 3) d.RndMax(x32);
        else { d.RndMax(WildRange); d.data[0] &= ~1ull; }
        if (i >= KangCnt / 3) {
            memcpy(&gpu_pnts[32ull * i], buf_PntWild, 32);
            memcpy(&gpu_pnts[32ull * i + 32ull * KangCnt], buf_PntWild + 32, 32);
        }
        memcpy(&gpu_pnts[32ull * i + 64ull * KangCnt], d.data, 24);
    }
    checkCuda(cudaMemcpy(Kparams.L2, gpu_pnts.data(), 96ull * KangCnt, cudaMemcpyHostToDevice), "init L2");
    checkCuda(cudaMemcpy(Kparams.dists, gpu_pnts.data() + 64ull * KangCnt, 32ull * KangCnt, cudaMemcpyHostToDevice), "init dists");
    CallGpuKernelGen(Kparams);
    checkCuda(cudaMemset(Kparams.L1S2, 0, (u64)mpCnt * BLOCK_SIZE * 8), "z L1S2");
    checkCuda(cudaMemset(Kparams.dbg_buf, 0, 1024), "z dbg");
    checkCuda(cudaMemset(Kparams.LoopTable, 0, (u64)KangCnt * MD_LEN * 8), "z LT");
    checkCuda(cudaDeviceSynchronize(), "sync init");

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    NvmlTelemetry nvml;
    nvml.init(prop);

    auto run_one_iter = [&](float& msA, float& msB, float& msC, float& msTot) -> int {
        checkCuda(cudaMemset(Kparams.DPs_out, 0, 4), "z dp");
        checkCuda(cudaMemset(Kparams.DPTable, 0, (u64)KangCnt * 4), "z dpt");
        checkCuda(cudaMemset(Kparams.LoopedKangs, 0, 8), "z loop");
        checkCuda(cudaMemset(((u8*)Kparams.L2) + 96ull * KangCnt, 0, Inv_DataSize), "z inv");

        TCallKernelParams kp{};
        kp.blockSize = Kparams.BlockSize;
        kp.stream = nullptr;
        kp.kernel_param_ptr = &Kparams;
        kp.kernel_param_size = sizeof(Kparams);

        cudaEventRecord(e0);
        strcpy(kp.kernel_name, "KernelA");
        kp.blockCnt = Kparams.BlockCnt + sm_inv_cnt;
        kp.sharedSize = Kparams.KernelA_LDS_Size;
        if (!cc.CallKernel(kp)) return 2;
        cudaEventRecord(e1);

        strcpy(kp.kernel_name, "KernelB");
        kp.blockCnt = Kparams.BlockCnt;
        kp.sharedSize = Kparams.KernelB_LDS_Size;
        if (!cc.CallKernel(kp)) return 3;
        cudaEventRecord(e2);

        CallGpuKernelC(Kparams);
        cudaEventRecord(e3);
        checkCuda(cudaEventSynchronize(e3), "sync e3");

        cudaEventElapsedTime(&msA, e0, e1);
        cudaEventElapsedTime(&msB, e1, e2);
        cudaEventElapsedTime(&msC, e2, e3);
        cudaEventElapsedTime(&msTot, e0, e3);
        return 0;
    };

    // Pre-timed warmup clearing RD3 #011 VRM ramp (175 us) and RD4 #013 PID undershoot (58-250 ms)
    int warm_iters = 0;
    double warm_elapsed_ms = 0.0;
    if (warmup_ms > 0) {
        auto w0 = std::chrono::steady_clock::now();
        while (warm_iters == 0 || warm_elapsed_ms < (double)warmup_ms) {
            float wA = 0, wB = 0, wC = 0, wTot = 0;
            int rc = run_one_iter(wA, wB, wC, wTot);
            if (rc != 0) return rc;
            warm_iters++;
            warm_elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - w0).count();
        }
        printf("Warmup: %d full iter(s), %.1f ms elapsed (VRM ramp + PID undershoot cleared)\n",
               warm_iters, warm_elapsed_ms);
    }

    std::vector<float> tA_v, tB_v, tC_v, tTot_v;
    u64 pnt_cnt = (u64)KangCnt * (u64)step_override;

    nvml.start_sampling(20);
    for (int it = 0; it < n_iters; it++) {
        float msA = 0, msB = 0, msC = 0, msTot = 0;
        int rc = run_one_iter(msA, msB, msC, msTot);
        if (rc != 0) { nvml.stop_sampling(); return rc; }

        if (warm_iters > 0 || it >= 3 || n_iters <= 3) {
            tA_v.push_back(msA); tB_v.push_back(msB); tC_v.push_back(msC); tTot_v.push_back(msTot);
        }
        if (it < 5 || it == n_iters - 1) {
            u32 dp_cnt = 0, loop_cnt = 0;
            cudaMemcpy(&dp_cnt, Kparams.DPs_out, 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(&loop_cnt, Kparams.LoopedKangs, 4, cudaMemcpyDeviceToHost);
            printf("iter %2d: A=%.3f ms  B=%.3f ms  C=%.3f ms  Tot=%.3f ms | %.3f GKeys/s (A-only %.3f) | DPs=%u Looped=%u\n",
                   it, msA, msB, msC, msTot,
                   (double)pnt_cnt / (msTot * 1e6), (double)pnt_cnt / (msA * 1e6),
                   dp_cnt, loop_cnt);
        }
    }
    nvml.stop_sampling();

    auto med = [](std::vector<float> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto mean_f = [](const std::vector<float>& v) {
        double s = 0.0;
        for (float x : v) s += x;
        return s / (double)v.size();
    };
    float mA = med(tA_v), mB = med(tB_v), mC = med(tC_v), mTot = med(tTot_v);
    double gkTot = (double)pnt_cnt / (mTot * 1e6);
    double gkA   = (double)pnt_cnt / (mA * 1e6);
    double gkMean = (double)pnt_cnt / (mean_f(tTot_v) * 1e6);
    printf("\n=== MEDIAN (%zu steady iters, warmup=%d iters / %.0f ms) ===\n",
           tTot_v.size(), warm_iters, warm_elapsed_ms);
    printf("KernelA: %.3f ms (%.1f%%)  KernelB: %.3f ms (%.1f%%)  KernelC: %.3f ms (%.1f%%)  Total: %.3f ms\n",
           mA, 100.0 * mA / mTot, mB, 100.0 * mB / mTot, mC, 100.0 * mC / mTot, mTot);
    printf("THROUGHPUT: Total = %.3f GKeys/s (mean %.3f, %.1f MKeys/s) | KernelA-only = %.3f GKeys/s\n",
           gkTot, gkMean, gkTot * 1000.0, gkA);
    nvml.print_summary(gkTot, gkA);

    if (do_verify) {
        printf("\nVerifying elliptic-curve invariant on sample of 4096 kangaroos across all SMs/groups...\n");
        u64 PartStride = (u64)PNT_GROUP_CNT * Kparams.BlockCnt * 256 * 32;
        std::vector<u64> kangs(KangCnt * 8), dists(KangCnt * 4);
        checkCuda(cudaMemcpy(kangs.data(), Kparams.L2, (u64)KangCnt * 64, cudaMemcpyDeviceToHost), "v L2");
        checkCuda(cudaMemcpy(dists.data(), Kparams.dists, (u64)KangCnt * 32, cudaMemcpyDeviceToHost), "v dists");
        int bad = 0, checked = 0;
        u32 stride = std::max<u32>(1, KangCnt / 4096);
        for (u32 i = 0; i < KangCnt; i += stride) {
            EcPoint Pnt, p;
            memcpy(Pnt.x.data, &kangs[i * 4], 32);
            memcpy(Pnt.y.data, &kangs[i * 4 + PartStride / 8], 32);
            EcInt dist; dist.Set(0);
            memcpy(dist.data, &dists[i * 4], 24);
            bool neg = false;
            if (dist.data[2] >> 63) {
                neg = true;
                memset(((u8*)dist.data) + 24, 0xFF, 16);
                dist.Neg();
            }
            p = ec.MultiplyG(dist);
            if (neg) p.y.NegModP();
            if (i >= KangCnt / 3) p = ec.AddPoints(PntWild, p);
            if (!p.IsEqual(Pnt)) {
                if (bad < 5) {
                    printf("  MISMATCH kang %u (grp %u): Pnt.x=%016llx.. p.x=%016llx.. dist=%016llx\n",
                           i, i / (Kparams.BlockCnt * 256),
                           (unsigned long long)Pnt.x.data[0], (unsigned long long)p.x.data[0],
                           (unsigned long long)dists[i*4]);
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
