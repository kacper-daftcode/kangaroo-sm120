// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <string>
#include <unistd.h>
#include "cuda_runtime.h"
#include "cuda.h"

#include "GpuKang.h"

static std::string resolveCubinPath(const char* name) {
	if (const char* dir = getenv("RC_CUBIN_DIR")) {
		std::string p = std::string(dir) + "/" + name;
		if (access(p.c_str(), R_OK) == 0) return p;
	}
	if (access(name, R_OK) == 0) return name;
	std::string d1 = std::string("dist/") + name;
	if (access(d1.c_str(), R_OK) == 0) return d1;
	std::string d2 = std::string("../dist/") + name;
	if (access(d2.c_str(), R_OK) == 0) return d2;
	return name;
}

cudaError_t cuSetGpuParams(TKparams Kparams, u64* _jmp2_table);
void CallGpuKernelGen(TKparams Kparams);
void CallGpuKernelA(TKparams Kparams);
void CallGpuKernelB(TKparams Kparams);
void CallGpuKernelC(TKparams Kparams);
void CallGpuKernelC_Stream(TKparams Kparams, cudaStream_t stream);

static double now_sec() {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool checkCuOk(CUresult r, const char* msg) {
	if (r != CUDA_SUCCESS) {
		const char* s = nullptr; cuGetErrorString(r, &s);
		printf("CUDA driver error %s: %d (%s)\r\n", msg, (int)r, s ? s : "?");
		return false;
	}
	return true;
}

void AddPointsToList(u32* data, int cnt, u32 KangCnt, u64 ops_cnt, int JumperInd);
extern bool gGenMode; //tames generation mode

int RCGpuKang::CalcKangCnt()
{
	Kparams.BlockCnt = mpCnt;
	Kparams.BlockSize = BLOCK_SIZE;
	Kparams.GroupCnt = PNT_GROUP_CNT;
	return Kparams.BlockSize* Kparams.GroupCnt* Kparams.BlockCnt;
}

//executes in main thread
bool RCGpuKang::Prepare(EcPoint _PntToSolve, int _Range, int _DP, EcJMP* _EcJumps1, EcJMP* _EcJumps2, EcJMP* _EcJumps3)
{
	PntToSolve = _PntToSolve;
	Range = _Range;
	DP = _DP;
	EcJumps1 = _EcJumps1;
	EcJumps2 = _EcJumps2;
	EcJumps3 = _EcJumps3;
	StopFlag = false;
	Failed = false;
	u64 total_mem = 0;
	memset(dbg, 0, sizeof(dbg));
	memset(SpeedStats, 0, sizeof(SpeedStats));
	cur_stats_ind = 0;

	cudaError_t err;
	err = cudaSetDevice(CudaIndex);
	if (err != cudaSuccess)
		return false;

	modKA = modInv = modKB = nullptr;
	fnKA = fnInv = fnKB = nullptr;
	streamA = streamInv = streamDma = nullptr;
	DPs_dev[0] = DPs_dev[1] = nullptr;
	DPs_host[0] = DPs_host[1] = nullptr;
	cnt_host[0] = cnt_host[1] = nullptr;
	stepCntRuntime = STEP_CNT;
	if (const char* env_s = getenv("RC_STEP_CNT")) {
		int v = atoi(env_s);
		if (v >= 100 && (v % MD_LEN) == 0) stepCntRuntime = v;
	}

	std::string pKA  = resolveCubinPath("ka5090_fast.cubin");
	std::string pInv = resolveCubinPath("inv_s6_w47_mw2k.cubin");
	std::string pKB  = resolveCubinPath("kb_gs24_164.cubin");
	if (!checkCuOk(cuModuleLoad(&modKA,  pKA.c_str()),  "load ka5090_fast.cubin")) return false;
	if (!checkCuOk(cuModuleGetFunction(&fnKA,  modKA,  "KernelA"), "get KernelA")) return false;
	if (!checkCuOk(cuModuleLoad(&modInv, pInv.c_str()), "load inv_s6_w47_mw2k.cubin")) return false;
	if (!checkCuOk(cuModuleGetFunction(&fnInv, modInv, "KernelInv"), "get KernelInv")) return false;
	if (!checkCuOk(cuModuleLoad(&modKB,  pKB.c_str()),  "load kb_gs24_164.cubin")) return false;
	if (!checkCuOk(cuModuleGetFunction(&fnKB,  modKB,  "KernelB"), "get KernelB")) return false;

	Kparams.BlockCnt = mpCnt - sm_inv_cnt;
	Kparams.BlockSize = BLOCK_SIZE;
	Kparams.GroupCnt = PNT_GROUP_CNT;
	KangCnt = Kparams.BlockSize * Kparams.GroupCnt * Kparams.BlockCnt;
	Kparams.KangCnt = KangCnt;
	Kparams.DP = DP;
	Kparams.KernelA_LDS_Size = 98 * 1024;
	Kparams.KernelB_LDS_Size = 48 * 1024;
	Kparams.KernelC_LDS_Size = 96 * JMP_CNT;
	Kparams.IsGenMode = gGenMode;
	Kparams.dp_mask = (u32)((1ull << DP) - 1);
	Kparams.iter_cnt = stepCntRuntime;
	Kparams.StopThr = (int)(0.96 * (Kparams.BlockCnt * 8));

	if (!checkCuOk(cuFuncSetAttribute(fnKA, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, Kparams.KernelA_LDS_Size), "attr KA")) return false;
	if (!checkCuOk(cuFuncSetAttribute(fnKB, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, Kparams.KernelB_LDS_Size), "attr KB")) return false;

	// Compact-C (cSlots = 20) + MAX_WARPS = 2048 (Inv_Header = 0xA4400 = 0.66 MB)
	Inv_DataSize = 0xA4400;
	u64 GrStrideBytes = (u64)Kparams.BlockCnt * (u64)Kparams.BlockSize * 32ull;
	u64 PartStrideBytes = (u64)Kparams.GroupCnt * GrStrideBytes;
	u64 CBytes = 20ull * GrStrideBytes;
	u64 InvOffsetBytes = 2ull * PartStrideBytes + CBytes;
	u64 L2size = InvOffsetBytes + (u64)Inv_DataSize;
	total_mem += L2size;
	err = cudaMalloc((void**)&Kparams.L2, L2size);
	if (err != cudaSuccess)
	{
		printf("GPU %d, Allocate L2 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	Kparams.Reserved2 = (u64*)(((u8*)Kparams.L2) + InvOffsetBytes);

	int lo_prio = 0, hi_prio = 0;
	cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
	cudaStreamCreateWithPriority(&streamA,   cudaStreamNonBlocking, lo_prio);
	cudaStreamCreateWithPriority(&streamInv, cudaStreamNonBlocking, hi_prio);
	cudaStreamCreateWithPriority(&streamDma, cudaStreamNonBlocking, lo_prio);
	for (int s = 0; s < 2; s++) {
		cudaEventCreateWithFlags(&eStart[s],   cudaEventDisableTiming);
		cudaEventCreateWithFlags(&eInvDone[s], cudaEventDisableTiming);
		cudaEventCreateWithFlags(&eDone[s],    cudaEventDisableTiming);
		cudaEventCreateWithFlags(&eDma[s],     cudaEventDisableTiming);
	}

	// Shifted 60 MB persisting L2 window (skip 12 SaveRegs X slots!)
	u64 skip_bytes = 12ull * GrStrideBytes;
	u64 avail_l2 = L2size - skip_bytes;
	u64 psize = std::min<u64>(avail_l2, (u64)persistingL2CacheMaxSize);
	err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, psize);
	cudaStreamAttrValue stream_attribute{};
	stream_attribute.accessPolicyWindow.base_ptr = ((u8*)Kparams.L2) + skip_bytes;
	stream_attribute.accessPolicyWindow.num_bytes = psize;
	stream_attribute.accessPolicyWindow.hitRatio = 1.0f;
	stream_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
	stream_attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
	err = cudaStreamSetAttribute(streamA, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaStreamSetAttribute A failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	cudaStreamAttrValue attrInv{};
	attrInv.accessPolicyWindow.base_ptr = Kparams.Reserved2;
	attrInv.accessPolicyWindow.num_bytes = std::min<u64>((u64)Inv_DataSize, psize);
	attrInv.accessPolicyWindow.hitRatio = 1.0f;
	attrInv.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
	attrInv.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
	cudaStreamSetAttribute(streamInv, cudaStreamAttributeAccessPolicyWindow, &attrInv);

	u64 size = (u64)MAX_DP_CNT * GPU_DP_SIZE + 16;
	for (int s = 0; s < 2; s++) {
		total_mem += size;
		err = cudaMalloc((void**)&DPs_dev[s], size);
		if (err != cudaSuccess) {
			printf("GPU %d Allocate DPs_dev[%d] failed: %s\n", CudaIndex, s, cudaGetErrorString(err));
			return false;
		}
		cudaHostAlloc((void**)&DPs_host[s], (u64)MAX_DP_CNT * GPU_DP_SIZE, cudaHostAllocDefault);
		cudaHostAlloc((void**)&cnt_host[s], sizeof(u32), cudaHostAllocDefault);
	}
	Kparams.DPs_out = DPs_dev[0];

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.Jumps1, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps1 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.Jumps2, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps1 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.Jumps3, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps3 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = 2 * (u64)KangCnt * (stepCntRuntime + MD_LEN);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.JumpsList, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate JumpsList memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)KangCnt * (16 * DPTABLE_MAX_CNT + sizeof(u32)); //we store 16bytes of X
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.DPTable, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate DPTable memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = mpCnt * Kparams.BlockSize * sizeof(u64);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.L1S2, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate L1S2 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)KangCnt * MD_LEN * (2 * 32);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.LastPnts, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate LastPnts memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)KangCnt * MD_LEN * sizeof(u64);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.LoopTable, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate LastPnts memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += 1024;
	err = cudaMalloc((void**)&Kparams.dbg_buf, 1024);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate dbg_buf memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = sizeof(u32) * KangCnt + 8;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.LoopedKangs, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate LoopedKangs memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = 32 * KangCnt;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.dists, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate dists memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	DPs_out = (u32*)malloc(MAX_DP_CNT * GPU_DP_SIZE);
	/////////////////
	size = JMP_CNT * 32 * 2 * 3;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.Jumps12, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps12 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	u32* pJumps12 = (u32*)malloc(JMP_CNT * 32 * 2 * 3); //96KB
	int part_ofs = 4 * JMP_CNT;
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(pJumps12 + i * 4, EcJumps1[i].p.x.data, 16);
		memcpy(pJumps12 + i * 4 + part_ofs, EcJumps1[i].p.x.data + 2, 16);
		memcpy(pJumps12 + i * 4 + 2 * part_ofs, EcJumps1[i].p.y.data, 16);
		memcpy(pJumps12 + i * 4 + 3 * part_ofs, EcJumps1[i].p.y.data + 2, 16);

		EcInt ng = EcJumps1[i].p.y;
		ng.NegModP();
		memcpy(pJumps12 + i * 4 + 4 * part_ofs, ng.data, 16);
		memcpy(pJumps12 + i * 4 + 5 * part_ofs, ng.data + 2, 16);
	}
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4, EcJumps2[i].p.x.data, 16);
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + part_ofs, EcJumps2[i].p.x.data + 2, 16);
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + 2 * part_ofs, EcJumps2[i].p.y.data, 16);
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + 3 * part_ofs, EcJumps2[i].p.y.data + 2, 16);

		EcInt ng = EcJumps2[i].p.y;
		ng.NegModP();
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + 4 * part_ofs, ng.data, 16);
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + 5 * part_ofs, ng.data + 2, 16);
	}
	err = cudaMemcpy(Kparams.Jumps12, pJumps12, JMP_CNT * 32 * 2 * 3, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy Jumps1 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	/////////////////
	free(pJumps12);


	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.JmpDists12, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate JmpDists12 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	EcInt val193b;
	val193b.SetHexStr("1000000000000000000000000000000000000000000000000");
	u32* jd12 = (u32*)malloc(JMP_CNT * 96);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(jd12 + i * 4, EcJumps1[i].dist.data, 16);
		memcpy(jd12 + i * 2 + (32 * 1024 / 4), EcJumps1[i].dist.data + 2, 8);
		EcInt neg = val193b;
		neg.Sub(EcJumps1[i].dist);
		memcpy(jd12 + i * 4 + (8 * 1024 / 4), neg.data, 16);
		memcpy(jd12 + i * 2 + (32 * 1024 / 4) + (4 * 1024 / 4), neg.data + 2, 8);

		memcpy(jd12 + i * 4 + (16 * 1024 / 4), EcJumps2[i].dist.data, 16);
		memcpy(jd12 + i * 2 + (32 * 1024 / 4) + (8 * 1024 / 4), EcJumps2[i].dist.data + 2, 8);
		neg = val193b;
		neg.Sub(EcJumps2[i].dist);
		memcpy(jd12 + i * 4 + (24 * 1024 / 4), neg.data, 16);
		memcpy(jd12 + i * 2 + (32 * 1024 / 4) + (12 * 1024 / 4), neg.data + 2, 8);
	}
	err = cudaMemcpy(Kparams.JmpDists12, jd12, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy JmpDists12 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(jd12);
//jmp1
	u64* buf = (u64*)malloc(JMP_CNT * 96);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(buf + i * 12, EcJumps1[i].p.x.data, 32);
		memcpy(buf + i * 12 + 4, EcJumps1[i].p.y.data, 32);
		memcpy(buf + i * 12 + 8, EcJumps1[i].dist.data, 32);
	}
	err = cudaMemcpy(Kparams.Jumps1, buf, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy Jumps1 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(buf);
//jmp2
	buf = (u64*)malloc(JMP_CNT * 96);
	u64* jmp2_table = (u64*)malloc(JMP_CNT * 64);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(buf + i * 12, EcJumps2[i].p.x.data, 32);
		memcpy(jmp2_table + i * 8, EcJumps2[i].p.x.data, 32);
		memcpy(buf + i * 12 + 4, EcJumps2[i].p.y.data, 32);
		memcpy(jmp2_table + i * 8 + 4, EcJumps2[i].p.y.data, 32);
		memcpy(buf + i * 12 + 8, EcJumps2[i].dist.data, 32);
	}
	err = cudaMemcpy(Kparams.Jumps2, buf, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy Jumps2 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(buf);

	err = cuSetGpuParams(Kparams, jmp2_table);
	if (err != cudaSuccess)
	{
		free(jmp2_table);
		printf("GPU %d, cuSetGpuParams failed: %s!\r\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(jmp2_table);
//jmp3
	buf = (u64*)malloc(JMP_CNT * 96);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(buf + i * 12, EcJumps3[i].p.x.data, 32);
		memcpy(buf + i * 12 + 4, EcJumps3[i].p.y.data, 32);
		memcpy(buf + i * 12 + 8, EcJumps3[i].dist.data, 32);
	}
	err = cudaMemcpy(Kparams.Jumps3, buf, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy Jumps3 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(buf);

	printf("GPU %d: allocated %llu MB, %d kangaroos.\r\n", CudaIndex, total_mem / (1024 * 1024), KangCnt);
	return true;
}

void RCGpuKang::Release()
{
	free(RndPnts);
	free(DPs_out);
	for (int s = 0; s < 2; s++) {
		if (DPs_dev[s]) cudaFree(DPs_dev[s]);
		if (DPs_host[s]) cudaFreeHost(DPs_host[s]);
		if (cnt_host[s]) cudaFreeHost(cnt_host[s]);
		cudaEventDestroy(eStart[s]);
		cudaEventDestroy(eInvDone[s]);
		cudaEventDestroy(eDone[s]);
		cudaEventDestroy(eDma[s]);
	}
	if (streamA) cudaStreamDestroy(streamA);
	if (streamInv) cudaStreamDestroy(streamInv);
	if (streamDma) cudaStreamDestroy(streamDma);
	cudaFree(Kparams.LoopedKangs);
	cudaFree(Kparams.dbg_buf);
	cudaFree(Kparams.LoopTable);
	cudaFree(Kparams.LastPnts);
	cudaFree(Kparams.L1S2);
	cudaFree(Kparams.DPTable);
	cudaFree(Kparams.JumpsList);
	cudaFree(Kparams.Jumps3);
	cudaFree(Kparams.Jumps2);
	cudaFree(Kparams.Jumps1);
	cudaFree(Kparams.L2);
	cudaFree(Kparams.dists);
	cudaFree(Kparams.Jumps12);
	cudaFree(Kparams.JmpDists12);
}

void RCGpuKang::Stop()
{
	StopFlag = true;
}

void RCGpuKang::DoRestartKangs()
{
	cr.Enter();
	if (lsToRestart.empty())
	{
		cr.Leave();
		return;
	}

	EcInt WildRange, x32;
	x32.Set(1);
	x32.ShiftLeft(Range - 5);
	WildRange.Set(0);
	for (int i = 0; i < 32 + 2; i++) // +2 to smooth edges, PntToSolve must be RealPntToSolve+x32
		WildRange.Add(x32);

	cudaError_t err;
	u64 t0 = GetTickCount64();
	for (int i = 0; i < (int)lsToRestart.size(); i++)
	{
		int KangInd = lsToRestart[i];

		EcInt d;
		if (KangInd < KangCnt / 3)
			d.RndMax(x32); //TAME kangs
		else
		{
			d.RndMax(WildRange);
			d.data[0] &= 0xFFFFFFFFFFFFFFFE; //must be even
		}
		memcpy(RndPnts[KangInd].priv, d.data, 32);

#ifdef DEBUG_MODE
		EcPoint pnt = ec.MultiplyG_Fast(d);
#else
		EcPoint pnt = ec.MultiplyG(d);
#endif
		if (KangInd >= KangCnt / 3)
			pnt = ec.AddPoints(pnt, PntWild);
		pnt.SaveToBuffer64((u8*)RndPnts[KangInd].x);

		////copy pnt to gpu
		err = cudaMemcpy(Kparams.L2 + 4 * KangInd, RndPnts[KangInd].x, 32, cudaMemcpyHostToDevice);
		if (err != cudaSuccess)
		{
			printf("GPU %d, cudaMemcpy failed: %s\n", CudaIndex, cudaGetErrorString(err));
			cr.Leave();
			return;
		}
		err = cudaMemcpy(Kparams.L2 + 4 * KangCnt + 4 * KangInd, RndPnts[KangInd].y, 32, cudaMemcpyHostToDevice);
		if (err != cudaSuccess)
		{
			printf("GPU %d, cudaMemcpy failed: %s\n", CudaIndex, cudaGetErrorString(err));
			cr.Leave();
			return;
		}
		err = cudaMemcpy(Kparams.dists + 4 * KangInd, RndPnts[KangInd].priv, 24, cudaMemcpyHostToDevice);
		if (err != cudaSuccess)
		{
			printf("GPU %d, cudaMemcpy failed: %s\n", CudaIndex, cudaGetErrorString(err));
			cr.Leave();
			return;
		}
	}

	lsToRestart.clear();
	cr.Leave();
//	printf("DoRestart %d ms\r\n", GetTickCount64() - t0);
}

void RCGpuKang::GenerateRndDistances()
{
	EcInt WildRange, x32;
	x32.Set(1);
	x32.ShiftLeft(Range - 5);
	WildRange.Set(0);
	for (int i = 0; i < 32 + 2; i++) // +2 to smooth edges, PntToSolve must be RealPntToSolve+x32
		WildRange.Add(x32);

	for (int i = 0; i < KangCnt; i++)
	{
		EcInt d;
		if (i < KangCnt / 3)
			d.RndMax(x32); //TAME kangs
		else
		{
			d.RndMax(WildRange);
			d.data[0] &= 0xFFFFFFFFFFFFFFFE; //must be even
		}
		memcpy(RndPnts[i].priv, d.data, 24);
	}
}

bool RCGpuKang::Start()
{
	if (Failed)
		return false;

	cudaError_t err;
	err = cudaSetDevice(CudaIndex);
	if (err != cudaSuccess)
		return false;

	HalfRange.Set(1);
	HalfRange.ShiftLeft(Range - 1);
	PntHalfRange = ec.MultiplyG(HalfRange);
	NegPntHalfRange = PntHalfRange;
	NegPntHalfRange.y.NegModP();

	PntWild = PntToSolve; //to smooth edges PntToSolve = RealPnt+x32 (added in caller)
	PntWild.y.NegModP(); //negate

	RndPnts = (TPointPriv*)malloc(KangCnt * 96);
	GenerateRndDistances();
/* 
	//we can calc start points on CPU
	for (int i = 0; i < KangCnt; i++)
	{
		EcInt d;
		memcpy(d.data, RndPnts[i].priv, 24);
		d.data[3] = 0;
		d.data[4] = 0;
		EcPoint p = ec.MultiplyG(d);
		memcpy(RndPnts[i].x, p.x.data, 32);
		memcpy(RndPnts[i].y, p.y.data, 32);
	}
	for (int i = KangCnt / 3; i < KangCnt; i++)
	{
		EcPoint p;
		p.LoadFromBuffer64((u8*)RndPnts[i].x);
		p = ec.AddPoints(p, PntWild);
		p.SaveToBuffer64((u8*)RndPnts[i].x);
	}
	//copy to gpu
	err = cudaMemcpy(Kparams.Kangs, RndPnts, KangCnt * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
/**/
	//but it's faster to calc them on GPU
	u8 buf_PntWild[64];
	PntWild.SaveToBuffer64(buf_PntWild);
	for (int i = 0; i < KangCnt; i++)
	{
		if (i < KangCnt / 3)
			memset(RndPnts[i].x, 0, 64);
		else
			memcpy(RndPnts[i].x, buf_PntWild, 64);
	}

	u8* gpu_xy = (u8*)malloc(64ull * KangCnt);
	u8* gpu_d  = (u8*)malloc(32ull * KangCnt);
	memset(gpu_d, 0, 32ull * KangCnt);
	for (int i = 0; i < KangCnt; i++)
	{
		memcpy(gpu_xy + 32ull * i, RndPnts[i].x, 32);
		memcpy(gpu_xy + 32ull * i + 32ull * KangCnt, RndPnts[i].y, 32);
		memcpy(gpu_d  + 32ull * i, RndPnts[i].priv, 24);
	}

	err = cudaMemcpy(Kparams.L2, gpu_xy, 64ull * KangCnt, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		free(gpu_xy); free(gpu_d);
		printf("GPU %d, cudaMemcpy gpu_xy failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	err = cudaMemcpy(Kparams.dists, gpu_d, 32ull * KangCnt, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		free(gpu_xy); free(gpu_d);
		printf("GPU %d, cudaMemcpy gpu_d failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(gpu_xy); free(gpu_d);
	CallGpuKernelGen(Kparams);
	cudaDeviceSynchronize();

	err = cudaMemset(Kparams.L1S2, 0, mpCnt * Kparams.BlockSize * 8);
	if (err != cudaSuccess)
		return false;
	cudaMemset(Kparams.dbg_buf, 0, 1024);
	cudaMemset(Kparams.LoopTable, 0, KangCnt * MD_LEN * sizeof(u64));
	return true;
}

#ifdef DEBUG_MODE
int RCGpuKang::Dbg_CheckKangs()
{
	u32 PartStride = PNT_GROUP_CNT * (Kparams.BlockCnt * 256 * 32);
	u64* kangs = (u64*)malloc(Kparams.KangCnt * 64);
	u64* dists = (u64*)malloc(Kparams.KangCnt * 32);
	cudaError_t err = cudaMemcpy(kangs, Kparams.L2, Kparams.KangCnt * 64, cudaMemcpyDeviceToHost);
	err = cudaMemcpy(dists, Kparams.dists, Kparams.KangCnt * 32, cudaMemcpyDeviceToHost);
	int res = 0;
	for (int i = 0; i < KangCnt; i++)
	{
		EcPoint Pnt, p;
		memcpy(Pnt.x.data, &kangs[i * 4 + 0], 32);
		memcpy(Pnt.y.data, &kangs[i * 4 + 0 + PartStride / 8], 32);

		EcInt dist;
		dist.Set(0);
		memcpy(dist.data, &dists[i * 4], 24);
		bool neg = false;
		if (dist.data[2] >> 63)
		{
			neg = true;
			memset(((u8*)dist.data) + 24, 0xFF, 16);
			dist.Neg();
		}
		p = ec.MultiplyG_Fast(dist);
		if (neg)
			p.y.NegModP();
		if (i < KangCnt / 3)
			p = p;
		else
			p = ec.AddPoints(PntWild, p);
		if (!p.IsEqual(Pnt))
			res++;
	}
	free(kangs);
	free(dists);
	return res;
}

#endif

extern u32 gTotalErrors;

void RCGpuKang::EnqueueIter(int slot)
{
	TKparams kp = Kparams;
	kp.DPs_out = DPs_dev[slot];
	void* args[] = { &kp };

	cudaMemsetAsync(DPs_dev[slot], 0, 4, streamA);
	cudaMemsetAsync(Kparams.DPTable, 0, (u64)KangCnt * sizeof(u32), streamA);
	cudaMemsetAsync(Kparams.LoopedKangs, 0, 8, streamA);
	cudaMemsetAsync(Kparams.Reserved2, 0, (u64)Inv_DataSize, streamA);
	cudaEventRecord(eStart[slot], streamA);

	cudaStreamWaitEvent(streamInv, eStart[slot], 0);
	cuLaunchKernel(fnInv, sm_inv_cnt, 1, 1, BLOCK_SIZE, 1, 1, 0, (CUstream)streamInv, args, nullptr);
	cudaEventRecord(eInvDone[slot], streamInv);

	cuLaunchKernel(fnKA, Kparams.BlockCnt, 1, 1, Kparams.BlockSize, 1, 1, Kparams.KernelA_LDS_Size, (CUstream)streamA, args, nullptr);
	cudaStreamWaitEvent(streamA, eInvDone[slot], 0);

	cuLaunchKernel(fnKB, Kparams.BlockCnt, 1, 1, Kparams.BlockSize, 1, 1, Kparams.KernelB_LDS_Size, (CUstream)streamA, args, nullptr);
	CallGpuKernelC_Stream(kp, streamA);

	cudaMemcpyAsync(cnt_host[slot], DPs_dev[slot], 4, cudaMemcpyDeviceToHost, streamA);
	cudaEventRecord(eDone[slot], streamA);
}

//executes in separate thread
void RCGpuKang::Execute()
{
	cudaSetDevice(CudaIndex);

	if (!Start())
	{
		gTotalErrors++;
		return;
	}

	u64 pnt_cnt = (u64)KangCnt * (u64)stepCntRuntime;
	// Double-buffered 2-in-flight async GPU pipeline (ZERO host/GPU bubble!)
	double t_prev = now_sec();
	EnqueueIter(0);
	EnqueueIter(1);
	int cur = 0;

	while (!StopFlag)
	{
		cudaError_t err = cudaEventSynchronize(eDone[cur]);
		if (err != cudaSuccess) {
			printf("GPU %d sync failed: %s\r\n", CudaIndex, cudaGetErrorString(err));
			gTotalErrors++;
			break;
		}
		double t_now = now_sec();
		double dt_ms = (t_now - t_prev) * 1000.0;
		t_prev = t_now;
		if (dt_ms < 0.001) dt_ms = 0.001;

		int cnt = (int)(*cnt_host[cur]);
		if (cnt >= MAX_DP_CNT)
		{
			cnt = MAX_DP_CNT;
			printf("GPU %d, gpu DP buffer overflow, some points lost, increase DP value!\r\n", CudaIndex);
		}
		if (cnt > 0) {
			err = cudaMemcpyAsync(DPs_host[cur], DPs_dev[cur] + 4, (u64)cnt * GPU_DP_SIZE, cudaMemcpyDeviceToHost, streamDma);
			if (err != cudaSuccess) {
				gTotalErrors++;
				break;
			}
			cudaEventRecord(eDma[cur], streamDma);
			cudaEventSynchronize(eDma[cur]);
			AddPointsToList(DPs_host[cur], cnt, KangCnt, pnt_cnt, JumperInd);
		}

		// Slot `cur` is now 100% drained; immediately queue next GPU iteration into `cur`
		// while `cur ^ 1` is ALREADY crunching on the GPU!
		if (!StopFlag)
			EnqueueIter(cur);

		int cur_speed = (int)((double)pnt_cnt / (dt_ms * 1000.0));
		SpeedStats[cur_stats_ind] = cur_speed;
		cur_stats_ind = (cur_stats_ind + 1) % STATS_WND_SIZE;

		cur ^= 1;
	}

	// Cleanly drain the single remaining in-flight iteration on stop
	cudaEventSynchronize(eDone[cur]);
	cudaDeviceSynchronize();
	Release();
}

void RCGpuKang::ToRestartKangaroo(int KangInd)
{
	cr.Enter();
	lsToRestart.push_back(KangInd);
	cr.Leave();
}

int RCGpuKang::GetStatsSpeed()
{
	int res = SpeedStats[0];
	for (int i = 1; i < STATS_WND_SIZE; i++)
		res += SpeedStats[i];
	return res / STATS_WND_SIZE;
}

void RCGpuKang::Asm_CallGpuKernelAB()
{
	TCallKernelParams kp;

	strcpy(kp.kernel_name, "KernelA");
	kp.blockSize = Kparams.BlockSize;
	kp.blockCnt = Kparams.BlockCnt + sm_inv_cnt;
	kp.stream = NULL;
	kp.kernel_param_ptr = &Kparams;
	kp.kernel_param_size = sizeof(Kparams);
	kp.sharedSize = Kparams.KernelA_LDS_Size;
	cudaMemset(((u8*)Kparams.L2) + 96 * Kparams.KangCnt, 0, Inv_DataSize);
	if (!cc.CallKernel(kp))
		fprintf(stderr, "KernelA failed!");

	strcpy(kp.kernel_name, "KernelB");
	kp.blockCnt = Kparams.BlockCnt;
	kp.sharedSize = Kparams.KernelB_LDS_Size;
	if (!cc.CallKernel(kp))
		fprintf(stderr, "KernelB failed!");
}