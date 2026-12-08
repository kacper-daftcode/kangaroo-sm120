#include "defs.h"
#include "cuda_runtime.h"
#include "cuda.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

static CUmodule gCoreMod = nullptr;
static CUfunction gFnGen = nullptr;
static CUfunction gFnC = nullptr;

static std::string resolveCorePath(const char* name) {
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

static void checkCu(CUresult r, const char* msg) {
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(r, &s);
        fprintf(stderr, "CUDA driver error at %s: %d (%s)\n", msg, (int)r, s ? s : "?");
        exit(1);
    }
}

static void ensureCoreLoaded() {
    if (gCoreMod) return;
    std::string p = resolveCorePath("core_trackB_sm120.cubin");
    checkCu(cuModuleLoad(&gCoreMod, p.c_str()), "cuModuleLoad core_trackB_sm120.cubin");
    checkCu(cuModuleGetFunction(&gFnGen, gCoreMod, "KernelGen"), "KernelGen");
    checkCu(cuModuleGetFunction(&gFnC, gCoreMod, "KernelC"), "KernelC");
}

cudaError_t cuSetGpuParams(TKparams Kparams, u64* _jmp2_table) {
    (void)_jmp2_table;
    ensureCoreLoaded();
    checkCu(cuFuncSetAttribute(gFnC, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, Kparams.KernelC_LDS_Size), "attr C");
    return cudaSuccess;
}

void CallGpuKernelGen(TKparams Kparams) {
    ensureCoreLoaded();
    void* args[] = { &Kparams };
    checkCu(cuLaunchKernel(gFnGen, Kparams.BlockCnt, 1, 1, Kparams.BlockSize, 1, 1, 0, nullptr, args, nullptr), "launch Gen");
}

void CallGpuKernelA(TKparams Kparams) { (void)Kparams; }
void CallGpuKernelB(TKparams Kparams) { (void)Kparams; }

void CallGpuKernelC(TKparams Kparams) {
    ensureCoreLoaded();
    void* args[] = { &Kparams };
    checkCu(cuLaunchKernel(gFnC, Kparams.BlockCnt, 1, 1, Kparams.BlockSize, 1, 1, Kparams.KernelC_LDS_Size, nullptr, args, nullptr), "launch C");
}

void CallGpuKernelC_Stream(TKparams Kparams, cudaStream_t stream) {
    ensureCoreLoaded();
    void* args[] = { &Kparams };
    checkCu(cuLaunchKernel(gFnC, Kparams.BlockCnt, 1, 1, Kparams.BlockSize, 1, 1, Kparams.KernelC_LDS_Size, (CUstream)stream, args, nullptr), "launch C stream");
}
