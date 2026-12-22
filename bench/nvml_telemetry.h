#pragma once
// Lightweight PCI-Bus-ID-matched NVML telemetry sampler (dlopen, zero link dependency).
// Samples SM clock (MHz), board power (W), and GPU temperature (C) on a 20 ms
// background thread during the timed steady-state window without disturbing CUDA streams.
//
// Portability note (RD10 Front Z — dual-die B300 sm_103a): this sampler intentionally does NOT
// poll nvmlDeviceGetUtilizationRates().memory (`utilization.memory`); on dual-die B300 (76+72 SMs),
// NVML `utilization.memory` polls strictly the 76-SM Die_B and reads 0.0% even when Die_A is 100%
// saturated (3,609 GB/s), and jumps UPWARD on sub-32B HBM3e ECC-RMW writes. Never gate B300 idle
// detection or bandwidth sanity checks on NVML memory utilization.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <dlfcn.h>
#include <thread>
#include <vector>
#include <algorithm>
#include "cuda_runtime.h"

struct NvmlTelemetry {
    void* lib = nullptr;
    void* dev = nullptr;
    using fn_init_t  = int (*)();
    using fn_shut_t  = int (*)();
    using fn_pci_t   = int (*)(const char*, void**);
    using fn_clk_t   = int (*)(void*, unsigned int, unsigned int*);
    using fn_pwr_t   = int (*)(void*, unsigned int*);
    using fn_tmp_t   = int (*)(void*, unsigned int, unsigned int*);

    fn_init_t pInit = nullptr;
    fn_shut_t pShut = nullptr;
    fn_pci_t  pPci  = nullptr;
    fn_clk_t  pClk  = nullptr;
    fn_pwr_t  pPwr  = nullptr;
    fn_tmp_t  pTmp  = nullptr;

    std::atomic<bool> stop{false};
    std::thread worker;
    std::vector<double> clocks_mhz;
    std::vector<double> power_w;
    std::vector<double> temp_c;
    bool ok = false;

    bool init(const cudaDeviceProp& prop) {
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib) return false;
        pInit = (fn_init_t)dlsym(lib, "nvmlInit_v2");
        pShut = (fn_shut_t)dlsym(lib, "nvmlShutdown");
        pPci  = (fn_pci_t)dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2");
        pClk  = (fn_clk_t)dlsym(lib, "nvmlDeviceGetClockInfo");
        pPwr  = (fn_pwr_t)dlsym(lib, "nvmlDeviceGetPowerUsage");
        pTmp  = (fn_tmp_t)dlsym(lib, "nvmlDeviceGetTemperature");
        if (!pInit || !pShut || !pPci || !pClk || !pPwr || !pTmp) return false;
        if (pInit() != 0) return false;
        char bus[32];
        snprintf(bus, sizeof(bus), "%08x:%02x:%02x.0",
                 prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        if (pPci(bus, &dev) != 0) {
            pShut();
            return false;
        }
        ok = true;
        return true;
    }

    void start_sampling(int interval_ms = 20) {
        if (!ok) return;
        clocks_mhz.clear();
        power_w.clear();
        temp_c.clear();
        stop.store(false, std::memory_order_release);
        worker = std::thread([this, interval_ms]() {
            while (!stop.load(std::memory_order_acquire)) {
                unsigned int clk = 0, pwr_mw = 0, tmp = 0;
                if (pClk(dev, 1 /* NVML_CLOCK_SM */, &clk) == 0 && clk > 0)
                    clocks_mhz.push_back((double)clk);
                if (pPwr(dev, &pwr_mw) == 0 && pwr_mw > 0)
                    power_w.push_back((double)pwr_mw * 1e-3);
                if (pTmp(dev, 0 /* NVML_TEMPERATURE_GPU */, &tmp) == 0)
                    temp_c.push_back((double)tmp);
                std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
            }
        });
    }

    void stop_sampling() {
        if (!ok || !worker.joinable()) return;
        stop.store(true, std::memory_order_release);
        worker.join();
    }

    static double median_of(std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }

    static double mean_of(const std::vector<double>& v) {
        if (v.empty()) return 0.0;
        double s = 0.0;
        for (double x : v) s += x;
        return s / (double)v.size();
    }

    void print_summary(double gkeys_tot, double gkeys_a) const {
        if (!ok || clocks_mhz.empty() || power_w.empty()) return;
        double m_clk = mean_of(clocks_mhz), med_clk = median_of(clocks_mhz);
        double m_pwr = mean_of(power_w),    med_pwr = median_of(power_w);
        double m_tmp = temp_c.empty() ? 0.0 : mean_of(temp_c);
        double iso_tot = (med_clk > 0.0) ? (gkeys_tot * 1000.0 / med_clk) : 0.0;
        double iso_a   = (med_clk > 0.0) ? (gkeys_a   * 1000.0 / med_clk) : 0.0;
        double eff_w   = (med_pwr > 0.0) ? (gkeys_tot * 1000.0 / med_pwr) : 0.0;
        printf("TELEMETRY (%zu samples): SM=%.1f MHz (med %.0f) | Power=%.1f W (med %.1f) | Temp=%.1f C\n",
               clocks_mhz.size(), m_clk, med_clk, m_pwr, med_pwr, m_tmp);
        printf("ISO-CLOCK: Total=%.4f MKeys/s/MHz | A-only=%.4f MKeys/s/MHz | Eff=%.2f MKeys/s/W\n",
               iso_tot, iso_a, eff_w);
    }

    ~NvmlTelemetry() {
        stop_sampling();
        if (ok && pShut) pShut();
        if (lib) dlclose(lib);
    }
};
