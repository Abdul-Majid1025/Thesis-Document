#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>
#include <chrono>
#include <cstdlib>

#define NPRONY 2
#define NSTATEV (6 * NPRONY)
#define REPORT_EVERY 100000ULL

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

static unsigned long long g_vumatCalls = 0;
static unsigned long long g_successfulCalls = 0;
static unsigned long long g_failedCalls = 0;
static unsigned long long g_lastReportedCall = 0;
static double g_totalAllocationSeconds = 0.0;
static double g_totalH2DSeconds = 0.0;
static double g_totalKernelSeconds = 0.0;
static double g_totalD2HSeconds = 0.0;
static double g_totalFreeSeconds = 0.0;
static double g_totalFunctionSeconds = 0.0;
static int g_lastNblock = 0;
static double g_lastAllocationSeconds = 0.0;
static double g_lastH2DSeconds = 0.0;
static double g_lastKernelSeconds = 0.0;
static double g_lastD2HSeconds = 0.0;
static double g_lastFreeSeconds = 0.0;
static double g_lastFunctionSeconds = 0.0;
static bool g_exitHandlerRegistered = false;

static bool checkCuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", operation, cudaGetErrorString(status));
        fflush(stderr);
        return false;
    }
    return true;
}

static bool allocateDeviceBuffer(double **pointer, size_t bytes, const char *name) {
    *pointer = nullptr;
    const cudaError_t status = cudaMalloc(reinterpret_cast<void **>(pointer), bytes);
    if (status != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed for %s: %s\n", name, cudaGetErrorString(status));
        fflush(stderr);
        return false;
    }
    return true;
}

static bool copyHostToDevice(void *deviceDestination, const void *hostSource, size_t bytes, const char *name) {
    const cudaError_t status = cudaMemcpy(deviceDestination, hostSource, bytes, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
        fprintf(stderr, "Host-to-device copy failed for %s: %s\n", name, cudaGetErrorString(status));
        fflush(stderr);
        return false;
    }
    return true;
}

static bool copyDeviceToHost(void *hostDestination, const void *deviceSource, size_t bytes, const char *name) {
    const cudaError_t status = cudaMemcpy(hostDestination, deviceSource, bytes, cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) {
        fprintf(stderr, "Device-to-host copy failed for %s: %s\n", name, cudaGetErrorString(status));
        fflush(stderr);
        return false;
    }
    return true;
}

static void freeDeviceBuffer(double *pointer, const char *name) {
    if (pointer != nullptr) {
        const cudaError_t status = cudaFree(pointer);
        if (status != cudaSuccess) {
            fprintf(stderr, "cudaFree failed for %s: %s\n", name, cudaGetErrorString(status));
            fflush(stderr);
        }
    }
}

static bool g_finalTimingReportWritten = false;

static void printTimingReport(bool finalReport) {
    if (g_vumatCalls == 0 || (finalReport && g_finalTimingReportWritten))
        return;

    const double calls = static_cast<double>(g_vumatCalls);
    const double totalMeasured =
        g_totalAllocationSeconds + g_totalH2DSeconds + g_totalKernelSeconds + g_totalD2HSeconds + g_totalFreeSeconds;
    const double otherSeconds = g_totalFunctionSeconds - totalMeasured;

    printf("\n============================================================\n");
    printf("GPU VUMAT Version 0 (unoptimized baseline): %s\n", finalReport ? "final report" : "progress checkpoint");
    printf("VUMAT calls measured: %llu (successful: %llu, failed: %llu)\n", g_vumatCalls, g_successfulCalls, g_failedCalls);
    printf("Last nblock: %d\n", g_lastNblock);

    printf("\nLast-call timing:\n");
    printf("  Device memory allocation: %10.6f s (%10.3f us)\n", g_lastAllocationSeconds, g_lastAllocationSeconds * 1.0e6);
    printf("  Host-to-device transfers: %10.6f s (%10.3f us)\n", g_lastH2DSeconds, g_lastH2DSeconds * 1.0e6);
    printf("  Kernel launch to completion: %9.6f s (%10.3f us)\n", g_lastKernelSeconds, g_lastKernelSeconds * 1.0e6);
    printf("  Device-to-host transfers: %10.6f s (%10.3f us)\n", g_lastD2HSeconds, g_lastD2HSeconds * 1.0e6);
    printf("  Device memory deallocation: %9.6f s (%10.3f us)\n", g_lastFreeSeconds, g_lastFreeSeconds * 1.0e6);
    printf("  Total VUMAT function time: %10.6f s (%10.3f us)\n", g_lastFunctionSeconds, g_lastFunctionSeconds * 1.0e6);

    printf("\nCumulative timing:\n");
    printf("  Device memory allocation: %12.6f s, average %10.3f us/call\n", g_totalAllocationSeconds,
           g_totalAllocationSeconds * 1.0e6 / calls);
    printf("  Host-to-device transfers: %12.6f s, average %10.3f us/call\n", g_totalH2DSeconds, g_totalH2DSeconds * 1.0e6 / calls);
    printf("  Kernel launch to completion: %10.6f s, average %10.3f us/call\n", g_totalKernelSeconds, g_totalKernelSeconds * 1.0e6 / calls);
    printf("  Device-to-host transfers: %10.6f s, average %10.3f us/call\n", g_totalD2HSeconds, g_totalD2HSeconds * 1.0e6 / calls);
    printf("  Device memory deallocation: %10.6f s, average %10.3f us/call\n", g_totalFreeSeconds, g_totalFreeSeconds * 1.0e6 / calls);
    printf("  Other host-side work:      %10.6f s, average %10.3f us/call\n", otherSeconds, otherSeconds * 1.0e6 / calls);
    printf("  Total function time:       %10.6f s, average %10.3f us/call\n", g_totalFunctionSeconds,
           g_totalFunctionSeconds * 1.0e6 / calls);
    printf("  Sum of measured stages:    %10.6f s\n", totalMeasured);
    printf("============================================================\n");
    fflush(stdout);

    if (finalReport)
        g_finalTimingReportWritten = true;
}

static void printFinalTimingReport() {

    printTimingReport(true);
}

static void recordCallTiming(int nblock, double allocationSeconds, double h2dSeconds, double kernelSeconds, double d2hSeconds,
                             double freeSeconds, double functionSeconds, bool successful) {
    ++g_vumatCalls;
    if (successful)
        ++g_successfulCalls;
    else
        ++g_failedCalls;

    g_totalAllocationSeconds += allocationSeconds;
    g_totalH2DSeconds += h2dSeconds;
    g_totalKernelSeconds += kernelSeconds;
    g_totalD2HSeconds += d2hSeconds;
    g_totalFreeSeconds += freeSeconds;
    g_totalFunctionSeconds += functionSeconds;

    g_lastNblock = nblock;
    g_lastAllocationSeconds = allocationSeconds;
    g_lastH2DSeconds = h2dSeconds;
    g_lastKernelSeconds = kernelSeconds;
    g_lastD2HSeconds = d2hSeconds;
    g_lastFreeSeconds = freeSeconds;
    g_lastFunctionSeconds = functionSeconds;

    if (g_vumatCalls == 1 || (g_vumatCalls % REPORT_EVERY) == 0)
        printTimingReport(false);
}

__global__ void viscoelasticKernel(int nblock, const double *scalars, const double *Gi, const double *tauP, const double *strainInc,
                                   const double *stressOld, double *stressNew, const double *stateOld, double *stateNew,
                                   const double *enerInternOld, double *enerInternNew, const double *enerInelasOld, double *enerInelasNew) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= nblock)
        return;

    const double dt = scalars[0];
    const double G_inf = scalars[1];
    const double K_inf = scalars[2];

    const double rmult[6] = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};

    double e[6];
    for (int j = 0; j < 6; ++j)
        e[j] = strainInc[i + j * nblock];

    const double trace = e[0] + e[1] + e[2];

    double devStrainInc[6];
    devStrainInc[0] = e[0] - trace / 3.0;
    devStrainInc[1] = e[1] - trace / 3.0;
    devStrainInc[2] = e[2] - trace / 3.0;
    devStrainInc[3] = e[3];
    devStrainInc[4] = e[4];
    devStrainInc[5] = e[5];

    double dSvisc[6];
    for (int j = 0; j < 6; ++j)
        dSvisc[j] = 0.0;

    for (int k = 0; k < NPRONY; ++k) {
        double expTerm;
        double coeff;

        if (dt > 0.0) {
            const double ratio = dt / tauP[k];
            expTerm = exp(-ratio);

            if (ratio > 1.0e-6) {
                coeff = (tauP[k] / dt) * (1.0 - expTerm);
            } else {
                coeff = 1.0 - ratio / 2.0 + ratio * ratio / 6.0;
            }
        } else {
            expTerm = 1.0;
            coeff = 1.0;
        }

        for (int j = 0; j < 6; ++j) {
            const int stateIdx = i + (6 * k + j) * nblock;
            const double h_old = stateOld[stateIdx];
            const double h_new = expTerm * h_old + rmult[j] * Gi[k] * coeff * devStrainInc[j];

            stateNew[stateIdx] = h_new;
            dSvisc[j] += h_new - h_old;
        }
    }

    double dS[6];
    for (int j = 0; j < 6; ++j) {
        dS[j] = rmult[j] * G_inf * devStrainInc[j] + dSvisc[j];
    }

    const double dp = K_inf * trace;

    double sOld[6];
    double sNew[6];
    for (int j = 0; j < 6; ++j)
        sOld[j] = stressOld[i + j * nblock];

    sNew[0] = sOld[0] + dS[0] + dp;
    sNew[1] = sOld[1] + dS[1] + dp;
    sNew[2] = sOld[2] + dS[2] + dp;
    sNew[3] = sOld[3] + dS[3];
    sNew[4] = sOld[4] + dS[4];
    sNew[5] = sOld[5] + dS[5];

    for (int j = 0; j < 6; ++j)
        stressNew[i + j * nblock] = sNew[j];

    double sEnerInc = 0.0;
    for (int j = 0; j < 6; ++j) {
        sEnerInc += 0.5 * (sOld[j] + sNew[j]) * e[j];
    }

    enerInternNew[i] = enerInternOld[i] + sEnerInc;
    enerInelasNew[i] = enerInelasOld[i];
}

extern "C" void gpu_viscoelastic_material(int nblock, int nprops, double dt, const double *props, const double *strainInc,
                                          const double *stressOld, double *stressNew, const double *stateOld, double *stateNew,
                                          const double *enerInternOld, double *enerInternNew, const double *enerInelasOld,
                                          double *enerInelasNew) {
    const Clock::time_point functionStart = Clock::now();

    if (!g_exitHandlerRegistered) {
        if (std::atexit(printFinalTimingReport) == 0)
            g_exitHandlerRegistered = true;
        else {
            fprintf(stderr, "GPU VUMAT V0: could not register final timing report.\n");
            fflush(stderr);
        }
    }

    double *d_scalars = nullptr;
    double *d_Gi = nullptr;
    double *d_tauP = nullptr;
    double *d_strainInc = nullptr;
    double *d_stressOld = nullptr;
    double *d_stateOld = nullptr;
    double *d_enerInternOld = nullptr;
    double *d_enerInelasOld = nullptr;
    double *d_stressNew = nullptr;
    double *d_stateNew = nullptr;
    double *d_enerInternNew = nullptr;
    double *d_enerInelasNew = nullptr;

    double allocationSeconds = 0.0;
    double h2dSeconds = 0.0;
    double kernelSeconds = 0.0;
    double d2hSeconds = 0.0;
    double freeSeconds = 0.0;

    if (nblock <= 0 || nprops < 2 + 2 * NPRONY) {
        fprintf(stderr, "gpu_viscoelastic_material V0: invalid input (nblock=%d, nprops=%d)\n", nblock, nprops);
        fflush(stderr);
        return;
    }

    const double E_inf = props[0];
    const double nu_inf = props[1];
    const double G_inf = E_inf / (2.0 * (1.0 + nu_inf));
    const double K_inf = E_inf / (3.0 * (1.0 - 2.0 * nu_inf));

    double gP[NPRONY];
    double tauP_h[NPRONY];
    double Gi_h[NPRONY];
    double sumG = 0.0;

    for (int k = 0; k < NPRONY; ++k) {
        gP[k] = props[2 + 2 * k];
        tauP_h[k] = props[3 + 2 * k];
        sumG += gP[k];
    }

    const double G0 = G_inf / (1.0 - sumG);
    for (int k = 0; k < NPRONY; ++k)
        Gi_h[k] = gP[k] * G0;

    const double scalars_h[3] = {dt, G_inf, K_inf};

    const size_t strainBytes = sizeof(double) * static_cast<size_t>(nblock) * 6;
    const size_t stateBytes = sizeof(double) * static_cast<size_t>(nblock) * NSTATEV;
    const size_t energyBytes = sizeof(double) * static_cast<size_t>(nblock);
    const size_t scalarBytes = sizeof(double) * 3;
    const size_t pronyBytes = sizeof(double) * NPRONY;

    Clock::time_point stageStart = Clock::now();
    bool allocationOK = true;

    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_scalars, scalarBytes, "d_scalars");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_Gi, pronyBytes, "d_Gi");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_tauP, pronyBytes, "d_tauP");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_strainInc, strainBytes, "d_strainInc");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_stressOld, strainBytes, "d_stressOld");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_stateOld, stateBytes, "d_stateOld");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_enerInternOld, energyBytes, "d_enerInternOld");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_enerInelasOld, energyBytes, "d_enerInelasOld");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_stressNew, strainBytes, "d_stressNew");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_stateNew, stateBytes, "d_stateNew");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_enerInternNew, energyBytes, "d_enerInternNew");
    if (allocationOK)
        allocationOK = allocateDeviceBuffer(&d_enerInelasNew, energyBytes, "d_enerInelasNew");

    allocationSeconds = Seconds(Clock::now() - stageStart).count();

    if (!allocationOK) {
        stageStart = Clock::now();
        freeDeviceBuffer(d_scalars, "d_scalars");
        freeDeviceBuffer(d_Gi, "d_Gi");
        freeDeviceBuffer(d_tauP, "d_tauP");
        freeDeviceBuffer(d_strainInc, "d_strainInc");
        freeDeviceBuffer(d_stressOld, "d_stressOld");
        freeDeviceBuffer(d_stateOld, "d_stateOld");
        freeDeviceBuffer(d_enerInternOld, "d_enerInternOld");
        freeDeviceBuffer(d_enerInelasOld, "d_enerInelasOld");
        freeDeviceBuffer(d_stressNew, "d_stressNew");
        freeDeviceBuffer(d_stateNew, "d_stateNew");
        freeDeviceBuffer(d_enerInternNew, "d_enerInternNew");
        freeDeviceBuffer(d_enerInelasNew, "d_enerInelasNew");
        freeSeconds = Seconds(Clock::now() - stageStart).count();
        const double functionSeconds = Seconds(Clock::now() - functionStart).count();
        recordCallTiming(nblock, allocationSeconds, h2dSeconds, kernelSeconds, d2hSeconds, freeSeconds, functionSeconds, false);
        return;
    }

    stageStart = Clock::now();
    bool h2dOK = true;

    if (h2dOK)
        h2dOK = copyHostToDevice(d_scalars, scalars_h, scalarBytes, "scalars");
    if (h2dOK)
        h2dOK = copyHostToDevice(d_Gi, Gi_h, pronyBytes, "Gi");
    if (h2dOK)
        h2dOK = copyHostToDevice(d_tauP, tauP_h, pronyBytes, "tauP");
    if (h2dOK)
        h2dOK = copyHostToDevice(d_strainInc, strainInc, strainBytes, "strainInc");
    if (h2dOK)
        h2dOK = copyHostToDevice(d_stressOld, stressOld, strainBytes, "stressOld");
    if (h2dOK)
        h2dOK = copyHostToDevice(d_stateOld, stateOld, stateBytes, "stateOld");
    if (h2dOK)
        h2dOK = copyHostToDevice(d_enerInternOld, enerInternOld, energyBytes, "enerInternOld");
    if (h2dOK)
        h2dOK = copyHostToDevice(d_enerInelasOld, enerInelasOld, energyBytes, "enerInelasOld");

    h2dSeconds = Seconds(Clock::now() - stageStart).count();
    bool executionOK = h2dOK;

    if (executionOK) {
        const int threads = 256;
        const int blocks = (nblock + threads - 1) / threads;

        bool kernelOK = checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize before kernel");
        if (kernelOK) {
            stageStart = Clock::now();

            viscoelasticKernel<<<blocks, threads>>>(nblock, d_scalars, d_Gi, d_tauP, d_strainInc, d_stressOld, d_stressNew, d_stateOld,
                                                    d_stateNew, d_enerInternOld, d_enerInternNew, d_enerInelasOld, d_enerInelasNew);

            kernelOK = checkCuda(cudaGetLastError(), "viscoelasticKernel launch");
            if (kernelOK)
                kernelOK = checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize after kernel");

            kernelSeconds = Seconds(Clock::now() - stageStart).count();
            executionOK = kernelOK;
        } else {
            executionOK = false;
        }

        if (executionOK) {

            stageStart = Clock::now();
            bool d2hOK = true;

            if (d2hOK)
                d2hOK = copyDeviceToHost(stressNew, d_stressNew, strainBytes, "stressNew");
            if (d2hOK)
                d2hOK = copyDeviceToHost(stateNew, d_stateNew, stateBytes, "stateNew");
            if (d2hOK)
                d2hOK = copyDeviceToHost(enerInternNew, d_enerInternNew, energyBytes, "enerInternNew");
            if (d2hOK)
                d2hOK = copyDeviceToHost(enerInelasNew, d_enerInelasNew, energyBytes, "enerInelasNew");

            d2hSeconds = Seconds(Clock::now() - stageStart).count();
            executionOK = d2hOK;
        }
    }

    stageStart = Clock::now();
    freeDeviceBuffer(d_scalars, "d_scalars");
    freeDeviceBuffer(d_Gi, "d_Gi");
    freeDeviceBuffer(d_tauP, "d_tauP");
    freeDeviceBuffer(d_strainInc, "d_strainInc");
    freeDeviceBuffer(d_stressOld, "d_stressOld");
    freeDeviceBuffer(d_stateOld, "d_stateOld");
    freeDeviceBuffer(d_enerInternOld, "d_enerInternOld");
    freeDeviceBuffer(d_enerInelasOld, "d_enerInelasOld");
    freeDeviceBuffer(d_stressNew, "d_stressNew");
    freeDeviceBuffer(d_stateNew, "d_stateNew");
    freeDeviceBuffer(d_enerInternNew, "d_enerInternNew");
    freeDeviceBuffer(d_enerInelasNew, "d_enerInelasNew");
    freeSeconds = Seconds(Clock::now() - stageStart).count();

    const double functionSeconds = Seconds(Clock::now() - functionStart).count();

    recordCallTiming(nblock, allocationSeconds, h2dSeconds, kernelSeconds, d2hSeconds, freeSeconds, functionSeconds, executionOK);

    if (!executionOK) {
        fprintf(stderr, "GPU VUMAT Version 0: call %llu failed; partial timing data was recorded.\n", g_vumatCalls);
        fflush(stderr);
    }
}

extern "C" void gpu_viscoelastic_material_cleanup() {
    printFinalTimingReport();
}
