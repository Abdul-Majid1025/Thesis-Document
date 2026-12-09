#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>
#include <chrono>
#include <cstdlib>
#include <cstring>

#define NPRONY 2
#define NSTRESS 6
#define NSTATEV (NSTRESS * NPRONY)

static double *dInput = nullptr;
static double *dOutput = nullptr;
static double *hInput = nullptr;
static double *hOutput = nullptr;

static size_t dInputCapacity = 0;
static size_t dOutputCapacity = 0;
static size_t hInputCapacity = 0;
static size_t hOutputCapacity = 0;

static double *hStrainIncrement = nullptr;
static double *dStrainIncrement = nullptr;
static double *hStressOld = nullptr;
static double *dStressOld = nullptr;
static double *hStateOld = nullptr;
static double *dStateOld = nullptr;
static double *hInternalEnergyOld = nullptr;
static double *dInternalEnergyOld = nullptr;
static double *hInelasticEnergyOld = nullptr;
static double *dInelasticEnergyOld = nullptr;
static double *hShearModuli = nullptr;
static double *dShearModuli = nullptr;
static double *hRelaxationTimes = nullptr;
static double *dRelaxationTimes = nullptr;

static double *hStressNew = nullptr;
static double *dStressNew = nullptr;
static double *hStateNew = nullptr;
static double *dStateNew = nullptr;
static double *hInternalEnergyNew = nullptr;
static double *dInternalEnergyNew = nullptr;
static double *hInelasticEnergyNew = nullptr;
static double *dInelasticEnergyNew = nullptr;

static double totalHostToDeviceSeconds = 0.0;
static double totalDeviceToHostSeconds = 0.0;
static double totalDeviceAllocationSeconds = 0.0;
static double totalPinnedHostAllocationSeconds = 0.0;
static unsigned long long deviceAllocationCount = 0;
static unsigned long long pinnedHostAllocationCount = 0;
static unsigned long long transferCallCount = 0;
static bool finalTimingReportWritten = false;
static const unsigned long long timingReportInterval = 100000;

static bool checkCuda(cudaError_t error, const char *operation, const char *file, int line) {
    if (error == cudaSuccess)
        return true;

    fprintf(stderr, "CUDA error at %s:%d while calling %s: %s\n", file, line, operation, cudaGetErrorString(error));
    fflush(stderr);
    return false;
}

#define CUDA_CHECK(call) checkCuda((call), #call, __FILE__, __LINE__)

static void printTransferTiming(bool finalReport) {
    if ((transferCallCount == 0 && deviceAllocationCount == 0 && pinnedHostAllocationCount == 0) ||
        (finalReport && finalTimingReportWritten))
        return;

    printf("\nGPU memory-allocation timing %s\n", finalReport ? "(final report)" : "(progress checkpoint)");
    printf("Device memory (cudaMalloc): %llu allocations, %.9f s total, %.3f us per allocation\n", deviceAllocationCount,
           totalDeviceAllocationSeconds, deviceAllocationCount > 0 ? totalDeviceAllocationSeconds * 1.0e6 / deviceAllocationCount : 0.0);
    printf("Pinned host memory (cudaMallocHost): %llu allocations, %.9f s total, %.3f us per allocation\n", pinnedHostAllocationCount,
           totalPinnedHostAllocationSeconds,
           pinnedHostAllocationCount > 0 ? totalPinnedHostAllocationSeconds * 1.0e6 / pinnedHostAllocationCount : 0.0);
    printf("Total allocation time: %.9f s\n", totalDeviceAllocationSeconds + totalPinnedHostAllocationSeconds);

    if (transferCallCount > 0) {
        const double averageHostToDeviceUs = totalHostToDeviceSeconds * 1.0e6 / transferCallCount;
        const double averageDeviceToHostUs = totalDeviceToHostSeconds * 1.0e6 / transferCallCount;

        printf("\nGPU data-transfer timing %s\n", finalReport ? "(final report)" : "(progress checkpoint)");
        printf("VUMAT calls measured: %llu\n", transferCallCount);
        printf("Host-to-device: %.9f s total, %.3f us per call\n", totalHostToDeviceSeconds, averageHostToDeviceUs);
        printf("Device-to-host: %.9f s total, %.3f us per call\n", totalDeviceToHostSeconds, averageDeviceToHostUs);
    }
    fflush(stdout);

    if (finalReport)
        finalTimingReportWritten = true;
}

static void printFinalTransferTiming() {
    printTransferTiming(true);
}

static void freeDataBuffers() {
    if (dInput != nullptr) {
        CUDA_CHECK(cudaFree(dInput));
        dInput = nullptr;
    }
    if (dOutput != nullptr) {
        CUDA_CHECK(cudaFree(dOutput));
        dOutput = nullptr;
    }
    if (hInput != nullptr) {
        CUDA_CHECK(cudaFreeHost(hInput));
        hInput = nullptr;
    }
    if (hOutput != nullptr) {
        CUDA_CHECK(cudaFreeHost(hOutput));
        hOutput = nullptr;
    }

    dInputCapacity = 0;
    dOutputCapacity = 0;
    hInputCapacity = 0;
    hOutputCapacity = 0;
}

static bool allocateDeviceBuffer(double **buffer, size_t &capacity, size_t requiredBytes) {
    if (capacity >= requiredBytes)
        return true;

    if (*buffer != nullptr) {
        if (!CUDA_CHECK(cudaFree(*buffer)))
            return false;
        *buffer = nullptr;
        capacity = 0;
    }

    const auto allocationStart = std::chrono::steady_clock::now();
    if (!CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(buffer), requiredBytes)))
        return false;
    const auto allocationEnd = std::chrono::steady_clock::now();

    totalDeviceAllocationSeconds += std::chrono::duration<double>(allocationEnd - allocationStart).count();
    ++deviceAllocationCount;

    capacity = requiredBytes;
    return true;
}

static bool allocatePinnedHostBuffer(double **buffer, size_t &capacity, size_t requiredBytes) {
    if (capacity >= requiredBytes)
        return true;

    if (*buffer != nullptr) {
        if (!CUDA_CHECK(cudaFreeHost(*buffer)))
            return false;
        *buffer = nullptr;
        capacity = 0;
    }

    const auto allocationStart = std::chrono::steady_clock::now();
    if (!CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(buffer), requiredBytes)))
        return false;
    const auto allocationEnd = std::chrono::steady_clock::now();

    totalPinnedHostAllocationSeconds += std::chrono::duration<double>(allocationEnd - allocationStart).count();
    ++pinnedHostAllocationCount;

    capacity = requiredBytes;
    return true;
}

static bool allocateBuffers(size_t inputBytes, size_t outputBytes) {
    return allocateDeviceBuffer(&dInput, dInputCapacity, inputBytes) && allocateDeviceBuffer(&dOutput, dOutputCapacity, outputBytes) &&
           allocatePinnedHostBuffer(&hInput, hInputCapacity, inputBytes) &&
           allocatePinnedHostBuffer(&hOutput, hOutputCapacity, outputBytes);
}

static void layoutPointers(size_t strainBytes, size_t stateBytes, size_t energyBytes) {
    size_t offset = 0;

    hStrainIncrement = reinterpret_cast<double *>(reinterpret_cast<char *>(hInput) + offset);
    dStrainIncrement = reinterpret_cast<double *>(reinterpret_cast<char *>(dInput) + offset);
    offset += strainBytes;

    hStressOld = reinterpret_cast<double *>(reinterpret_cast<char *>(hInput) + offset);
    dStressOld = reinterpret_cast<double *>(reinterpret_cast<char *>(dInput) + offset);
    offset += strainBytes;

    hStateOld = reinterpret_cast<double *>(reinterpret_cast<char *>(hInput) + offset);
    dStateOld = reinterpret_cast<double *>(reinterpret_cast<char *>(dInput) + offset);
    offset += stateBytes;

    hInternalEnergyOld = reinterpret_cast<double *>(reinterpret_cast<char *>(hInput) + offset);
    dInternalEnergyOld = reinterpret_cast<double *>(reinterpret_cast<char *>(dInput) + offset);
    offset += energyBytes;

    hInelasticEnergyOld = reinterpret_cast<double *>(reinterpret_cast<char *>(hInput) + offset);
    dInelasticEnergyOld = reinterpret_cast<double *>(reinterpret_cast<char *>(dInput) + offset);
    offset += energyBytes;

    hShearModuli = reinterpret_cast<double *>(reinterpret_cast<char *>(hInput) + offset);
    dShearModuli = reinterpret_cast<double *>(reinterpret_cast<char *>(dInput) + offset);
    offset += NPRONY * sizeof(double);

    hRelaxationTimes = reinterpret_cast<double *>(reinterpret_cast<char *>(hInput) + offset);
    dRelaxationTimes = reinterpret_cast<double *>(reinterpret_cast<char *>(dInput) + offset);

    offset = 0;

    hStressNew = reinterpret_cast<double *>(reinterpret_cast<char *>(hOutput) + offset);
    dStressNew = reinterpret_cast<double *>(reinterpret_cast<char *>(dOutput) + offset);
    offset += strainBytes;

    hStateNew = reinterpret_cast<double *>(reinterpret_cast<char *>(hOutput) + offset);
    dStateNew = reinterpret_cast<double *>(reinterpret_cast<char *>(dOutput) + offset);
    offset += stateBytes;

    hInternalEnergyNew = reinterpret_cast<double *>(reinterpret_cast<char *>(hOutput) + offset);
    dInternalEnergyNew = reinterpret_cast<double *>(reinterpret_cast<char *>(dOutput) + offset);
    offset += energyBytes;

    hInelasticEnergyNew = reinterpret_cast<double *>(reinterpret_cast<char *>(hOutput) + offset);
    dInelasticEnergyNew = reinterpret_cast<double *>(reinterpret_cast<char *>(dOutput) + offset);
}

static size_t combinedInputBytes(size_t strainBytes, size_t stateBytes, size_t energyBytes) {
    return 2 * strainBytes + stateBytes + 2 * energyBytes + 2 * NPRONY * sizeof(double);
}

static size_t combinedOutputBytes(size_t strainBytes, size_t stateBytes, size_t energyBytes) {
    return strainBytes + stateBytes + 2 * energyBytes;
}

__global__ void updateViscoelasticMaterial(int nblock, double dt, double shearModulus, double bulkModulus, const double *shearModuli,
                                           const double *relaxationTimes, const double *strainIncrement, const double *stressOld,
                                           double *stressNew, const double *stateOld, double *stateNew, const double *internalEnergyOld,
                                           double *internalEnergyNew, const double *inelasticEnergyOld, double *inelasticEnergyNew) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;

    if (point >= nblock)
        return;

    const double multipliers[NSTRESS] = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};

    double strain[NSTRESS];
    double stress[NSTRESS];
    double stressIncrement[NSTRESS];
    double viscousStressIncrement[NSTRESS] = {0.0};

    for (int component = 0; component < NSTRESS; ++component) {
        strain[component] = strainIncrement[point + component * nblock];

        stress[component] = stressOld[point + component * nblock];
    }

    const double trace = strain[0] + strain[1] + strain[2];

    const double deviatoricStrain[NSTRESS] = {
        strain[0] - trace / 3.0, strain[1] - trace / 3.0, strain[2] - trace / 3.0, strain[3], strain[4], strain[5]};

    for (int term = 0; term < NPRONY; ++term) {
        const double ratio = dt > 0.0 ? dt / relaxationTimes[term] : 0.0;

        const double decay = dt > 0.0 ? exp(-ratio) : 1.0;

        const double coefficient = ratio > 1.0e-6 ? (1.0 - decay) / ratio : 1.0 - ratio / 2.0 + ratio * ratio / 6.0;

        for (int component = 0; component < NSTRESS; ++component) {
            const int stateIndex = point + (term * NSTRESS + component) * nblock;

            const double oldHistory = stateOld[stateIndex];

            const double newHistory =
                decay * oldHistory + multipliers[component] * shearModuli[term] * coefficient * deviatoricStrain[component];

            stateNew[stateIndex] = newHistory;

            viscousStressIncrement[component] += newHistory - oldHistory;
        }
    }

    for (int component = 0; component < NSTRESS; ++component) {
        stressIncrement[component] =
            multipliers[component] * shearModulus * deviatoricStrain[component] + viscousStressIncrement[component];
    }

    const double pressureIncrement = bulkModulus * trace;

    stressIncrement[0] += pressureIncrement;
    stressIncrement[1] += pressureIncrement;
    stressIncrement[2] += pressureIncrement;

    double internalEnergyIncrement = 0.0;

    for (int component = 0; component < NSTRESS; ++component) {
        const double updatedStress = stress[component] + stressIncrement[component];

        stressNew[point + component * nblock] = updatedStress;

        internalEnergyIncrement += 0.5 * (stress[component] + updatedStress) * strain[component];
    }

    internalEnergyNew[point] = internalEnergyOld[point] + internalEnergyIncrement;

    inelasticEnergyNew[point] = inelasticEnergyOld[point];
}

extern "C" void gpu_viscoelastic_material(int nblock, int nprops, double dt, const double *props, const double *strainInc,
                                          const double *stressOld, double *stressNew, const double *stateOld, double *stateNew,
                                          const double *enerInternOld, double *enerInternNew, const double *enerInelasOld,
                                          double *enerInelasNew) {
    static bool timingHandlerRegistered = false;

    if (!timingHandlerRegistered) {
        std::atexit(printFinalTransferTiming);
        timingHandlerRegistered = true;
    }

    if (nblock <= 0)
        return;

    if (nprops < 2 + 2 * NPRONY) {
        fprintf(stderr, "gpu_viscoelastic_material: nprops=%d is too small; need at least %d\n", nprops, 2 + 2 * NPRONY);
        fflush(stderr);
        return;
    }

    const double youngsModulus = props[0];
    const double poissonRatio = props[1];

    const double shearModulus = youngsModulus / (2.0 * (1.0 + poissonRatio));
    const double bulkModulus = youngsModulus / (3.0 * (1.0 - 2.0 * poissonRatio));

    double pronyCoefficients[NPRONY];
    double relaxationTimes[NPRONY];
    double shearModuli[NPRONY];
    double pronySum = 0.0;

    for (int term = 0; term < NPRONY; ++term) {
        pronyCoefficients[term] = props[2 + 2 * term];
        relaxationTimes[term] = props[3 + 2 * term];
        pronySum += pronyCoefficients[term];
    }

    const double instantaneousShearModulus = shearModulus / (1.0 - pronySum);

    for (int term = 0; term < NPRONY; ++term) {
        shearModuli[term] = pronyCoefficients[term] * instantaneousShearModulus;
    }

    const size_t stressBytes = static_cast<size_t>(nblock) * NSTRESS * sizeof(double);
    const size_t stateBytes = static_cast<size_t>(nblock) * NSTATEV * sizeof(double);
    const size_t energyBytes = static_cast<size_t>(nblock) * sizeof(double);

    const size_t inputBytes = combinedInputBytes(stressBytes, stateBytes, energyBytes);
    const size_t outputBytes = combinedOutputBytes(stressBytes, stateBytes, energyBytes);

    if (!allocateBuffers(inputBytes, outputBytes))
        return;

    layoutPointers(stressBytes, stateBytes, energyBytes);

    std::memcpy(hStrainIncrement, strainInc, stressBytes);
    std::memcpy(hStressOld, stressOld, stressBytes);
    std::memcpy(hStateOld, stateOld, stateBytes);
    std::memcpy(hInternalEnergyOld, enerInternOld, energyBytes);
    std::memcpy(hInelasticEnergyOld, enerInelasOld, energyBytes);
    std::memcpy(hShearModuli, shearModuli, sizeof(shearModuli));
    std::memcpy(hRelaxationTimes, relaxationTimes, sizeof(relaxationTimes));

    const auto hostToDeviceStart = std::chrono::steady_clock::now();
    if (!CUDA_CHECK(cudaMemcpy(dInput, hInput, inputBytes, cudaMemcpyHostToDevice)))
        return;
    const auto hostToDeviceEnd = std::chrono::steady_clock::now();

    totalHostToDeviceSeconds += std::chrono::duration<double>(hostToDeviceEnd - hostToDeviceStart).count();

    const int threadsPerBlock = 256;
    const int blocks = (nblock + threadsPerBlock - 1) / threadsPerBlock;

    updateViscoelasticMaterial<<<blocks, threadsPerBlock>>>(
        nblock, dt, shearModulus, bulkModulus, dShearModuli, dRelaxationTimes, dStrainIncrement, dStressOld, dStressNew, dStateOld,
        dStateNew, dInternalEnergyOld, dInternalEnergyNew, dInelasticEnergyOld, dInelasticEnergyNew);

    if (!CUDA_CHECK(cudaGetLastError()))
        return;

    if (!CUDA_CHECK(cudaDeviceSynchronize()))
        return;

    const auto deviceToHostStart = std::chrono::steady_clock::now();
    if (!CUDA_CHECK(cudaMemcpy(hOutput, dOutput, outputBytes, cudaMemcpyDeviceToHost)))
        return;
    const auto deviceToHostEnd = std::chrono::steady_clock::now();

    totalDeviceToHostSeconds += std::chrono::duration<double>(deviceToHostEnd - deviceToHostStart).count();

    std::memcpy(stressNew, hStressNew, stressBytes);
    std::memcpy(stateNew, hStateNew, stateBytes);
    std::memcpy(enerInternNew, hInternalEnergyNew, energyBytes);
    std::memcpy(enerInelasNew, hInelasticEnergyNew, energyBytes);

    ++transferCallCount;

    if (transferCallCount == 1 || transferCallCount % timingReportInterval == 0) {
        printTransferTiming(false);
    }
}

extern "C" void gpu_viscoelastic_material_cleanup() {
    printFinalTransferTiming();
    freeDataBuffers();
}
