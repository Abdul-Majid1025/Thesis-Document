
#include <cuda_runtime.h>
#include <math.h>
#include <cstring>

#define NPRONY 2
#define NSTRESS 6
#define NSTATEV (NSTRESS * NPRONY)

static double *dInput = nullptr, *dOutput = nullptr;
static double *hInput = nullptr, *hOutput = nullptr;
static size_t dInputCapacity = 0, dOutputCapacity = 0;
static size_t hInputCapacity = 0, hOutputCapacity = 0;

static double *hStrainIncrement = nullptr, *dStrainIncrement = nullptr;
static double *hStressOld = nullptr, *dStressOld = nullptr;
static double *hStateOld = nullptr, *dStateOld = nullptr;
static double *hInternalEnergyOld = nullptr, *dInternalEnergyOld = nullptr;
static double *hInelasticEnergyOld = nullptr, *dInelasticEnergyOld = nullptr;
static double *hDensity = nullptr, *dDensity = nullptr;
static double *hShearModuli = nullptr, *dShearModuli = nullptr;
static double *hRelaxationTimes = nullptr, *dRelaxationTimes = nullptr;

static double *hStressNew = nullptr, *dStressNew = nullptr;
static double *hStateNew = nullptr, *dStateNew = nullptr;
static double *hInternalEnergyNew = nullptr, *dInternalEnergyNew = nullptr;
static double *hInelasticEnergyNew = nullptr, *dInelasticEnergyNew = nullptr;

#define CUDA_CHECK(call) ((call) == cudaSuccess)

static void freeDataBuffers()
{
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

    dInputCapacity = dOutputCapacity = 0;
    hInputCapacity = hOutputCapacity = 0;
}

static bool allocateDeviceBuffer(double **buffer, size_t &capacity, size_t requiredBytes)
{
    if (capacity >= requiredBytes)
        return true;

    if (*buffer != nullptr) {
        if (!CUDA_CHECK(cudaFree(*buffer)))
            return false;
        *buffer = nullptr;
        capacity = 0;
    }

    if (!CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(buffer), requiredBytes)))
        return false;

    capacity = requiredBytes;
    return true;
}

static bool allocatePinnedHostBuffer(double **buffer, size_t &capacity, size_t requiredBytes)
{
    if (capacity >= requiredBytes)
        return true;

    if (*buffer != nullptr) {
        if (!CUDA_CHECK(cudaFreeHost(*buffer)))
            return false;
        *buffer = nullptr;
        capacity = 0;
    }

    if (!CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(buffer), requiredBytes)))
        return false;

    capacity = requiredBytes;
    return true;
}

static bool allocateBuffers(size_t inputBytes, size_t outputBytes)
{
    return allocateDeviceBuffer(&dInput, dInputCapacity, inputBytes)
        && allocateDeviceBuffer(&dOutput, dOutputCapacity, outputBytes)
        && allocatePinnedHostBuffer(&hInput, hInputCapacity, inputBytes)
        && allocatePinnedHostBuffer(&hOutput, hOutputCapacity, outputBytes);
}

static void layoutPointers(size_t strainBytes, size_t stateBytes, size_t energyBytes)
{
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

    hDensity = reinterpret_cast<double *>(reinterpret_cast<char *>(hInput) + offset);
    dDensity = reinterpret_cast<double *>(reinterpret_cast<char *>(dInput) + offset);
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

static size_t combinedInputBytes(size_t strainBytes, size_t stateBytes, size_t energyBytes)
{
    return 2 * strainBytes + stateBytes + 3 * energyBytes
        + 2 * NPRONY * sizeof(double);
}

static size_t combinedOutputBytes(size_t strainBytes, size_t stateBytes, size_t energyBytes)
{
    return strainBytes + stateBytes + 2 * energyBytes;
}

__global__ void updateViscoelasticMaterial(
    int nblock, double dt, double shearModulus, double bulkModulus,
    const double *shearModuli, const double *relaxationTimes,
    const double *strainIncrement, const double *stressOld, double *stressNew,
    const double *stateOld, double *stateNew,
    const double *internalEnergyOld, double *internalEnergyNew,
    const double *inelasticEnergyOld, const double *density, double *inelasticEnergyNew)
{
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= nblock)
        return;

    const double multipliers[NSTRESS] = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
    double strain[NSTRESS], stress[NSTRESS], stressIncrement[NSTRESS];
    double viscousStressIncrement[NSTRESS] = {0.0};

    for (int j = 0; j < NSTRESS; ++j) {
        strain[j] = strainIncrement[point + j * nblock];
        stress[j] = stressOld[point + j * nblock];
    }

    const double trace = strain[0] + strain[1] + strain[2];
    const double deviatoricStrain[NSTRESS] = {
        strain[0] - trace / 3.0,
        strain[1] - trace / 3.0,
        strain[2] - trace / 3.0,
        strain[3], strain[4], strain[5]
    };

    for (int term = 0; term < NPRONY; ++term) {
        const double ratio = dt > 0.0 ? dt / relaxationTimes[term] : 0.0;
        const double decay = dt > 0.0 ? exp(-ratio) : 1.0;
        const double coefficient = ratio > 1.0e-6
            ? (1.0 - decay) / ratio
            : 1.0 - ratio / 2.0 + ratio * ratio / 6.0;

        for (int j = 0; j < NSTRESS; ++j) {
            const int index = point + (term * NSTRESS + j) * nblock;
            const double oldHistory = stateOld[index];
            const double newHistory = decay * oldHistory
                + multipliers[j] * shearModuli[term]
                * coefficient * deviatoricStrain[j];

            stateNew[index] = newHistory;
            viscousStressIncrement[j] += newHistory - oldHistory;
        }
    }

    for (int j = 0; j < NSTRESS; ++j) {
        stressIncrement[j] = multipliers[j] * shearModulus
            * deviatoricStrain[j] + viscousStressIncrement[j];
    }

    const double pressureIncrement = bulkModulus * trace;
    stressIncrement[0] += pressureIncrement;
    stressIncrement[1] += pressureIncrement;
    stressIncrement[2] += pressureIncrement;

    double internalEnergyIncrement = 0.0;

    for (int j = 0; j < NSTRESS; ++j) {
        const double updatedStress = stress[j] + stressIncrement[j];
        stressNew[point + j * nblock] = updatedStress;

        const double factor = j < 3 ? 0.5 : 1.0;
        internalEnergyIncrement += factor
            * (stress[j] + updatedStress) * strain[j];
    }

    internalEnergyNew[point] = internalEnergyOld[point]
        + internalEnergyIncrement / density[point];

    inelasticEnergyNew[point] = inelasticEnergyOld[point];
}

extern "C" void gpu_viscoelastic_material(
    int nblock, int nprops, double dt, const double *props,
    const double *strainInc, const double *stressOld, double *stressNew,
    const double *stateOld, double *stateNew,
    const double *enerInternOld, double *enerInternNew,
    const double *enerInelasOld, const double *density, double *enerInelasNew)
{
    if (nblock <= 0 || nprops < 2 + 2 * NPRONY)
        return;

    const double youngsModulus = props[0];
    const double poissonRatio = props[1];
    const double shearModulus = youngsModulus / (2.0 * (1.0 + poissonRatio));
    const double bulkModulus = youngsModulus / (3.0 * (1.0 - 2.0 * poissonRatio));

    double pronyCoefficients[NPRONY], relaxationTimes[NPRONY], shearModuli[NPRONY];
    double pronySum = 0.0;

    for (int term = 0; term < NPRONY; ++term) {
        pronyCoefficients[term] = props[2 + 2 * term];
        relaxationTimes[term] = props[3 + 2 * term];
        pronySum += pronyCoefficients[term];
    }

    const double instantaneousShearModulus = shearModulus / (1.0 - pronySum);

    for (int term = 0; term < NPRONY; ++term)
        shearModuli[term] = pronyCoefficients[term] * instantaneousShearModulus;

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
    std::memcpy(hDensity, density, energyBytes);
    std::memcpy(hShearModuli, shearModuli, sizeof(shearModuli));
    std::memcpy(hRelaxationTimes, relaxationTimes, sizeof(relaxationTimes));

    if (!CUDA_CHECK(cudaMemcpy(dInput, hInput, inputBytes, cudaMemcpyHostToDevice)))
        return;

    const int threadsPerBlock = 256;
    const int blocks = (nblock + threadsPerBlock - 1) / threadsPerBlock;

    updateViscoelasticMaterial<<<blocks, threadsPerBlock>>>(
        nblock, dt, shearModulus, bulkModulus,
        dShearModuli, dRelaxationTimes,
        dStrainIncrement, dStressOld, dStressNew,
        dStateOld, dStateNew,
        dInternalEnergyOld, dInternalEnergyNew,
        dInelasticEnergyOld, dDensity, dInelasticEnergyNew);

    if (!CUDA_CHECK(cudaGetLastError()))
        return;

    if (!CUDA_CHECK(cudaDeviceSynchronize()))
        return;

    if (!CUDA_CHECK(cudaMemcpy(hOutput, dOutput, outputBytes, cudaMemcpyDeviceToHost)))
        return;

    std::memcpy(stressNew, hStressNew, stressBytes);
    std::memcpy(stateNew, hStateNew, stateBytes);
    std::memcpy(enerInternNew, hInternalEnergyNew, energyBytes);
    std::memcpy(enerInelasNew, hInelasticEnergyNew, energyBytes);
}

extern "C" void gpu_viscoelastic_material_cleanup()
{
    freeDataBuffers();
}
