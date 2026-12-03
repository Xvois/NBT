// Octree built on the GPU from Morton keys, in the same flat preorder layout OctTree::flatten
// writes, so the force kernel walks it unchanged. Also the O(N^2) potential energy for snapshots.
//
// The CPU tree holds one particle per leaf and splits a box into its eight octants in the order
// x + 2y + 4z. With keys whose octal digits are x + 2y + 4z, level by level, sorting the keys puts
// the particles in the order a preorder walk of that tree meets them, and every node is one run of
// keys sharing a prefix of L digits. Nodes are then ordered by (first particle, level), the node a
// particle starts at level L exists when L lies between the prefix it shares with the previous key
// and the depth at which it parts from both neighbours, and a subtree ends where the next prefix
// begins. None of this needs the pointer tree.

#include "DeviceTree.h"

#ifdef NBT_HAVE_CUDA

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
constexpr int Levels = 21;               // 3 * 21 = 63 bits per key
constexpr int Block = 256;

template <typename T>
bool reserve(T *&buffer, size_t &capacity, const size_t needed) {
    if (capacity >= needed) return true;
    if (buffer) cudaFree(buffer);
    buffer = nullptr;
    capacity = 0;
    const size_t padded = needed + needed / 4;   // the tree grows as the particles spread
    if (cudaMalloc(reinterpret_cast<void **>(&buffer), padded * sizeof(T)) != cudaSuccess) return false;
    capacity = padded;
    return true;
}

struct Buffers {
    float4 *posMass = nullptr; size_t posMassCap = 0;          // x, y, z, mass, original order
    uint64_t *keys = nullptr; size_t keysCap = 0;
    uint64_t *keysSorted = nullptr; size_t keysSortedCap = 0;
    int *order = nullptr; size_t orderCap = 0;
    int *orderSorted = nullptr; size_t orderSortedCap = 0;
    float4 *sorted = nullptr; size_t sortedCap = 0;            // positions and masses in key order
    int *counts = nullptr; size_t countsCap = 0;
    int *offsets = nullptr; size_t offsetsCap = 0;
    long long *massSum = nullptr; size_t massSumCap = 0;
    double *momentX = nullptr; size_t momentXCap = 0;
    double *momentY = nullptr; size_t momentYCap = 0;
    double *momentZ = nullptr; size_t momentZCap = 0;
    DeviceNode *nodes = nullptr; size_t nodesCap = 0;
    float3 *accelerations = nullptr; size_t accelerationsCap = 0;
    int *flags = nullptr; size_t flagsCap = 0;
    double *energy = nullptr; size_t energyCap = 0;
    char *scratch = nullptr; size_t scratchCap = 0;
    int nodeCount = 0;                                          // without the terminator
};
Buffers b;
std::vector<float4> hostPosMass;
std::vector<float3> hostAccelerations;

__device__ __forceinline__ uint64_t spread(uint64_t v) {
    // put the 21 bits of v three apart
    v &= 0x1fffffULL;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8) & 0x100f00f00f00f00fULL;
    v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2) & 0x1249249249249249ULL;
    return v;
}

__global__ void keysKernel(const float4 *p, uint64_t *keys, int *order, int n, float lo, float invSize) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float scale = static_cast<float>(1 << Levels);
    const auto cell = [&](float c) {
        const float u = (c - lo) * invSize * scale;
        return static_cast<uint64_t>(fminf(fmaxf(u, 0.0f), scale - 1.0f));
    };
    keys[i] = spread(cell(p[i].x)) | spread(cell(p[i].y)) << 1 | spread(cell(p[i].z)) << 2;
    order[i] = i;
}

__device__ __forceinline__ int sharedDigits(uint64_t a, uint64_t b) {
    // leading octal digits two keys share; keys use the low 63 bits
    const uint64_t x = a ^ b;
    return x == 0 ? Levels : (__clzll(x) - 1) / 3;
}

__global__ void countKernel(const uint64_t *keys, const int *order, const float4 *posMass, float4 *sorted,
                            double *mx, double *my, double *mz, long long *m, int *counts, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 p = posMass[order[i]];
    sorted[i] = p;
    m[i] = static_cast<long long>(p.w);
    mx[i] = static_cast<double>(p.x) * p.w;
    my[i] = static_cast<double>(p.y) * p.w;
    mz[i] = static_cast<double>(p.z) * p.w;
    const int before = i > 0 ? sharedDigits(keys[i - 1], keys[i]) : -1;
    const int after = i + 1 < n ? sharedDigits(keys[i], keys[i + 1]) : -1;
    const int deepest = n == 1 ? 0 : min(Levels, max(before, after) + 1);
    const int first = i == 0 ? 0 : before + 1;
    counts[i] = max(0, deepest - first + 1);
}

__device__ __forceinline__ void prefixCorner(uint64_t key, int level, int &x, int &y, int &z) {
    x = y = z = 0;
    for (int l = 1; l <= level; ++l) {
        const int digit = static_cast<int>(key >> (3 * (Levels - l))) & 7;
        x = 2 * x + (digit & 1);
        y = 2 * y + ((digit >> 1) & 1);
        z = 2 * z + ((digit >> 2) & 1);
    }
}

__global__ void nodesKernel(const uint64_t *keys, const float4 *sorted, const long long *m, const double *mx,
                            const double *my, const double *mz, const int *counts, const int *offsets,
                            DeviceNode *nodes, int *flags, int n, int total, float lo, float rootSize) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int count = counts[i];
    if (count == 0) return;
    const int before = i > 0 ? sharedDigits(keys[i - 1], keys[i]) : -1;
    const int first = i == 0 ? 0 : before + 1;
    for (int c = 0; c < count; ++c) {
        const int level = first + c;
        const int index = offsets[i] + c;
        // last particle sharing this node's prefix
        int end = n - 1;
        if (level > 0) {
            const int shift = 3 * (Levels - level);
            const uint64_t limit = ((keys[i] >> shift) + 1) << shift;
            int lo_ = i, hi_ = n;                         // first key >= limit
            while (lo_ < hi_) {
                const int mid = (lo_ + hi_) >> 1;
                if (keys[mid] < limit) lo_ = mid + 1; else hi_ = mid;
            }
            end = lo_ - 1;
        }
        int cx, cy, cz;
        prefixCorner(keys[i], level, cx, cy, cz);
        const float size = rootSize / static_cast<float>(1 << level);
        DeviceNode node;
        node.minX = lo + cx * size;
        node.minY = lo + cy * size;
        node.minZ = lo + cz * size;
        node.size = size;
        const long long mass = m[end] - (i > 0 ? m[i - 1] : 0);
        node.mass = static_cast<int>(mass);
        if (end == i) {
            // a leaf stands for its particle exactly
            node.pseudoX = sorted[i].x;
            node.pseudoY = sorted[i].y;
            node.pseudoZ = sorted[i].z;
        } else {
            const double inv = 1.0 / static_cast<double>(mass);
            node.pseudoX = static_cast<float>((mx[end] - (i > 0 ? mx[i - 1] : 0.0)) * inv);
            node.pseudoY = static_cast<float>((my[end] - (i > 0 ? my[i - 1] : 0.0)) * inv);
            node.pseudoZ = static_cast<float>((mz[end] - (i > 0 ? mz[i - 1] : 0.0)) * inv);
            // more than one particle in a box at the deepest level: the keys cannot split them
            if (level == Levels) atomicAdd(flags, 1);
        }
        node.next = end + 1 < n ? offsets[end + 1] : total;
        nodes[index] = node;
    }
    if (i == n - 1) {
        nodes[total] = DeviceNode{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, -1};
    }
}

// Same walk and the same arithmetic as resolveForcesKernel in ForceKernel.cu, run in key order
// so neighbouring threads walk nearly the same nodes
__global__ void walkKernel(const DeviceNode *nodes, const float4 *sorted, const int *order, float3 *accelerations,
                           int n, float thetaSquare, float gravityConstant, float softeningSquared) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 p = sorted[i];
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    int k = 0;
    while (k != -1) {
        const DeviceNode node = nodes[k];
        if (node.mass == 0) { k = node.next; continue; }
        const bool contains = p.x >= node.minX && p.x <= node.minX + node.size &&
                              p.y >= node.minY && p.y <= node.minY + node.size &&
                              p.z >= node.minZ && p.z <= node.minZ + node.size;
        const float dx = node.pseudoX - p.x, dy = node.pseudoY - p.y, dz = node.pseudoZ - p.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        const float quotientSquare = (node.size * node.size) / d2;
        if (!contains && quotientSquare < thetaSquare) {
            if (d2 > 0.0f) {
                const float inv = 1.0f / sqrtf(d2 + softeningSquared);
                const float s = gravityConstant * static_cast<float>(node.mass) * inv * inv * inv;
                ax += dx * s; ay += dy * s; az += dz * s;
            }
            k = node.next;
            continue;
        }
        if (node.next != k + 1) { k += 1; continue; }
        if (d2 > 0.0f) {
            const float inv = 1.0f / sqrtf(d2 + softeningSquared);
            const float s = gravityConstant * static_cast<float>(node.mass) * inv * inv * inv;
            ax += dx * s; ay += dy * s; az += dz * s;
        }
        k = node.next;
    }
    accelerations[order[i]] = make_float3(ax, ay, az);
}

// Each thread sums one particle against all others in tiles from shared memory; the pair sum
// runs in float like the forces, the running total in double
__global__ void energyKernel(const float4 *p, double *perParticle, int n, float softeningSquared) {
    __shared__ float4 tile[Block];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 pi = i < n ? p[i] : make_float4(0, 0, 0, 0);
    double sum = 0.0;
    for (int start = 0; start < n; start += Block) {
        const int j = start + threadIdx.x;
        tile[threadIdx.x] = j < n ? p[j] : make_float4(0, 0, 0, 0);
        __syncthreads();
        const int limit = min(Block, n - start);
        float partial = 0.0f;
        for (int t = 0; t < limit; ++t) {
            if (start + t == i) continue;
            const float dx = tile[t].x - pi.x, dy = tile[t].y - pi.y, dz = tile[t].z - pi.z;
            partial += tile[t].w * rsqrtf(dx * dx + dy * dy + dz * dz + softeningSquared);
        }
        sum += partial;
        __syncthreads();
    }
    if (i < n) perParticle[i] = sum * pi.w;
}

bool check(cudaError_t e, const char *what) {
    if (e == cudaSuccess) return true;
    std::cerr << "Device tree: " << what << " failed: " << cudaGetErrorString(e) << std::endl;
    return false;
}

void pack(const std::vector<std::shared_ptr<Particle>> &particles) {
    const size_t n = particles.size();
    hostPosMass.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const fVector3 q = particles[i]->getPosition();
        hostPosMass[i] = make_float4(q.x, q.y, q.z, static_cast<float>(particles[i]->getMass()));
    }
}
}  // namespace

DeviceTree::Result DeviceTree::resolveForces(std::vector<std::shared_ptr<Particle>> &particles, float treeScale,
                                             float theta, float gravityConstant, float softeningSquared,
                                             float &maxAcceleration, Timing *timing) {
    using clock = std::chrono::high_resolution_clock;
    const int n = static_cast<int>(particles.size());
    if (n == 0) return Result::Done;
    auto t0 = clock::now();
    pack(particles);
    if (!reserve(b.posMass, b.posMassCap, n) || !reserve(b.keys, b.keysCap, n) ||
        !reserve(b.keysSorted, b.keysSortedCap, n) || !reserve(b.order, b.orderCap, n) ||
        !reserve(b.orderSorted, b.orderSortedCap, n) || !reserve(b.sorted, b.sortedCap, n) ||
        !reserve(b.counts, b.countsCap, n) || !reserve(b.offsets, b.offsetsCap, n) ||
        !reserve(b.massSum, b.massSumCap, n) || !reserve(b.momentX, b.momentXCap, n) ||
        !reserve(b.momentY, b.momentYCap, n) || !reserve(b.momentZ, b.momentZCap, n) ||
        !reserve(b.accelerations, b.accelerationsCap, n) || !reserve(b.flags, b.flagsCap, 1)) {
        std::cerr << "Device tree: could not allocate buffers" << std::endl;
        return Result::Failed;
    }
    if (!check(cudaMemcpy(b.posMass, hostPosMass.data(), n * sizeof(float4), cudaMemcpyHostToDevice), "upload"))
        return Result::Failed;
    auto t1 = clock::now();

    const int grid = (n + Block - 1) / Block;
    const float lo = -treeScale, rootSize = 2.0f * treeScale;
    keysKernel<<<grid, Block>>>(b.posMass, b.keys, b.order, n, lo, 1.0f / rootSize);

    // scratch for the sort and the scans, sized for the largest of them
    size_t sortBytes = 0, scanBytes = 0, scanBytesD = 0, scanBytesL = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, b.keys, b.keysSorted, b.order, b.orderSorted, n, 0, 63);
    cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, b.counts, b.offsets, n);
    cub::DeviceScan::InclusiveSum(nullptr, scanBytesD, b.momentX, b.momentX, n);
    cub::DeviceScan::InclusiveSum(nullptr, scanBytesL, b.massSum, b.massSum, n);
    size_t scratchBytes = std::max(std::max(sortBytes, scanBytes), std::max(scanBytesD, scanBytesL));
    if (!reserve(b.scratch, b.scratchCap, scratchBytes)) return Result::Failed;

    cub::DeviceRadixSort::SortPairs(b.scratch, scratchBytes, b.keys, b.keysSorted, b.order, b.orderSorted, n, 0, 63);
    countKernel<<<grid, Block>>>(b.keysSorted, b.orderSorted, b.posMass, b.sorted, b.momentX, b.momentY, b.momentZ,
                                 b.massSum, b.counts, n);
    cub::DeviceScan::ExclusiveSum(b.scratch, scratchBytes, b.counts, b.offsets, n);
    cub::DeviceScan::InclusiveSum(b.scratch, scratchBytes, b.massSum, b.massSum, n);
    cub::DeviceScan::InclusiveSum(b.scratch, scratchBytes, b.momentX, b.momentX, n);
    cub::DeviceScan::InclusiveSum(b.scratch, scratchBytes, b.momentY, b.momentY, n);
    cub::DeviceScan::InclusiveSum(b.scratch, scratchBytes, b.momentZ, b.momentZ, n);

    int lastOffset = 0, lastCount = 0;
    cudaMemcpy(&lastOffset, b.offsets + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lastCount, b.counts + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
    const int total = lastOffset + lastCount;
    if (!reserve(b.nodes, b.nodesCap, static_cast<size_t>(total) + 1)) return Result::Failed;
    b.nodeCount = total;
    cudaMemset(b.flags, 0, sizeof(int));
    nodesKernel<<<grid, Block>>>(b.keysSorted, b.sorted, b.massSum, b.momentX, b.momentY, b.momentZ, b.counts,
                                 b.offsets, b.nodes, b.flags, n, total, lo, rootSize);
    int unsplit = 0;
    if (!check(cudaMemcpy(&unsplit, b.flags, sizeof(int), cudaMemcpyDeviceToHost), "tree build")) return Result::Failed;
    if (unsplit > 0) return Result::TooDeep;
    auto t2 = clock::now();

    walkKernel<<<(n + 127) / 128, 128>>>(b.nodes, b.sorted, b.orderSorted, b.accelerations, n, theta * theta,
                                         gravityConstant, softeningSquared);
    hostAccelerations.resize(n);
    if (!check(cudaMemcpy(hostAccelerations.data(), b.accelerations, n * sizeof(float3), cudaMemcpyDeviceToHost),
               "force walk"))
        return Result::Failed;
    auto t3 = clock::now();

    for (int i = 0; i < n; ++i) {
        const float3 a = hostAccelerations[i];
        particles[i]->setAcceleration(fVector3(a.x, a.y, a.z));
        maxAcceleration = std::max(maxAcceleration, sqrtf(a.x * a.x + a.y * a.y + a.z * a.z));
    }
    auto t4 = clock::now();
    if (timing) {
        const auto ms = [](auto a, auto z) { return std::chrono::duration<double, std::milli>(z - a).count(); };
        timing->pack += ms(t0, t1);
        timing->build += ms(t1, t2);
        timing->walk += ms(t2, t3);
        timing->unpack += ms(t3, t4);
        timing->nodes = total;
        ++timing->calls;
    }
    return Result::Done;
}

bool DeviceTree::copyNodes(std::vector<DeviceNode> &nodes) {
    if (!b.nodes || b.nodeCount == 0) return false;
    nodes.resize(static_cast<size_t>(b.nodeCount) + 1);
    return check(cudaMemcpy(nodes.data(), b.nodes, nodes.size() * sizeof(DeviceNode), cudaMemcpyDeviceToHost),
                 "node copy");
}

bool DeviceTree::potentialEnergy(const std::vector<std::shared_ptr<Particle>> &particles, float gravityConstant,
                                 float softeningSquared, double &energy) {
    const int n = static_cast<int>(particles.size());
    if (n == 0) { energy = 0.0; return true; }
    pack(particles);
    if (!reserve(b.posMass, b.posMassCap, n) || !reserve(b.energy, b.energyCap, n)) return false;
    if (!check(cudaMemcpy(b.posMass, hostPosMass.data(), n * sizeof(float4), cudaMemcpyHostToDevice), "upload"))
        return false;
    energyKernel<<<(n + Block - 1) / Block, Block>>>(b.posMass, b.energy, n, softeningSquared);
    std::vector<double> perParticle(n);
    if (!check(cudaMemcpy(perParticle.data(), b.energy, n * sizeof(double), cudaMemcpyDeviceToHost), "energy"))
        return false;
    double sum = 0.0;
    for (double v : perParticle) sum += v;
    // every pair was counted from both ends
    energy = -0.5 * static_cast<double>(gravityConstant) * sum;
    return true;
}

#endif
