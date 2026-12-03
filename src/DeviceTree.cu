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
#include <cstring>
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
    float4 *hostIn = nullptr; size_t hostInCap = 0;            // the same, uploaded for one call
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
    float *accMag = nullptr; size_t accMagCap = 0;             // |a| per particle, original order
    float4 *vel = nullptr; size_t velCap = 0;                   // velocities, when the state lives here
    double *sums = nullptr; size_t sumsCap = 0;                 // three reduction results
    double *tileTotals = nullptr; size_t tileTotalsCap = 0;     // per tile, for the double scans
    float *maxOut = nullptr; size_t maxOutCap = 0;              // one reduction result
    unsigned int *maxBits = nullptr; size_t maxBitsCap = 0;     // max |coordinate|, as float bits
    int nodeCount = 0;                                          // without the terminator
    int resident = 0;                                           // particles held on the device, 0 if none
    double residentMass = 0.0;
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
// One warp walks the tree together. The particles are in key order, so the 32 in a warp sit close
// together and mostly want the same nodes. A node is opened when any lane needs it opened, so every
// lane follows the same path, loads the same node and never waits on a lane that went elsewhere.
// A lane that would have taken a node whole gets its children instead: its force is summed from
// smaller boxes and is never less accurate than its own opening test asks for.
__global__ void walkKernel(const DeviceNode *nodes, const float4 *sorted, const int *order, float3 *accelerations,
                           float *magnitudes, int n, float thetaSquare, float gravityConstant,
                           float softeningSquared) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = i < n;
    const float4 p = sorted[active ? i : n - 1];
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    int k = 0;
    while (k != -1) {
        const DeviceNode node = nodes[k];
        if (node.mass == 0) { k = node.next; continue; }
        const float dx = node.pseudoX - p.x, dy = node.pseudoY - p.y, dz = node.pseudoZ - p.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        const bool leaf = node.next == k + 1;
        if (!leaf) {
            const bool contains = p.x >= node.minX && p.x <= node.minX + node.size &&
                                  p.y >= node.minY && p.y <= node.minY + node.size &&
                                  p.z >= node.minZ && p.z <= node.minZ + node.size;
            const bool open = contains || !((node.size * node.size) / d2 < thetaSquare);
            if (__any_sync(0xffffffffu, active && open)) { k += 1; continue; }
        }
        if (d2 > 0.0f) {
            const float inv = 1.0f / sqrtf(d2 + softeningSquared);
            const float s = gravityConstant * static_cast<float>(node.mass) * inv * inv * inv;
            ax += dx * s; ay += dy * s; az += dz * s;
        }
        k = node.next;
    }
    if (active) {
        accelerations[order[i]] = make_float3(ax, ay, az);
        magnitudes[order[i]] = sqrtf(ax * ax + ay * ay + az * az);
    }
}

// Largest |coordinate| of the particles, for the root box. Non-negative floats order like their bits.
__global__ void maxAbsKernel(const float4 *p, unsigned int *bits, int n) {
    __shared__ float block[Block];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float m = 0.0f;
    if (i < n) m = fmaxf(fabsf(p[i].x), fmaxf(fabsf(p[i].y), fabsf(p[i].z)));
    block[threadIdx.x] = m;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) block[threadIdx.x] = fmaxf(block[threadIdx.x], block[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(bits, __float_as_uint(block[0]));
}

__global__ void momentKernel(const float4 *p, const float3 *a, double *mx, double *my, double *mz, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double m = p[i].w;
    mx[i] = m * a[i].x;
    my[i] = m * a[i].y;
    mz[i] = m * a[i].z;
}

__global__ void shiftKernel(float3 *a, int n, float sx, float sy, float sz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = make_float3(a[i].x - sx, a[i].y - sy, a[i].z - sz);
}

// Leapfrog pieces, the same arithmetic as Particle::kick and Particle::drift
__global__ void kickDriftKernel(float4 *p, float4 *v, const float3 *a, int n, float kick, float drift) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 vi = v[i];
    if (kick != 0.0f) {
        vi.x = vi.x + a[i].x * kick; vi.y = vi.y + a[i].y * kick; vi.z = vi.z + a[i].z * kick;
        v[i] = vi;
    }
    if (drift != 0.0f) {
        float4 pi = p[i];
        pi.x = pi.x + vi.x * drift; pi.y = pi.y + vi.y * drift; pi.z = pi.z + vi.z * drift;
        p[i] = pi;
    }
}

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

bool reserveAll(int n) {
    return reserve(b.keys, b.keysCap, n) && reserve(b.keysSorted, b.keysSortedCap, n) &&
           reserve(b.order, b.orderCap, n) && reserve(b.orderSorted, b.orderSortedCap, n) &&
           reserve(b.sorted, b.sortedCap, n) && reserve(b.counts, b.countsCap, n) &&
           reserve(b.offsets, b.offsetsCap, n) && reserve(b.massSum, b.massSumCap, n) &&
           reserve(b.momentX, b.momentXCap, n) && reserve(b.momentY, b.momentYCap, n) &&
           reserve(b.momentZ, b.momentZCap, n) && reserve(b.accelerations, b.accelerationsCap, n) &&
           reserve(b.accMag, b.accMagCap, n) && reserve(b.flags, b.flagsCap, 1) &&
           reserve(b.sums, b.sumsCap, 3) && reserve(b.maxOut, b.maxOutCap, 1) && reserve(b.maxBits, b.maxBitsCap, 1);
}

// Inclusive prefix sum of doubles that comes out the same on every run. cub's scan joins the tiles in
// whatever order they finish, and with floating point that changes the last bits from run to run; the
// centres of mass are differences of these sums, so a rerun of the same system drifted apart. Here each
// tile is scanned on its own, one thread then adds up the tile totals in order, and the totals are
// added back.
constexpr int ScanThreads = 256, ScanItems = 4, ScanTile = ScanThreads * ScanItems;

__global__ void tileScanKernel(double *data, double *tileTotals, int n) {
    using BlockScan = cub::BlockScan<double, ScanThreads>;
    __shared__ typename BlockScan::TempStorage temp;
    double items[ScanItems];
    const int base = blockIdx.x * ScanTile + threadIdx.x * ScanItems;
    for (int k = 0; k < ScanItems; ++k) items[k] = base + k < n ? data[base + k] : 0.0;
    double total = 0.0;
    BlockScan(temp).InclusiveSum(items, items, total);
    for (int k = 0; k < ScanItems; ++k) if (base + k < n) data[base + k] = items[k];
    if (threadIdx.x == 0) tileTotals[blockIdx.x] = total;
}

__global__ void tileOffsetsKernel(double *tileTotals, int tiles) {
    double running = 0.0;
    for (int t = 0; t < tiles; ++t) {
        const double total = tileTotals[t];
        tileTotals[t] = running;
        running += total;
    }
}

__global__ void addOffsetsKernel(double *data, const double *tileOffsets, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += tileOffsets[i / ScanTile];
}

bool deterministicScan(double *data, int n) {
    const int tiles = (n + ScanTile - 1) / ScanTile;
    if (!reserve(b.tileTotals, b.tileTotalsCap, tiles)) return false;
    tileScanKernel<<<tiles, ScanThreads>>>(data, b.tileTotals, n);
    tileOffsetsKernel<<<1, 1>>>(b.tileTotals, tiles);
    addOffsetsKernel<<<(n + Block - 1) / Block, Block>>>(data, b.tileTotals, n);
    return true;
}

using Clock = std::chrono::high_resolution_clock;
double ms(Clock::time_point a, Clock::time_point z) { return std::chrono::duration<double, std::milli>(z - a).count(); }

// Tree and walk for the positions in `positions` (original order). Accelerations and their sizes are
// left in b.accelerations and b.accMag, in the same order. The only host waits are the node count and
// the depth check, a few bytes each.
DeviceTree::Result forcesOnDevice(const float4 *positions, int n, float treeScale, float theta,
                                  float gravityConstant, float softeningSquared, double &buildMs, double &walkMs) {
    using Result = DeviceTree::Result;
    const auto t1 = Clock::now();
    const int grid = (n + Block - 1) / Block;
    const float lo = -treeScale, rootSize = 2.0f * treeScale;
    keysKernel<<<grid, Block>>>(positions, b.keys, b.order, n, lo, 1.0f / rootSize);

    // scratch for the sort, the scans and the reductions, sized for the largest of them
    size_t sortBytes = 0, scanBytes = 0, scanBytesD = 0, scanBytesL = 0, sumBytes = 0, maxBytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, b.keys, b.keysSorted, b.order, b.orderSorted, n, 0, 63);
    cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, b.counts, b.offsets, n);
    cub::DeviceScan::InclusiveSum(nullptr, scanBytesD, b.momentX, b.momentX, n);
    cub::DeviceScan::InclusiveSum(nullptr, scanBytesL, b.massSum, b.massSum, n);
    cub::DeviceReduce::Sum(nullptr, sumBytes, b.momentX, b.sums, n);
    cub::DeviceReduce::Max(nullptr, maxBytes, b.accMag, b.maxOut, n);
    const size_t scratchBytes = std::max({sortBytes, scanBytes, scanBytesD, scanBytesL, sumBytes, maxBytes});
    if (!reserve(b.scratch, b.scratchCap, scratchBytes)) return Result::Failed;
    size_t bytes = scratchBytes;

    cub::DeviceRadixSort::SortPairs(b.scratch, bytes, b.keys, b.keysSorted, b.order, b.orderSorted, n, 0, 63);
    countKernel<<<grid, Block>>>(b.keysSorted, b.orderSorted, positions, b.sorted, b.momentX, b.momentY, b.momentZ,
                                 b.massSum, b.counts, n);
    bytes = scratchBytes;
    cub::DeviceScan::ExclusiveSum(b.scratch, bytes, b.counts, b.offsets, n);
    bytes = scratchBytes;
    cub::DeviceScan::InclusiveSum(b.scratch, bytes, b.massSum, b.massSum, n);
    for (double *moment : {b.momentX, b.momentY, b.momentZ}) {
        if (!deterministicScan(moment, n)) return Result::Failed;
    }

    int last[2] = {0, 0};
    cudaMemcpy(&last[0], b.offsets + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&last[1], b.counts + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
    const int total = last[0] + last[1];
    if (!reserve(b.nodes, b.nodesCap, static_cast<size_t>(total) + 1)) return Result::Failed;
    b.nodeCount = total;
    cudaMemsetAsync(b.flags, 0, sizeof(int));
    nodesKernel<<<grid, Block>>>(b.keysSorted, b.sorted, b.massSum, b.momentX, b.momentY, b.momentZ, b.counts,
                                 b.offsets, b.nodes, b.flags, n, total, lo, rootSize);
    int unsplit = 0;
    if (!check(cudaMemcpy(&unsplit, b.flags, sizeof(int), cudaMemcpyDeviceToHost), "tree build")) return Result::Failed;
    if (unsplit > 0) return Result::TooDeep;
    const auto t2 = Clock::now();

    walkKernel<<<(n + 127) / 128, 128>>>(b.nodes, b.sorted, b.orderSorted, b.accelerations, b.accMag, n,
                                         theta * theta, gravityConstant, softeningSquared);
    if (!check(cudaGetLastError(), "force walk")) return Result::Failed;
    buildMs += ms(t1, t2);
    walkMs += ms(t2, Clock::now());   // launch only; the wait lands on the next copy
    return Result::Done;
}

bool reduceMax(float &value, int n) {
    size_t bytes = b.scratchCap;
    cub::DeviceReduce::Max(b.scratch, bytes, b.accMag, b.maxOut, n);
    return check(cudaMemcpy(&value, b.maxOut, sizeof(float), cudaMemcpyDeviceToHost), "max acceleration");
}

double potentialFrom(const float4 *positions, int n, float gravityConstant, float softeningSquared, bool &ok) {
    ok = reserve(b.energy, b.energyCap, n);
    if (!ok) return 0.0;
    energyKernel<<<(n + Block - 1) / Block, Block>>>(positions, b.energy, n, softeningSquared);
    std::vector<double> perParticle(n);
    ok = check(cudaMemcpy(perParticle.data(), b.energy, n * sizeof(double), cudaMemcpyDeviceToHost), "energy");
    double sum = 0.0;
    for (double v : perParticle) sum += v;
    // every pair was counted from both ends
    return -0.5 * static_cast<double>(gravityConstant) * sum;
}
}  // namespace

DeviceTree::Result DeviceTree::resolveForces(std::vector<std::shared_ptr<Particle>> &particles, float treeScale,
                                             float theta, float gravityConstant, float softeningSquared,
                                             float &maxAcceleration, Timing *timing) {
    const int n = static_cast<int>(particles.size());
    if (n == 0) return Result::Done;
    const auto t0 = Clock::now();
    pack(particles);
    if (!reserve(b.hostIn, b.hostInCap, n) || !reserveAll(n)) {
        std::cerr << "Device tree: could not allocate buffers" << std::endl;
        return Result::Failed;
    }
    if (!check(cudaMemcpy(b.hostIn, hostPosMass.data(), n * sizeof(float4), cudaMemcpyHostToDevice), "upload"))
        return Result::Failed;
    const auto t1 = Clock::now();
    double buildMs = 0.0, walkMs = 0.0;
    const Result result = forcesOnDevice(b.hostIn, n, treeScale, theta, gravityConstant, softeningSquared, buildMs,
                                         walkMs);
    if (result != Result::Done) return result;
    const auto t2 = Clock::now();
    hostAccelerations.resize(n);
    if (!check(cudaMemcpy(hostAccelerations.data(), b.accelerations, n * sizeof(float3), cudaMemcpyDeviceToHost),
               "force walk"))
        return Result::Failed;
    const auto t3 = Clock::now();
    for (int i = 0; i < n; ++i) {
        const float3 a = hostAccelerations[i];
        particles[i]->setAcceleration(fVector3(a.x, a.y, a.z));
        maxAcceleration = std::max(maxAcceleration, sqrtf(a.x * a.x + a.y * a.y + a.z * a.z));
    }
    const auto t4 = Clock::now();
    if (timing) {
        timing->pack += ms(t0, t1);
        timing->build += buildMs;
        timing->walk += walkMs + ms(t2, t3);
        timing->unpack += ms(t3, t4);
        timing->nodes = b.nodeCount;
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
    if (!reserve(b.hostIn, b.hostInCap, n)) return false;
    if (!check(cudaMemcpy(b.hostIn, hostPosMass.data(), n * sizeof(float4), cudaMemcpyHostToDevice), "upload"))
        return false;
    bool ok = false;
    energy = potentialFrom(b.hostIn, n, gravityConstant, softeningSquared, ok);
    return ok;
}

// ---- the particles kept on the device between steps -------------------------------------------

bool DeviceTree::upload(const std::vector<std::shared_ptr<Particle>> &particles) {
    const int n = static_cast<int>(particles.size());
    b.resident = 0;
    if (n == 0 || !reserve(b.posMass, b.posMassCap, n) || !reserve(b.vel, b.velCap, n) || !reserveAll(n)) return false;
    pack(particles);
    std::vector<float4> velocities(n);
    std::vector<float3> accelerations(n);
    double mass = 0.0;
    for (int i = 0; i < n; ++i) {
        const fVector3 v = particles[i]->getVelocity();
        const fVector3 a = particles[i]->getAcceleration();
        velocities[i] = make_float4(v.x, v.y, v.z, 0.0f);
        accelerations[i] = make_float3(a.x, a.y, a.z);
        mass += static_cast<double>(particles[i]->getMass());
    }
    if (!check(cudaMemcpy(b.posMass, hostPosMass.data(), n * sizeof(float4), cudaMemcpyHostToDevice), "upload") ||
        !check(cudaMemcpy(b.vel, velocities.data(), n * sizeof(float4), cudaMemcpyHostToDevice), "upload") ||
        !check(cudaMemcpy(b.accelerations, accelerations.data(), n * sizeof(float3), cudaMemcpyHostToDevice),
               "upload"))
        return false;
    b.resident = n;
    b.residentMass = mass;
    return true;
}

bool DeviceTree::uploadAccelerations(const std::vector<std::shared_ptr<Particle>> &particles) {
    const int n = b.resident;
    if (n == 0 || static_cast<int>(particles.size()) != n) return false;
    hostAccelerations.resize(n);
    for (int i = 0; i < n; ++i) {
        const fVector3 a = particles[i]->getAcceleration();
        hostAccelerations[i] = make_float3(a.x, a.y, a.z);
    }
    return check(cudaMemcpy(b.accelerations, hostAccelerations.data(), n * sizeof(float3), cudaMemcpyHostToDevice),
                 "upload");
}

bool DeviceTree::download(std::vector<std::shared_ptr<Particle>> &particles) {
    const int n = b.resident;
    if (n == 0 || static_cast<int>(particles.size()) != n) return false;
    std::vector<float4> velocities(n);
    hostPosMass.resize(n);
    hostAccelerations.resize(n);
    if (!check(cudaMemcpy(hostPosMass.data(), b.posMass, n * sizeof(float4), cudaMemcpyDeviceToHost), "download") ||
        !check(cudaMemcpy(velocities.data(), b.vel, n * sizeof(float4), cudaMemcpyDeviceToHost), "download") ||
        !check(cudaMemcpy(hostAccelerations.data(), b.accelerations, n * sizeof(float3), cudaMemcpyDeviceToHost),
               "download"))
        return false;
    for (int i = 0; i < n; ++i) {
        particles[i]->setPosition(fVector3(hostPosMass[i].x, hostPosMass[i].y, hostPosMass[i].z));
        particles[i]->setVelocity(fVector3(velocities[i].x, velocities[i].y, velocities[i].z));
        particles[i]->setAcceleration(fVector3(hostAccelerations[i].x, hostAccelerations[i].y, hostAccelerations[i].z));
    }
    return true;
}

void DeviceTree::kickDrift(float kick, float drift) {
    const int n = b.resident;
    if (n == 0) return;
    kickDriftKernel<<<(n + Block - 1) / Block, Block>>>(b.posMass, b.vel, b.accelerations, n, kick, drift);
}

DeviceTree::Result DeviceTree::residentForces(float minimumScale, float theta, float gravityConstant,
                                              float softeningSquared, bool momentumCorrection,
                                              float &maxAcceleration, Timing *timing) {
    const int n = b.resident;
    if (n == 0) return Result::Failed;
    const auto t0 = Clock::now();
    // root box as computeTreeScale draws it: max |coordinate|, at least 1, scaled out by 10%
    cudaMemsetAsync(b.maxBits, 0, sizeof(unsigned int));
    maxAbsKernel<<<(n + Block - 1) / Block, Block>>>(b.posMass, b.maxBits, n);
    unsigned int bits = 0;
    if (!check(cudaMemcpy(&bits, b.maxBits, sizeof(bits), cudaMemcpyDeviceToHost), "root box")) return Result::Failed;
    float maxAbs = 0.0f;
    std::memcpy(&maxAbs, &bits, sizeof(float));
    const float treeScale = std::max(minimumScale, std::max(1.0f, maxAbs) * 1.1f + 1.0f);
    const auto t1 = Clock::now();

    double buildMs = 0.0, walkMs = 0.0;
    const Result result = forcesOnDevice(b.posMass, n, treeScale, theta, gravityConstant, softeningSquared, buildMs,
                                         walkMs);
    if (result != Result::Done) return result;
    const auto t2 = Clock::now();

    // the largest acceleration before the correction, as on the host
    maxAcceleration = 0.0f;
    if (!reduceMax(maxAcceleration, n)) return Result::Failed;
    if (momentumCorrection && b.residentMass > 0.0) {
        const int grid = (n + Block - 1) / Block;
        momentKernel<<<grid, Block>>>(b.posMass, b.accelerations, b.momentX, b.momentY, b.momentZ, n);
        double *moments[3] = {b.momentX, b.momentY, b.momentZ};
        for (int c = 0; c < 3; ++c) {
            size_t bytes = b.scratchCap;
            cub::DeviceReduce::Sum(b.scratch, bytes, moments[c], b.sums + c, n);
        }
        double sums[3] = {0.0, 0.0, 0.0};
        if (!check(cudaMemcpy(sums, b.sums, sizeof(sums), cudaMemcpyDeviceToHost), "momentum")) return Result::Failed;
        shiftKernel<<<grid, Block>>>(b.accelerations, n, static_cast<float>(sums[0] / b.residentMass),
                                     static_cast<float>(sums[1] / b.residentMass),
                                     static_cast<float>(sums[2] / b.residentMass));
    }
    if (timing) {
        timing->pack += ms(t0, t1);
        timing->build += buildMs;
        timing->walk += walkMs + ms(t2, Clock::now());
        timing->nodes = b.nodeCount;
        ++timing->calls;
    }
    return Result::Done;
}

bool DeviceTree::residentPotentialEnergy(float gravityConstant, float softeningSquared, double &energy) {
    if (b.resident == 0) return false;
    bool ok = false;
    energy = potentialFrom(b.posMass, b.resident, gravityConstant, softeningSquared, ok);
    return ok;
}

#endif
