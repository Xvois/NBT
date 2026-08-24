#include "ForceKernel.h"

#ifdef NBT_HAVE_CUDA

#include <cuda_runtime.h>
#include <iostream>

namespace {
    constexpr int ThreadsPerBlock = 128;

    // Reused across steps, the tree and the particle count only change size rarely
    struct DeviceBuffers {
        DeviceNode *nodes = nullptr;
        size_t nodeCapacity = 0;
        float3 *positions = nullptr;
        size_t positionCapacity = 0;
        float3 *accelerations = nullptr;
        size_t accelerationCapacity = 0;
    };

    DeviceBuffers buffers;
    std::vector<float3> hostPositions;
    std::vector<float3> hostAccelerations;

    bool initialised = false;
    bool available = false;
    std::string status = "CUDA support has not been initialised.";

    void initialiseDevice() {
        if (initialised) return;
        initialised = true;

        int deviceCount = 0;
        if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0) {
            available = false;
            status = "No CUDA device found; forces run on the CPU.";
            return;
        }

        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) {
            available = false;
            status = "Failed to query the CUDA device; forces run on the CPU.";
            return;
        }

        available = true;
        status = std::string("Computing forces on ") + properties.name +
                 " (sm_" + std::to_string(properties.major * 10 + properties.minor) + ")";
    }

    template<typename T>
    bool reserveBuffer(T *&buffer, size_t &capacity, const size_t needed) {
        if (capacity >= needed) return true;

        if (buffer != nullptr) {
            cudaFree(buffer);
        }
        buffer = nullptr;
        capacity = 0;

        if (cudaMalloc(reinterpret_cast<void **>(&buffer), needed * sizeof(T)) != cudaSuccess) {
            return false;
        }

        capacity = needed;
        return true;
    }

    // One thread per particle walks the flat tree the same way resolveForce recurses on the CPU
    __global__ void resolveForcesKernel(
        const DeviceNode *nodes,
        const float3 *positions,
        float3 *accelerations,
        const int particleCount,
        const float thetaSquare,
        const float gravityConstant,
        const float softeningSquared
    ) {
        const int particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
        if (particleIndex >= particleCount) return;

        const float3 position = positions[particleIndex];
        float accelerationX = 0.0f;
        float accelerationY = 0.0f;
        float accelerationZ = 0.0f;

        int nodeIndex = 0;
        while (nodeIndex != -1) {
            const DeviceNode node = nodes[nodeIndex];

            // Only the terminator at the end of the array has no mass
            if (node.mass == 0) {
                nodeIndex = node.next;
                continue;
            }

            const float halfSize = node.size * 0.5f;

            const float offsetX = node.minX + halfSize - position.x;
            const float offsetY = node.minY + halfSize - position.y;
            const float offsetZ = node.minZ + halfSize - position.z;
            const float distanceSquared = offsetX * offsetX + offsetY * offsetY + offsetZ * offsetZ;

            const bool contains = position.x >= node.minX && position.x <= node.minX + node.size &&
                                  position.y >= node.minY && position.y <= node.minY + node.size &&
                                  position.z >= node.minZ && position.z <= node.minZ + node.size;

            const float quotientSquare = (node.size * node.size) / distanceSquared;

            if (!contains && quotientSquare < thetaSquare) {
                const float pseudoOffsetX = node.pseudoX - position.x;
                const float pseudoOffsetY = node.pseudoY - position.y;
                const float pseudoOffsetZ = node.pseudoZ - position.z;
                const float pseudoDistanceSquared = pseudoOffsetX * pseudoOffsetX +
                                                    pseudoOffsetY * pseudoOffsetY +
                                                    pseudoOffsetZ * pseudoOffsetZ;
                if (pseudoDistanceSquared > 0.0f) {
                    const float invDistance = 1.0f / sqrtf(pseudoDistanceSquared + softeningSquared);
                    const float invDistanceCubed = invDistance * invDistance * invDistance;
                    const float scale = gravityConstant * static_cast<float>(node.mass) * invDistanceCubed;
                    accelerationX += pseudoOffsetX * scale;
                    accelerationY += pseudoOffsetY * scale;
                    accelerationZ += pseudoOffsetZ * scale;
                }
                nodeIndex = node.next;
                continue;
            }

            // Children sit directly after the node, so anything but the following index means they exist
            if (node.next != nodeIndex + 1) {
                nodeIndex += 1;
                continue;
            }

            // Leaf, its pseudo particle is the particle the leaf holds
            const float directX = node.pseudoX - position.x;
            const float directY = node.pseudoY - position.y;
            const float directZ = node.pseudoZ - position.z;
            const float directDistanceSquared = directX * directX + directY * directY + directZ * directZ;
            if (directDistanceSquared > 0.0f) {
                const float invDistance = 1.0f / sqrtf(directDistanceSquared + softeningSquared);
                const float invDistanceCubed = invDistance * invDistance * invDistance;
                const float scale = gravityConstant * static_cast<float>(node.mass) * invDistanceCubed;
                accelerationX += directX * scale;
                accelerationY += directY * scale;
                accelerationZ += directZ * scale;
            }

            nodeIndex = node.next;
        }

        accelerations[particleIndex] = make_float3(accelerationX, accelerationY, accelerationZ);
    }
}

bool Cuda::isAvailable() {
    initialiseDevice();
    return available;
}

std::string Cuda::statusMessage() {
    initialiseDevice();
    return status;
}

void Cuda::resolveForces(
    const std::vector<DeviceNode> &nodes,
    std::vector<std::shared_ptr<Particle>> &particles,
    const float theta,
    const float gravityConstant,
    const float softeningSquared,
    float &maxAcceleration
) {
    if (!Cuda::isAvailable()) return;

    const int particleCount = static_cast<int>(particles.size());
    if (particleCount == 0) return;

    if (!reserveBuffer(buffers.nodes, buffers.nodeCapacity, nodes.size()) ||
        !reserveBuffer(buffers.positions, buffers.positionCapacity, particles.size()) ||
        !reserveBuffer(buffers.accelerations, buffers.accelerationCapacity, particles.size())) {
        available = false;
        status = "Failed to allocate CUDA buffers; forces run on the CPU.";
        std::cerr << status << std::endl;
        return;
    }

    hostPositions.resize(particles.size());
    for (int i = 0; i < particleCount; ++i) {
        const fVector3 position = particles[i]->getPosition();
        hostPositions[i] = make_float3(position.x, position.y, position.z);
    }

    cudaMemcpy(buffers.nodes, nodes.data(), nodes.size() * sizeof(DeviceNode), cudaMemcpyHostToDevice);
    cudaMemcpy(buffers.positions, hostPositions.data(), hostPositions.size() * sizeof(float3), cudaMemcpyHostToDevice);

    const int blocks = (particleCount + ThreadsPerBlock - 1) / ThreadsPerBlock;
    resolveForcesKernel<<<blocks, ThreadsPerBlock>>>(
        buffers.nodes,
        buffers.positions,
        buffers.accelerations,
        particleCount,
        theta * theta,
        gravityConstant,
        softeningSquared
    );

    const cudaError_t launchError = cudaGetLastError();
    if (launchError != cudaSuccess) {
        available = false;
        status = std::string("CUDA kernel launch failed: ") + cudaGetErrorString(launchError) + "; forces run on the CPU.";
        std::cerr << status << std::endl;
        return;
    }

    hostAccelerations.resize(particles.size());
    const cudaError_t copyError = cudaMemcpy(hostAccelerations.data(), buffers.accelerations,
                                             hostAccelerations.size() * sizeof(float3), cudaMemcpyDeviceToHost);
    if (copyError != cudaSuccess) {
        available = false;
        status = std::string("Failed to read accelerations back from the device: ") + cudaGetErrorString(copyError) +
                 "; forces run on the CPU.";
        std::cerr << status << std::endl;
        return;
    }

    for (int i = 0; i < particleCount; ++i) {
        const float3 acceleration = hostAccelerations[i];
        const fVector3 vector(acceleration.x, acceleration.y, acceleration.z);
        particles[i]->setAcceleration(vector);

        const float magnitude = sqrtf(acceleration.x * acceleration.x +
                                      acceleration.y * acceleration.y +
                                      acceleration.z * acceleration.z);
        if (magnitude > maxAcceleration) {
            maxAcceleration = magnitude;
        }
    }
}

#endif
