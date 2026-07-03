#ifndef NBT_FORCEKERNEL_H
#define NBT_FORCEKERNEL_H

#include <memory>
#include <string>
#include <vector>

#include "DeviceNode.h"
#include "Particle.h"

namespace Cuda {
    // True when the binary was built with CUDA and a usable device was found
    bool isAvailable();

    std::string statusMessage();

    // Resolves the softened gravitational force on every particle using the flat tree.
    // Device buffers are allocated once and reused while the particle count stays the same.
    void resolveForces(
        const std::vector<DeviceNode> &nodes,
        std::vector<std::shared_ptr<Particle>> &particles,
        float theta,
        float gravityConstant,
        float softeningSquared,
        float &maxAcceleration
    );
}

#endif // NBT_FORCEKERNEL_H
