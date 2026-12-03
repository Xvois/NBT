#ifndef NBT_DEVICETREE_H
#define NBT_DEVICETREE_H

#include <memory>
#include <vector>

#include "DeviceNode.h"
#include "Particle.h"

// The whole force step on the GPU: Morton keys, a radix sort, the octree in the layout
// OctTree::flatten writes, and the tree walk. Built only with CUDA.
namespace DeviceTree {
    enum class Result { Done, TooDeep, Failed };

    // Milliseconds spent per phase, summed over calls
    struct Timing {
        double pack = 0.0, build = 0.0, walk = 0.0, unpack = 0.0;
        long calls = 0;
        int nodes = 0;
    };

    // TooDeep means two particles share a box at the deepest key level; the caller then builds
    // the tree on the CPU for that step
    Result resolveForces(std::vector<std::shared_ptr<Particle>> &particles, float treeScale, float theta,
                         float gravityConstant, float softeningSquared, float &maxAcceleration,
                         Timing *timing = nullptr);

    // The flat tree from the last call, terminator included, for checking against the CPU tree
    bool copyNodes(std::vector<DeviceNode> &nodes);

    // Softened potential energy, every pair summed once
    bool potentialEnergy(const std::vector<std::shared_ptr<Particle>> &particles, float gravityConstant,
                         float softeningSquared, double &energy);

    // The particles can instead stay on the device for the whole run, so a step never waits on the
    // host: upload once, then kick, drift and forces there, and download only to write a snapshot.
    bool upload(const std::vector<std::shared_ptr<Particle>> &particles);
    bool download(std::vector<std::shared_ptr<Particle>> &particles);
    bool uploadAccelerations(const std::vector<std::shared_ptr<Particle>> &particles);
    // v += a * kick, then x += v * drift, as Particle::kick and Particle::drift do
    void kickDrift(float kick, float drift);
    // Forces on the device-held particles, with the root box and the momentum correction done there
    Result residentForces(float minimumScale, float theta, float gravityConstant, float softeningSquared,
                          bool momentumCorrection, float &maxAcceleration, Timing *timing = nullptr);
    bool residentPotentialEnergy(float gravityConstant, float softeningSquared, double &energy);
}

#endif // NBT_DEVICETREE_H
