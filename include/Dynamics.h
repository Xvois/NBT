#ifndef NBT_DYNAMICS_H
#define NBT_DYNAMICS_H

#include <memory>
#include <vector>

#include "Particle.h"

namespace Dynamics {
    // A Barnes-Hut walk does not conserve momentum: a particle and the pseudo particle that
    // stands in for its neighbours feel different forces, so the pair is not equal and opposite.
    // Subtracting the mass weighted mean acceleration each step puts the system back in its own
    // centre of mass frame, which is where an isolated system belongs.
    void removeNetAcceleration(std::vector<std::shared_ptr<Particle>> &particles);

    // Largest mean acceleration, |sum m a| / sum m, in the system. Used to show what the
    // correction above is removing.
    float netAcceleration(const std::vector<std::shared_ptr<Particle>> &particles);

    // Timestep from the acceleration: sqrt(softening / a_max) times a safety factor, capped at
    // dtMax. Falls back to dtMax when the accelerations are small enough not to matter.
    float adaptiveTimeStep(float maxAcceleration, float softeningSquared, float dtMax, float safety);
}

#endif // NBT_DYNAMICS_H
