#ifndef NBT_EQUILIBRIUM_H
#define NBT_EQUILIBRIUM_H

#include <memory>
#include <random>
#include <vector>

#include "Particle.h"
#include "fVector3.h"

namespace Init {

// One galaxy as laid out by the initialiser: its core, its disc stars and its dark matter halo,
// each a contiguous run of indices.
struct GalaxyLayout {
    int core = -1;
    int discBegin = 0, discEnd = 0;
    int haloBegin = 0, haloEnd = 0;
    fVector3 axis;
};

// Replace the velocities of the disc stars and halo particles with ones in equilibrium with the
// accelerations already stored on the particles (one force evaluation of the full system).
// Discs get the circular speed measured from the radial pull, a radial dispersion that sets the
// Toomre Q, and the asymmetric drift that dispersion implies. Haloes get isotropic speeds from the
// spherical Jeans equation in the measured potential.
void equilibriumVelocities(std::vector<std::shared_ptr<Particle>> &particles,
                           const std::vector<GalaxyLayout> &galaxies, float toomreQ, std::mt19937 &gen);

}

#endif // NBT_EQUILIBRIUM_H
