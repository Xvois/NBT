#ifndef GALAXY_INITIALIZER_H
#define GALAXY_INITIALIZER_H

#include <vector>
#include <memory>
#include <random>
#include "Particle.h"
#include "fVector3.h"

namespace Init {
// Where each galaxy was put, and the halo it was given.
struct GalaxyCentre {
    fVector3 position;
    fVector3 velocity;
    float haloMass;
    float haloScaleRadius;
    float haloRadius;
    fVector3 axis;             // spin axis of the disc
    int core = -1;             // index of the core particle
    int discBegin = 0, discEnd = 0;
};

// Populate `particles` (already sized) with a central core at index 0 and
// distribute the remaining particles across `galaxyCount` spiral galaxies.
// The function writes into particles[1..]. It uses Physics::SofteningSquared
// (global) for softened velocity computations.
void generateGalaxies(
    std::vector<std::shared_ptr<Particle>> &particles,
    int armCount,
    int galaxyCount,
    float galaxyRadius,
    float galaxyRadiusSpacing,
    float diskRadius,
    float diskThickness,
    float armTurns,
    float armSpread,
    float interArmFraction,
    float interArmSpread,
    float speedScale,
    int coreMass,
    int particleMass,
    float secondaryMassScale,
    float haloMass,
    float haloScaleRadius,
    float haloRadius,
    std::mt19937 &gen,
    bool haloPerGalaxy = false,
    std::vector<GalaxyCentre> *centres = nullptr
);

// Pseudo-isothermal dark matter halo, isotropic and in equilibrium with the circular speed.
void generateHalo(
    std::vector<std::shared_ptr<Particle>> &particles,
    int count,
    float totalMass,
    float scaleRadius,
    float radius,
    std::mt19937 &gen,
    const fVector3 &centre = fVector3(0.0f, 0.0f, 0.0f),
    const fVector3 &bulkVelocity = fVector3(0.0f, 0.0f, 0.0f)
);

// Enclosed mass of that halo inside r.
float haloMassWithin(float r, float totalMass, float scaleRadius, float radius);

}

#endif // GALAXY_INITIALIZER_H

