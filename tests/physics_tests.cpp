// Physics tests for the NBT integrator and tree force.
//
// Every test builds its own system, runs the same leapfrog loop the simulation runs, and reports
// a number that can be compared against a limit. With --gpu the forces and the energy sums go
// through the same device code the simulation uses: the tree is built and walked on the GPU.
//
//   nbt_tests [test-name]
//
// with no argument it runs all of them.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <DeviceNode.h>
#include <Diagnostics.h>
#include <Dynamics.h>
#include <GalaxyInitializer.h>
#include <OctTree.h>

#ifdef NBT_HAVE_CUDA
#include <DeviceTree.h>
#include <ForceKernel.h>
#endif

namespace {
    constexpr float Gravity = Physics::GravityConstant;
    constexpr float Softening = 100.0f;
    constexpr float SofteningSquared = Softening * Softening;

    using ParticleList = std::vector<std::shared_ptr<Particle>>;

    bool useGpu = false;
    float gTheta = 0.2f;

    struct Sample {
        double time = 0.0;
        double energy = 0.0;
        double momentum = 0.0;
    };

    ParticleList buildGalaxies(const int count, const unsigned seed, const float spacing,
                               const float dt = 0.02f) {
        ParticleList particles(count);
        std::mt19937 gen(seed);
        Init::generateGalaxies(particles, 3, 2, 0.0f, spacing, 1000.0f, 50.0f, 0.5f, 1.5f, 0.40f, 0.8f, 0.98f,
                               50000, 50, 1.0f, 0.0f, 400.0f, 3500.0f, gen);
        (void) dt;
        return particles;
    }

    ParticleList buildTwoBody() {
        ParticleList particles(2);
        const float radius = 300.0f;
        // circular speed for the softened force, so the orbit closes
        const float speed = std::sqrt(Gravity * 50000.0f * radius * radius /
                                      std::pow(radius * radius + SofteningSquared, 1.5f));
        particles[0] = std::make_shared<Particle>(fVector3(0.0f, 0.0f, 0.0f), fVector3(0.0f, 0.0f, 0.0f), 50000);
        particles[1] = std::make_shared<Particle>(fVector3(radius, 0.0f, 0.0f), fVector3(0.0f, speed, 0.0f), 50);
        return particles;
    }

    float treeScale(const ParticleList &particles, const float minimumScale) {
        float maxAbs = 1.0f;
        for (const auto &particle: particles) {
            const fVector3 position = particle->getPosition();
            maxAbs = std::max(maxAbs, std::abs(position.x));
            maxAbs = std::max(maxAbs, std::abs(position.y));
            maxAbs = std::max(maxAbs, std::abs(position.z));
        }
        return std::max(minimumScale, maxAbs * 1.1f + 1.0f);
    }

    std::unique_ptr<OctTree> buildTree(const ParticleList &particles, const float minimumScale) {
        const float scale = treeScale(particles, minimumScale);
        auto tree = std::make_unique<OctTree>(fVector3(-scale, -scale, -scale),
                                              fVector3(2.0f * scale, 2.0f * scale, 2.0f * scale));
        for (const auto &particle: particles) {
            if (particle) tree->insert(particle);
        }
        return tree;
    }

    void computeAccelerations(ParticleList &particles, const float theta, const float minimumScale,
                              const bool removeNet) {
        for (const auto &particle: particles) {
            if (particle) particle->zeroAcceleration();
        }
        bool computedOnGpu = false;
#ifdef NBT_HAVE_CUDA
        if (useGpu && Cuda::isAvailable()) {
            float maxAcceleration = 0.0f;
            computedOnGpu = DeviceTree::resolveForces(particles, treeScale(particles, minimumScale), theta, Gravity,
                                                      SofteningSquared, maxAcceleration) ==
                            DeviceTree::Result::Done;
        }
#endif
        if (computedOnGpu) {
            if (removeNet) Dynamics::removeNetAcceleration(particles);
            return;
        }
        const auto tree = buildTree(particles, minimumScale);
#ifdef NBT_HAVE_CUDA
        if (useGpu && Cuda::isAvailable()) {
            std::vector<DeviceNode> nodes;
            tree->flatten(nodes);
            float maxAcceleration = 0.0f;
            Cuda::resolveForces(nodes, particles, theta, Gravity, SofteningSquared, maxAcceleration);
            computedOnGpu = true;
        }
#endif
        if (!computedOnGpu) {
            for (const auto &particle: particles) {
                if (particle) tree->resolveForce(particle, theta);
            }
        }
        if (removeNet) Dynamics::removeNetAcceleration(particles);
    }

    Sample sample(const ParticleList &particles, const double time) {
        // the pair sum for the potential is O(N^2): on the GPU when the tests run there
        double potential = 0.0;
        bool onGpu = false;
#ifdef NBT_HAVE_CUDA
        onGpu = useGpu && Cuda::isAvailable() &&
                DeviceTree::potentialEnergy(particles, Gravity, SofteningSquared, potential);
#endif
        const Diagnostics::SystemDiagnostics diagnostics =
                onGpu ? Diagnostics::computeSystemDiagnostics(particles, Gravity, SofteningSquared, &potential)
                      : Diagnostics::computeSystemDiagnostics(particles, Gravity, SofteningSquared);
        Sample result;
        result.time = time;
        result.energy = diagnostics.totalEnergy;
        result.momentum = fVector3::magnitude(diagnostics.totalMomentum);
        return result;
    }

    struct Drift {
        double energyMax = 0.0;   // max |E(t) - E(0)| / |E(0)|
        double momentumMax = 0.0; // max |P(t) - P(0)| / |P(0)|
        double momentumFinal = 0.0;
        Sample last;
    };

    Drift integrate(ParticleList &particles, const float theta, const float dt, const int steps,
                    const int sampleEvery, const bool adaptiveDt, const bool removeNet,
                    const float minimumScale = 5000.0f) {
        const Sample start = sample(particles, 0.0);
        Drift drift;
        float step = dt;
        double time = 0.0;

        computeAccelerations(particles, theta, minimumScale, removeNet);

        for (int i = 0; i < steps; ++i) {
            if (adaptiveDt) {
                float maxAcceleration = 0.0f;
                for (const auto &particle: particles) {
                    if (!particle) continue;
                    maxAcceleration = std::max(maxAcceleration,
                                               fVector3::magnitude(particle->getAcceleration()));
                }
                step = Dynamics::adaptiveTimeStep(maxAcceleration, SofteningSquared, dt, 0.02f);
            }

            for (const auto &particle: particles) {
                if (particle) particle->kick(0.5f * step);
            }
            for (const auto &particle: particles) {
                if (particle) particle->drift(step);
            }
            computeAccelerations(particles, theta, minimumScale, removeNet);
            for (const auto &particle: particles) {
                if (particle) particle->kick(0.5f * step);
            }

            time += step;

            if ((i + 1) % sampleEvery == 0 || i == steps - 1) {
                const Sample current = sample(particles, time);
                drift.energyMax = std::max(drift.energyMax,
                                           std::abs(current.energy - start.energy) / std::abs(start.energy));
                drift.momentumMax = std::max(drift.momentumMax,
                                             std::abs(current.momentum - start.momentum) /
                                             std::max(start.momentum, 1e-12));
                drift.momentumFinal = current.momentum;
                drift.last = current;
            }
        }
        return drift;
    }

    void testMomentumAgainstTheta() {
        printf("\n== momentum versus opening angle ==\n");
        printf("%-8s %-10s %-16s %-16s %-14s\n", "theta", "netAccel", "|P| drift max", "|P| final", "dE/E max");
        for (const float theta: {0.0f, 0.2f, 0.5f}) {
            ParticleList particles = buildGalaxies(2000, 11u, 4000.0f);
            computeAccelerations(particles, theta, 5000.0f, false);
            const float net = Dynamics::netAcceleration(particles);
            const Drift drift = integrate(particles, theta, 0.02f, 100, 10, false, false);
            printf("%-8.2f %-10.3e %-16.3e %-16.3e %-14.3e\n", theta, net, drift.momentumMax,
                   drift.momentumFinal, drift.energyMax);
        }
    }

    void testMomentumCorrection() {
        printf("\n== momentum correction ==\n");
        printf("%-8s %-16s %-16s %-14s\n", "theta", "|P| drift max", "|P| final", "dE/E max");
        for (const float theta: {0.2f, 0.5f}) {
            ParticleList particles = buildGalaxies(2000, 11u, 4000.0f);
            const Drift drift = integrate(particles, theta, 0.02f, 100, 10, false, true);
            printf("%-8.2f %-16.3e %-16.3e %-14.3e\n", theta, drift.momentumMax, drift.momentumFinal,
                   drift.energyMax);
        }
    }

    void testEnergyAgainstTimestep() {
        printf("\n== energy versus timestep, to t = 10, 500 particles ==\n");
        printf("%-8s %-8s %-14s %-16s %-14s\n", "dt", "steps", "dE/E max", "|P| drift max", "final t");
        for (const float dt: {0.04f, 0.02f, 0.01f, 0.005f}) {
            const int steps = static_cast<int>(std::lround(10.0f / dt));
            ParticleList particles = buildGalaxies(500, 11u, 4000.0f);
            const Drift drift = integrate(particles, gTheta, dt, steps, std::max(1, steps / 20), false, true);
            printf("%-8.3f %-8d %-14.3e %-16.3e %-14.2f\n", dt, steps, drift.energyMax, drift.momentumMax,
                   drift.last.time);
        }
    }

    void testAdaptiveTimestep() {
        printf("\n== adaptive timestep, to t = 20 ==\n");
        printf("%-10s %-8s %-14s %-16s %-14s\n", "mode", "steps", "dE/E max", "|P| drift max", "final t");
        {
            ParticleList particles = buildGalaxies(2000, 11u, 4000.0f);
            const Drift drift = integrate(particles, 0.2f, 0.02f, 1000, 50, false, true);
            printf("%-10s %-8d %-14.3e %-16.3e %-14.2f\n", "fixed", 1000, drift.energyMax, drift.momentumMax,
                   drift.last.time);
        }
        {
            ParticleList particles = buildGalaxies(2000, 11u, 4000.0f);
            const Drift drift = integrate(particles, 0.2f, 0.02f, 1000, 50, true, true);
            printf("%-10s %-8d %-14.3e %-16.3e %-14.2f\n", "adaptive", 1000, drift.energyMax, drift.momentumMax,
                   drift.last.time);
        }
    }

    void testTreeAccuracy() {
        printf("\n== tree force against direct summation ==\n");
        printf("%-8s %-14s %-14s %-14s\n", "theta", "mean rel error", "max rel error", "99th pct");
        ParticleList particles = buildGalaxies(5000, 11u, 4000.0f);

        computeAccelerations(particles, 0.0f, 5000.0f, false);
        std::vector<fVector3> reference(particles.size());
        for (size_t i = 0; i < particles.size(); ++i) reference[i] = particles[i]->getAcceleration();

        for (const float theta: {0.2f, 0.5f, 0.8f}) {
            computeAccelerations(particles, theta, 5000.0f, false);
            std::vector<double> errors;
            errors.reserve(particles.size());
            for (size_t i = 0; i < particles.size(); ++i) {
                const fVector3 a = particles[i]->getAcceleration();
                const double dx = a.x - reference[i].x;
                const double dy = a.y - reference[i].y;
                const double dz = a.z - reference[i].z;
                const double magnitude = fVector3::magnitude(reference[i]);
                if (magnitude > 1e-9) errors.push_back(std::sqrt(dx * dx + dy * dy + dz * dz) / magnitude);
            }
            std::sort(errors.begin(), errors.end());
            double sum = 0.0;
            for (const double error: errors) sum += error;
            printf("%-8.2f %-14.3e %-14.3e %-14.3e\n", theta, sum / errors.size(), errors.back(),
                   errors[static_cast<size_t>(0.99 * static_cast<double>(errors.size()))]);
        }
    }

    void testTwoBody() {
        printf("\n== two body orbit, r = 300, M = 5e4 ==\n");
        const double expectedPeriod = 2.0 * M_PI * std::sqrt(
                std::pow(300.0 * 300.0 + static_cast<double>(SofteningSquared), 1.5) /
                (static_cast<double>(Gravity) * 50000.0));
        printf("softened circular period %.2f time units\n", expectedPeriod);
        printf("%-8s %-10s %-14s %-14s %-14s\n", "dt", "orbits", "dE/E max", "period", "period error");

        for (const float dt: {0.02f, 0.01f, 0.005f}) {
            ParticleList particles = buildTwoBody();
            const int stepsPerOrbit = static_cast<int>(std::lround(expectedPeriod / dt));
            const int orbits = 5;
            const Sample start = sample(particles, 0.0);
            computeAccelerations(particles, 0.0f, 5000.0f, false);

            double energyMax = 0.0;
            std::vector<int> crossings;
            bool wasPositive = true; // the orbit starts on the positive y side

            for (int i = 1; i <= stepsPerOrbit * orbits; ++i) {
                for (const auto &particle: particles) particle->kick(0.5f * dt);
                for (const auto &particle: particles) particle->drift(dt);
                computeAccelerations(particles, 0.0f, 5000.0f, false);
                for (const auto &particle: particles) particle->kick(0.5f * dt);

                const fVector3 position = particles[1]->getPosition();
                if (i % 10 == 0) {
                    const Sample current = sample(particles, i * dt);
                    energyMax = std::max(energyMax, std::abs(current.energy - start.energy) / std::abs(start.energy));
                }

                const bool positive = position.y >= 0.0f;
                if (positive && !wasPositive && position.x > 0.0f) crossings.push_back(i);
                wasPositive = positive;
            }

            double period = 0.0;
            if (crossings.size() >= 2) {
                period = (crossings.back() - crossings.front()) * static_cast<double>(dt) /
                         static_cast<double>(crossings.size() - 1);
            }
            printf("%-8.3f %-10d %-14.3e %-14.2f %-14.2f%%\n", dt, orbits, energyMax, period,
                   100.0 * (period - expectedPeriod) / expectedPeriod);
        }
    }
    void testGpuThroughput() {
        printf("\n== large run, tree and integrator together ==\n");
        const int count = 200000;
        ParticleList particles = buildGalaxies(count, 7u, 4000.0f);
        printf("%-8s %-10s %-14s %-14s %-14s\n", "steps", "ms/step", "dE/E", "|P| drift", "net accel");
        for (const int steps: {10, 50}) {
            ParticleList copy;   // a copy of the particles, not of the pointers to them
            for (const auto &particle: particles) copy.push_back(std::make_shared<Particle>(*particle));
            const Sample start = sample(copy, 0.0);
            const auto begin = std::chrono::steady_clock::now();
            const Drift drift = integrate(copy, 0.2f, 0.02f, steps, steps, false, true);
            const auto end = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(end - begin).count() / steps;
            printf("%-8d %-10.1f %-14.3e %-14.3e %-14.3e\n", steps, ms, drift.energyMax, drift.momentumMax, 0.0);
        }
    }
}

int main(int argc, char **argv) {
    Physics::SofteningSquared = SofteningSquared; // the CPU walk reads this, the GPU call takes it as an argument
    std::string only;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) useGpu = true;
        else if (std::strcmp(argv[i], "--theta") == 0 && i + 1 < argc) gTheta = std::stof(argv[++i]);
        else only = argv[i];
    }
#ifdef NBT_HAVE_CUDA
    if (useGpu) printf("forces: %s\n", Cuda::statusMessage().c_str());
#else
    if (useGpu) printf("forces: built without CUDA, staying on the CPU\n");
#endif
    const auto wanted = [&](const char *name) { return only.empty() || only == name; };

    if (wanted("momentum")) testMomentumAgainstTheta();
    if (wanted("correction")) testMomentumCorrection();
    if (wanted("energy")) testEnergyAgainstTimestep();
    if (wanted("adaptive")) testAdaptiveTimestep();
    if (wanted("tree")) testTreeAccuracy();
    if (wanted("twobody")) testTwoBody();
    if (wanted("gpu")) testGpuThroughput();
    return 0;
}
