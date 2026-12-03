#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
#include <algorithm>
#include <cmath>
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <chrono>
#include <thread>
#include <string>
#include <memory>

#include "OctTree.h"
#include "Particle.h"
#include "Diagnostics.h"
#include "Hdf5SnapshotWriter.h"
#include "GalaxyInitializer.h"
#include "ForceKernel.h"
#include "DeviceTree.h"
#include "Equilibrium.h"
#include "Dynamics.h"

/*
 * 1000 - Base 224.027ms
 * 1000 - Reserve - 187.878ms
 * 1000 - // + QuotientSqr - 166.364ms
 * 1000 - // + Vector class fixes - 152.871ms
 * 1000 - Force resolution in tree - 120.912ms
 * 1000 - // + Hierarchical pseudos - 89.0132ms
 * 1000 - // + minor tweaks - 76.0814ms
 * 1000 - O2 optimisation - 12.7235ms
 * 20000 - CUDA forces only, 2080 Ti - 8.3ms
*/

namespace Graphics {
    float cameraAngle = 0.0f;
    float cameraRadius = 200.0f;
    float cameraSpeed = 0.001f;

    void renderParticles(const std::vector<std::shared_ptr<Particle> > &particles) {
        glEnable(GL_BLEND); // Enable blending
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); // Set the blend function

        glPointSize(2.0f);
        for (size_t i = 0; i < particles.size(); ++i) {
            if (i == 0) {
                glColor4f(1.0f, 1.0f, 0.2f, 1.0f); // Highlight the core
            } else {
                glColor4f(1.0f, 1.0f, 1.0f, 1.0f); // Set color to white with transparency for the rest
            }
            fVector3 pos = particles[i]->getPosition();
            glBegin(GL_POINTS);
            glVertex3f(pos.x, pos.y, pos.z);
            glEnd();
        }

        glDisable(GL_BLEND); // Disable blending
    }

    GLFWwindow *initGraphics(int width, int height, float projectionExtent) {
        if (!glfwInit()) {
            std::cerr << "Failed to initialize GLFW" << std::endl;
            return nullptr;
        }

        GLFWwindow *window = glfwCreateWindow(width, height, "Particle Simulation", nullptr, nullptr);
        if (!window) {
            std::cerr << "Failed to create GLFW window" << std::endl;
            glfwTerminate();
            return nullptr;
        }

        glfwMakeContextCurrent(window);
        glewExperimental = GL_TRUE;
        if (glewInit() != GLEW_OK) {
            std::cerr << "Failed to initialize GLEW" << std::endl;
            return nullptr;
        }

        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glPointSize(0.25f);
        glEnable(GL_POINT_SMOOTH);
        glHint(GL_POINT_SMOOTH_HINT, GL_NICEST);

        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glOrtho(-projectionExtent, projectionExtent, -projectionExtent, projectionExtent, -projectionExtent, projectionExtent);
        glMatrixMode(GL_MODELVIEW);

        return window;
    }

    void updateCamera() {
        Graphics::cameraAngle += Graphics::cameraSpeed;

        float camX = 0.25f * Graphics::cameraRadius * cos(cameraAngle);
        float camZ = 0.25f * Graphics::cameraRadius * sin(cameraAngle);
        float camY = 0.25f * Graphics::cameraRadius * sin(Graphics::cameraAngle); // Slightly tilt the camera
        glLoadIdentity();
        gluLookAt(camX, camY, camZ, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f);
    }
}

struct Config {
    int particleCount = 0;
    int armCount = 3;
    // Number of separate galaxies to generate (spread around central core)
    int galaxyCount = 2;
    // Distance of the first galaxy center from origin (0 = centered)
    float galaxyRadius = 0.0f;
    // Radial spacing between successive galaxy centers
    float galaxyRadiusSpacing = 2000.0f;
    float diskRadius = 1000.0f;
    // Reduce disk thickness and angular jitter for a more stable initial disk
    float diskThickness = 50.0f;
    float armTurns = 0.5f;
    // Make arms only slightly denser than the background:
    // Increase the fraction of inter-arm particles so arms are only a bit
    // denser than the background, and broaden arm spread to avoid tight packing.
    // Aim for roughly ~52% in arms / 48% inter-arm.
    float armSpread = 1.5f;           // wider arms (less tight)
    float interArmFraction = 0.40f;   // ~52% in arms, 48% in inter-arm
    float interArmSpread = 0.8f;      // broader inter-arm jitter
    // Slightly under-speed particles to avoid initially super-virial system
    float speedScale = 0.98f;
    int coreMass = 50000;
    int particleMass = 50;
    // Increase softening length (length units) to avoid large central accelerations
    float orbitSoftening = 100.0f;
    float globalDt = 0.02f;
    float theta = 0.2f;
    float scale = 5000.0f;
    int windowWidth = 800;
    int windowHeight = 600;
    float projectionExtent = 2000.0f;
    float cameraRadius = 200.0f;
    float cameraSpeed = 0.001f;
    bool showTree = true;
    bool exportSnapshots = true;
    bool useGpu = true;
    bool momentumCorrection = true;
    bool adaptiveDt = true;
    float dtSafety = 0.02f;
    float secondaryMassScale = 1.0f;
    float haloMass = 5.0e6f;
    float haloScaleRadius = 400.0f;
    float haloRadius = 3500.0f;
    int haloParticles = 12000;
    bool haloPerGalaxy = false;
    bool cpuTree = false;
    bool removeHalo = false;
    float toomreQ = 1.5f;
    float relaxTime = 0.0f;
    int exportEvery = 50;
    std::string exportFile = "simulation.hd5";
    bool useSeed = false;
    unsigned int seed = 0;
    bool headless = false;
    int steps = 0;
};

static bool parseInt(const char *value, int &out) {
    try {
        size_t idx = 0;
        int parsed = std::stoi(value, &idx);
        if (idx != std::string(value).size()) return false;
        out = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parseUInt(const char *value, unsigned int &out) {
    try {
        size_t idx = 0;
        unsigned long parsed = std::stoul(value, &idx);
        if (idx != std::string(value).size()) return false;
        out = static_cast<unsigned int>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

static bool parseFloat(const char *value, float &out) {
    try {
        size_t idx = 0;
        float parsed = std::stof(value, &idx);
        if (idx != std::string(value).size()) return false;
        out = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

static void printUsage(const char *exeName) {
    std::cout << "Usage: " << exeName << " [options]\n"
              << "  --particles N            Number of particles\n"
              << "  --export                 Enable snapshot export\n"
              << "  --no-export              Disable snapshot export\n"
              << "  --export-file PATH       Output .hd5/.h5 file path\n"
              << "  --export-every N         Steps between snapshots\n"
              << "  --orbit-softening S      Softening length\n"
              << "  --global-dt S            Global dt\n"
              << "  --theta T                Barnes-Hut opening angle\n"
              << "  --gpu                    Compute forces on the GPU (CUDA)\n"
              << "  --no-gpu                 Compute forces on the CPU\n"
              << "  --no-momentum-correction Leave the net acceleration in the system\n"
              << "  --fixed-dt               Use one timestep instead of the adaptive one\n"
              << "  --dt-safety S            Safety factor in the adaptive timestep\n"
              << "  --secondary-mass-scale S Mass of the second galaxy relative to the first\n"
              << "  --inter-arm-fraction F   Fraction of disc particles between the arms\n"
              << "  --arm-spread S           Angular scatter of the arms\n"
              << "  --halo-mass M            Dark matter mass inside the halo radius\n"
              << "  --halo-scale-radius S    Pseudo-isothermal scale radius\n"
              << "  --halo-radius S          Outer edge of the halo\n"
              << "  --halo-particles N       Number of dark matter particles\n"
              << "  --halo-per-galaxy        Give every galaxy its own halo, scaled with its mass\n"
              << "  --cpu-tree               Build the tree on the CPU even when the GPU could\n"
              << "  --toomre-q Q             Disc stability for the starting velocities (0 keeps the old cold start)\n"
              << "  --remove-halo            Set the velocities with the halo, then run without it\n"
              << "  --relax T                Run each galaxy alone for time T first, so it starts settled\n"
              << "  --headless               Run without opening a window\n"
              << "  --steps N                Stop after N iterations, required when headless\n"
              << "  --seed N                 Random seed (uint)\n"
              << "  --help                   Show this help\n";
}

static bool parseArgs(int argc, char **argv, Config &config, bool &particleCountProvided, bool &showHelp) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            showHelp = true;
            return true;
        } else if (arg == "--export") {
            config.exportSnapshots = true;
        } else if (arg == "--no-export") {
            config.exportSnapshots = false;
        } else if (arg == "--particles" && i + 1 < argc) {
            if (!parseInt(argv[++i], config.particleCount)) return false;
            particleCountProvided = true;
        } else if (arg == "--export-file" && i + 1 < argc) {
            config.exportFile = argv[++i];
        } else if (arg == "--export-every" && i + 1 < argc) {
            if (!parseInt(argv[++i], config.exportEvery)) return false;
        } else if (arg == "--orbit-softening" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.orbitSoftening)) return false;
        } else if (arg == "--galaxy-count" && i + 1 < argc) {
            if (!parseInt(argv[++i], config.galaxyCount)) return false;
        } else if (arg == "--galaxy-radius" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.galaxyRadius)) return false;
        } else if (arg == "--galaxy-radius-spacing" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.galaxyRadiusSpacing)) return false;
        } else if (arg == "--global-dt" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.globalDt)) return false;
        } else if (arg == "--theta" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.theta)) return false;
        } else if (arg == "--gpu") {
            config.useGpu = true;
        } else if (arg == "--no-gpu") {
            config.useGpu = false;
        } else if (arg == "--no-momentum-correction") {
            config.momentumCorrection = false;
        } else if (arg == "--fixed-dt") {
            config.adaptiveDt = false;
        } else if (arg == "--dt-safety" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.dtSafety)) return false;
        } else if (arg == "--secondary-mass-scale" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.secondaryMassScale)) return false;
        } else if (arg == "--inter-arm-fraction" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.interArmFraction)) return false;
        } else if (arg == "--arm-spread" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.armSpread)) return false;
        } else if (arg == "--halo-mass" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.haloMass)) return false;
        } else if (arg == "--halo-scale-radius" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.haloScaleRadius)) return false;
        } else if (arg == "--halo-radius" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.haloRadius)) return false;
        } else if (arg == "--halo-particles" && i + 1 < argc) {
            if (!parseInt(argv[++i], config.haloParticles)) return false;
        } else if (arg == "--relax" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.relaxTime)) return false;
        } else if (arg == "--remove-halo") {
            config.removeHalo = true;
        } else if (arg == "--toomre-q" && i + 1 < argc) {
            if (!parseFloat(argv[++i], config.toomreQ)) return false;
        } else if (arg == "--cpu-tree") {
            config.cpuTree = true;
        } else if (arg == "--halo-per-galaxy") {
            config.haloPerGalaxy = true;
        } else if (arg == "--headless") {
            config.headless = true;
        } else if (arg == "--steps" && i + 1 < argc) {
            if (!parseInt(argv[++i], config.steps)) return false;
        } else if (arg == "--seed" && i + 1 < argc) {
            if (!parseUInt(argv[++i], config.seed)) return false;
            config.useSeed = true;
        } else {
            std::cerr << "Unknown or incomplete option: " << arg << "\n";
            return false;
        }
    }

    return true;
}


void applyGravitationalForce(std::shared_ptr<Particle> &p, const OctTree &tree, float theta) {
    tree.resolveForce(p, theta);
}

static float computeTreeScale(const std::vector<std::shared_ptr<Particle>> &particles, float minimumScale) {
    float maxAbsCoordinate = 1.0f;
    for (const auto &particle : particles) {
        const fVector3 position = particle->getPosition();
        maxAbsCoordinate = std::max(maxAbsCoordinate, std::abs(position.x));
        maxAbsCoordinate = std::max(maxAbsCoordinate, std::abs(position.y));
        maxAbsCoordinate = std::max(maxAbsCoordinate, std::abs(position.z));
    }
    return std::max(minimumScale, maxAbsCoordinate * 1.1f + 1.0f);
}

// Forces for one step. On the GPU the tree is built on the device and never exists on the host;
// the pointer tree is built only for the CPU path, or when the viewer draws it.
static std::unique_ptr<OctTree> computeForces(
    std::vector<std::shared_ptr<Particle>> &particles,
    float theta,
    float minimumScale,
    bool useGpu,
    bool momentumCorrection,
    bool needHostTree,
    float &maxAcceleration,
    double *treeSeconds,
    double *forceSeconds
) {
    using Clock = std::chrono::high_resolution_clock;
    const auto seconds = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    for (auto &particle : particles) {
        particle->zeroAcceleration();
    }
    maxAcceleration = 0.0f;
    const float treeScale = computeTreeScale(particles, minimumScale);
    std::unique_ptr<OctTree> tree;
    bool computedOnGpu = false;

#ifdef NBT_HAVE_CUDA
    if (useGpu && Cuda::isAvailable() && !needHostTree) {
        DeviceTree::Timing timing;
        const auto result = DeviceTree::resolveForces(particles, treeScale, theta, Physics::GravityConstant,
                                                      Physics::SofteningSquared, maxAcceleration, &timing);
        computedOnGpu = result == DeviceTree::Result::Done;
        if (computedOnGpu) {
            if (treeSeconds != nullptr) *treeSeconds = (timing.pack + timing.build) / 1000.0;
            if (forceSeconds != nullptr) *forceSeconds = (timing.walk + timing.unpack) / 1000.0;
        }
    }
#endif

    if (!computedOnGpu) {
        const auto treeStart = Clock::now();
        tree = std::make_unique<OctTree>(
            fVector3(-treeScale, -treeScale, -treeScale),
            fVector3(2.0f * treeScale, 2.0f * treeScale, 2.0f * treeScale)
        );
        for (const auto &particle : particles) {
            tree->insert(particle);
        }
        const auto forceStart = Clock::now();
        if (treeSeconds != nullptr) *treeSeconds = seconds(treeStart, forceStart);

        bool walkedOnGpu = false;
#ifdef NBT_HAVE_CUDA
        if (useGpu && Cuda::isAvailable()) {
            std::vector<DeviceNode> nodes;
            tree->flatten(nodes);
            Cuda::resolveForces(nodes, particles, theta, Physics::GravityConstant, Physics::SofteningSquared,
                                maxAcceleration);
            walkedOnGpu = true;
        }
#endif
        if (!walkedOnGpu) {
            for (size_t i = 0; i < particles.size(); ++i) {
                if (!particles[i]) continue;
                applyGravitationalForce(particles[i], *tree, theta);
                const float acc = fVector3::magnitude(particles[i]->getAcceleration());
                maxAcceleration = std::max(maxAcceleration, acc);
            }
        }
        if (forceSeconds != nullptr) *forceSeconds = seconds(forceStart, Clock::now());
    }

    // The tree does not conserve momentum, so the system is nudged back into its own frame
    if (momentumCorrection) {
        Dynamics::removeNetAcceleration(particles);
    }

    return tree;
}

// Energy, momentum and centre of mass for a snapshot. The pair sum for the potential is O(N^2),
// so it runs on the GPU when there is one.
static Diagnostics::SystemDiagnostics snapshotDiagnostics(const std::vector<std::shared_ptr<Particle>> &particles,
                                                          bool useGpu, float softeningSquared) {
#ifdef NBT_HAVE_CUDA
    double potential = 0.0;
    if (useGpu && Cuda::isAvailable() &&
        DeviceTree::potentialEnergy(particles, Physics::GravityConstant, softeningSquared, potential)) {
        return Diagnostics::computeSystemDiagnostics(particles, Physics::GravityConstant, softeningSquared, &potential);
    }
#endif
    return Diagnostics::computeSystemDiagnostics(particles, Physics::GravityConstant, softeningSquared);
}

int main(int argc, char **argv) {
    Config config;
    bool particleCountProvided = false;
    bool showHelp = false;

    // Parse command-line arguments
    if (!parseArgs(argc, argv, config, particleCountProvided, showHelp)) {
        printUsage(argv[0]);
        return 1;
    }
    if (showHelp) {
        return 0;
    }

    // If particle count was not provided, ask the user
    if (!particleCountProvided) {
        std::cout << "Enter the number of particles: ";
        std::cin >> config.particleCount;
    }
    if (config.particleCount <= 0) {
        std::cerr << "Particle count must be greater than 0.\n";
        return 1;
    }
    if (config.exportEvery <= 0) {
        std::cerr << "Export interval must be greater than 0.\n";
        return 1;
    }
    if (config.armCount <= 0) {
        std::cerr << "Arm count must be greater than 0.\n";
        return 1;
    }
    if (config.diskRadius <= 0.0f || config.scale <= 0.0f) {
        std::cerr << "Disk radius and scale must be greater than 0.\n";
        return 1;
    }
    if (config.globalDt <= 0.0f) {
        std::cerr << "global-dt must be greater than 0.\n";
        return 1;
    }
    if (config.headless && config.steps <= 0) {
        std::cerr << "Headless runs need --steps greater than 0.\n";
        return 1;
    }

    Graphics::cameraRadius = config.cameraRadius;
    Graphics::cameraSpeed = config.cameraSpeed;

#ifdef NBT_HAVE_CUDA
    if (config.useGpu) {
        std::cout << Cuda::statusMessage() << std::endl;
    } else {
        std::cout << "GPU forces disabled; computing on the CPU." << std::endl;
    }
#else
    if (config.useGpu) {
        std::cout << "CUDA support is disabled at build time; forces run on the CPU." << std::endl;
    }
#endif

    GLFWwindow *window = nullptr;
    if (!config.headless) {
        window = Graphics::initGraphics(config.windowWidth, config.windowHeight, config.projectionExtent);
        if (window == nullptr) {
            return -1;
        }
    }

    double sumChrono = 0.0;
    double sumTreeTime = 0.0;
    double sumExportTime = 0.0;
    double sumForceTime = 0.0;
    int totalIterations = 0;

    const int discParticles = config.particleCount;
    const int armCount = config.armCount;
    const float diskRadius = config.diskRadius;
    const float diskThickness = config.diskThickness;
    const float armTurns = config.armTurns;
    const float armSpread = config.armSpread;
    const float interArmFraction = config.interArmFraction;
    const float interArmSpread = config.interArmSpread;
    const float speedScale = config.speedScale;
    const int coreMass = config.coreMass;
    const int particleMass = config.particleMass;
    const float orbitSoftening = config.orbitSoftening;
    float dt = config.globalDt;
    const float theta = config.theta;


    std::vector<std::shared_ptr<Particle> > particles(discParticles);

    // Randomly generate particle positions
    std::random_device rd;
    std::mt19937 gen(config.useSeed ? config.seed : rd());
    std::uniform_real_distribution<> dis(0.0, 1.0);
    std::uniform_real_distribution<> angleJitter(-armSpread, armSpread);
    std::uniform_real_distribution<> interArmJitter(-interArmSpread, interArmSpread);
    std::uniform_real_distribution<> thicknessJitter(-diskThickness * 0.5f, diskThickness * 0.5f);

    // Set the runtime softening (Plummer softening length squared) from config
    Physics::SofteningSquared = orbitSoftening * orbitSoftening;

    // Generate galaxies (fills particles including particles[0] core)
    std::vector<Init::GalaxyCentre> centres;
    Init::generateGalaxies(
        particles,
        armCount,
        config.galaxyCount,
        config.galaxyRadius,
        config.galaxyRadiusSpacing,
        diskRadius,
        diskThickness,
        armTurns,
        armSpread,
        interArmFraction,
        interArmSpread,
        speedScale,
        coreMass,
        particleMass,
        config.secondaryMassScale,
        config.haloMass,
        config.haloScaleRadius,
        config.haloRadius,
        gen,
        config.haloPerGalaxy,
        &centres
    );

    // Dark matter appended after the discs: one halo round the main galaxy, or one per galaxy that
    // moves with it, with the particle count scaled so every halo particle has the same mass
    std::vector<Init::GalaxyLayout> layout;
    for (const auto &c : centres) {
        Init::GalaxyLayout g;
        g.core = c.core;
        g.discBegin = c.discBegin;
        g.discEnd = c.discEnd;
        g.axis = c.axis;
        layout.push_back(g);
    }
    if (config.haloPerGalaxy) {
        for (size_t k = 0; k < centres.size(); ++k) {
            const auto &c = centres[k];
            const int count = static_cast<int>(std::lround(config.haloParticles * c.haloMass / config.haloMass));
            layout[k].haloBegin = static_cast<int>(particles.size());
            Init::generateHalo(particles, count, c.haloMass, c.haloScaleRadius, c.haloRadius, gen, c.position,
                               c.velocity);
            layout[k].haloEnd = static_cast<int>(particles.size());
        }
    } else {
        if (!layout.empty()) layout[0].haloBegin = static_cast<int>(particles.size());
        Init::generateHalo(particles, config.haloParticles, config.haloMass, config.haloScaleRadius,
                           config.haloRadius, gen);
        if (!layout.empty()) layout[0].haloEnd = static_cast<int>(particles.size());
    }

    // Velocities in equilibrium with the forces the particles actually feel: one force evaluation
    // of the whole system, then circular speeds, a Toomre-stable dispersion and the halo's Jeans speeds
    if (config.toomreQ > 0.0f) {
        float maxAcc = 0.0f;
        computeForces(particles, config.theta, config.scale, config.useGpu, false, false, maxAcc, nullptr, nullptr);
        Init::equilibriumVelocities(particles, layout, config.toomreQ, gen);
    }

    // Let each galaxy settle on its own before the run starts. A disc drawn from smooth profiles is
    // not yet the disc it becomes: it forms its bar and arms in the first few rotations. Running each
    // galaxy alone in its own frame for --relax time units, then putting it back where it was, means
    // the run opens on settled galaxies instead of on that transient.
    if (config.relaxTime > 0.0f) {
        const int relaxSteps = static_cast<int>(std::lround(config.relaxTime / config.globalDt));
        for (const auto &g : layout) {
            std::vector<std::shared_ptr<Particle>> galaxy;
            galaxy.push_back(particles[g.core]);
            for (int i = g.discBegin; i < g.discEnd; ++i) galaxy.push_back(particles[i]);
            for (int i = g.haloBegin; i < g.haloEnd; ++i) galaxy.push_back(particles[i]);
            const fVector3 centre = particles[g.core]->getPosition();
            const fVector3 bulk = particles[g.core]->getVelocity();
            for (auto &q : galaxy) {
                q->setPosition(q->getPosition() - centre);
                q->setVelocity(q->getVelocity() - bulk);
            }
            float maxAcc = 0.0f;
            bool relaxed = false;
#ifdef NBT_HAVE_CUDA
            // on the device when it can, as the run itself is
            if (config.useGpu && Cuda::isAvailable() && !config.cpuTree && DeviceTree::upload(galaxy)) {
                const float dt = config.globalDt;
                relaxed = DeviceTree::residentForces(config.scale, config.theta, Physics::GravityConstant,
                                                     Physics::SofteningSquared, true, maxAcc) ==
                          DeviceTree::Result::Done;
                for (int step = 0; relaxed && step < relaxSteps; ++step) {
                    DeviceTree::kickDrift(0.5f * dt, dt);
                    relaxed = DeviceTree::residentForces(config.scale, config.theta, Physics::GravityConstant,
                                                         Physics::SofteningSquared, true, maxAcc) ==
                              DeviceTree::Result::Done;
                    DeviceTree::kickDrift(0.5f * dt, 0.0f);
                }
                // the host copies are untouched until this download, so if the device keys ran out of
                // depth the relaxation simply starts again on the host
                if (relaxed) relaxed = DeviceTree::download(galaxy);
            }
#endif
            if (!relaxed) {
                computeForces(galaxy, config.theta, config.scale, config.useGpu, true, false, maxAcc, nullptr, nullptr);
                for (int step = 0; step < relaxSteps; ++step) {
                    for (auto &q : galaxy) q->kick(0.5f * config.globalDt);
                    for (auto &q : galaxy) q->drift(config.globalDt);
                    computeForces(galaxy, config.theta, config.scale, config.useGpu, true, false, maxAcc, nullptr, nullptr);
                    for (auto &q : galaxy) q->kick(0.5f * config.globalDt);
                }
            }
            // back in place, with the core's frame restored: the galaxy keeps its orbit
            fVector3 com(0.0f, 0.0f, 0.0f), mom(0.0f, 0.0f, 0.0f);
            double mass = 0.0;
            for (auto &q : galaxy) {
                com += q->getPosition() * static_cast<float>(q->getMass());
                mom += q->getVelocity() * static_cast<float>(q->getMass());
                mass += q->getMass();
            }
            com = com / static_cast<float>(mass);
            mom = mom / static_cast<float>(mass);
            for (auto &q : galaxy) {
                q->setPosition(q->getPosition() - com + centre);
                q->setVelocity(q->getVelocity() - mom + bulk);
            }
        }
    }

    // The same stars at the same speeds, with the halo taken away after they were set up
    if (config.removeHalo) {
        particles.erase(std::remove_if(particles.begin(), particles.end(),
                                       [](const std::shared_ptr<Particle> &p) { return p->isDark(); }),
                        particles.end());
    }
    const int particleCount = static_cast<int>(particles.size());


    std::unique_ptr<Hdf5SnapshotWriter> snapshotWriter;
    const float diagnosticsSofteningSquared = Physics::SofteningSquared;
    if (config.exportSnapshots) {
        snapshotWriter = std::make_unique<Hdf5SnapshotWriter>(
            config.exportFile,
            particles.size(),
            Physics::GravityConstant
        );
        std::cout << snapshotWriter->statusMessage() << std::endl;

        if (snapshotWriter->isEnabled()) {
            const Diagnostics::SystemDiagnostics initialDiagnostics =
                snapshotDiagnostics(particles, config.useGpu, diagnosticsSofteningSquared);
            ExportSnapshot initialSnapshot;
            initialSnapshot.step = 0;
            initialSnapshot.simulationTime = 0.0;
            snapshotWriter->writeSnapshot(initialSnapshot, initialDiagnostics, particles);
        }
    }

    double simulationTime = 0.0;
    float maxAccThisFrame = 0.0f;
    const bool needHostTree = config.cpuTree || (window != nullptr && config.showTree);

    // Headless GPU runs keep the particles on the device: the host only picks the time step and
    // fetches the state when a snapshot is due, so the card is never left waiting on the CPU
    bool resident = false;
#ifdef NBT_HAVE_CUDA
    resident = config.useGpu && Cuda::isAvailable() && !needHostTree && window == nullptr &&
               DeviceTree::upload(particles);
#endif
    const auto stepForces = [&](double *treeSeconds, double *forceSeconds) {
#ifdef NBT_HAVE_CUDA
        if (resident) {
            DeviceTree::Timing timing;
            const auto result = DeviceTree::residentForces(config.scale, theta, Physics::GravityConstant,
                                                           Physics::SofteningSquared, config.momentumCorrection,
                                                           maxAccThisFrame, &timing);
            if (result == DeviceTree::Result::Done) {
                if (treeSeconds != nullptr) *treeSeconds = (timing.pack + timing.build) / 1000.0;
                if (forceSeconds != nullptr) *forceSeconds = timing.walk / 1000.0;
                return;
            }
            // two particles too close for the device keys: this step's tree is built on the host
            DeviceTree::download(particles);
            computeForces(particles, theta, config.scale, config.useGpu, config.momentumCorrection, true,
                          maxAccThisFrame, treeSeconds, forceSeconds);
            DeviceTree::uploadAccelerations(particles);
            return;
        }
#endif
        computeForces(particles, theta, config.scale, config.useGpu, config.momentumCorrection, needHostTree,
                      maxAccThisFrame, treeSeconds, forceSeconds);
    };
    stepForces(nullptr, nullptr);

    const int stepLimit = config.headless ? config.steps : 0;
    while (true) {
        if (window != nullptr && glfwWindowShouldClose(window)) break;
        if (stepLimit > 0 && totalIterations >= stepLimit) break;
        totalIterations++;

        // Timestep from the largest acceleration the previous step saw
        if (config.adaptiveDt) {
            dt = Dynamics::adaptiveTimeStep(maxAccThisFrame, Physics::SofteningSquared, config.globalDt,
                                            config.dtSafety);
        } else {
            dt = config.globalDt;
        }

        auto start = std::chrono::high_resolution_clock::now();
        double treeElapsedSeconds = 0.0;
        double forceElapsedSeconds = 0.0;
        std::unique_ptr<OctTree> tree;
        if (resident) {
#ifdef NBT_HAVE_CUDA
            DeviceTree::kickDrift(0.5f * dt, dt);
            stepForces(&treeElapsedSeconds, &forceElapsedSeconds);
            DeviceTree::kickDrift(0.5f * dt, 0.0f);
#endif
        } else {
            for (int i = 0; i < particleCount; ++i) {
                if (!particles[i]) continue;
                particles[i]->kick(0.5f * dt);
            }

            for (int i = 0; i < particleCount; ++i) {
                if (!particles[i]) continue;
                particles[i]->drift(dt);
            }

            tree = computeForces(
                particles,
                theta,
                config.scale,
                config.useGpu,
                config.momentumCorrection,
                needHostTree,
                maxAccThisFrame,
                &treeElapsedSeconds,
                &forceElapsedSeconds
            );

            for (int i = 0; i < particleCount; ++i) {
                if (!particles[i]) continue;
                particles[i]->kick(0.5f * dt);
            }
        }
        sumTreeTime += treeElapsedSeconds;
        sumForceTime += forceElapsedSeconds;

        if (window != nullptr) {
            Graphics::updateCamera();
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            Graphics::renderParticles(particles);
            if (config.showTree && tree) {
                tree->drawOutline();
            }

            glfwSwapBuffers(window);
            glfwPollEvents();
        }

        const float totalDtThisFrame = dt;

        simulationTime += static_cast<double>(dt);

        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        sumChrono += elapsed.count();

        if (snapshotWriter && snapshotWriter->isEnabled() && (totalIterations % config.exportEvery == 0)) {
            const auto exportStart = std::chrono::high_resolution_clock::now();
#ifdef NBT_HAVE_CUDA
            if (resident) DeviceTree::download(particles);
#endif
            const Diagnostics::SystemDiagnostics diagnostics =
                snapshotDiagnostics(particles, config.useGpu, diagnosticsSofteningSquared);

            ExportSnapshot snapshot;
            snapshot.step = totalIterations;
            snapshot.simulationTime = simulationTime;
            snapshot.treeSeconds = treeElapsedSeconds;
            snapshot.forceSeconds = forceElapsedSeconds;
            snapshot.iterationSeconds = elapsed.count();
            snapshot.averageDt = totalDtThisFrame;
            snapshot.maxAcceleration = maxAccThisFrame;

            snapshotWriter->writeSnapshot(snapshot, diagnostics, particles);
            sumExportTime += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - exportStart).count();
        }
    }

    std::cout << "Average tree construction time: " << (sumTreeTime / static_cast<double>(totalIterations)) * 1000.0 << "ms" << std::endl;
    std::cout << "Average force application time: " << (sumForceTime / static_cast<double>(totalIterations)) * 1000.0 << "ms" << std::endl;
    std::cout << "Average time per iteration: " << (sumChrono / static_cast<double>(totalIterations)) * 1000.0 << "ms" << std::endl;
    if (snapshotWriter && snapshotWriter->isEnabled()) {
        std::cout << "Average export time: " << (sumExportTime / static_cast<double>(totalIterations)) * 1000.0
                  << "ms" << std::endl;
    }

    if (window != nullptr) {
        glfwDestroyWindow(window);
        glfwTerminate();
    }

    return 0;
}
