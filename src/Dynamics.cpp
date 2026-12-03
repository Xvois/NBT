#include "../include/Dynamics.h"

#include <cmath>

namespace Dynamics {
    void removeNetAcceleration(std::vector<std::shared_ptr<Particle>> &particles) {
        double sumX = 0.0;
        double sumY = 0.0;
        double sumZ = 0.0;
        double totalMass = 0.0;

        for (const auto &particle: particles) {
            if (!particle) continue;
            const fVector3 acceleration = particle->getAcceleration();
            const double mass = static_cast<double>(particle->getMass());
            sumX += mass * static_cast<double>(acceleration.x);
            sumY += mass * static_cast<double>(acceleration.y);
            sumZ += mass * static_cast<double>(acceleration.z);
            totalMass += mass;
        }

        if (totalMass <= 0.0) return;

        const auto shiftX = static_cast<float>(sumX / totalMass);
        const auto shiftY = static_cast<float>(sumY / totalMass);
        const auto shiftZ = static_cast<float>(sumZ / totalMass);

        for (auto &particle: particles) {
            if (!particle) continue;
            const fVector3 acceleration = particle->getAcceleration();
            particle->setAcceleration(fVector3(acceleration.x - shiftX,
                                               acceleration.y - shiftY,
                                               acceleration.z - shiftZ));
        }
    }

    float netAcceleration(const std::vector<std::shared_ptr<Particle>> &particles) {
        double sumX = 0.0;
        double sumY = 0.0;
        double sumZ = 0.0;
        double totalMass = 0.0;

        for (const auto &particle: particles) {
            if (!particle) continue;
            const fVector3 acceleration = particle->getAcceleration();
            const double mass = static_cast<double>(particle->getMass());
            sumX += mass * static_cast<double>(acceleration.x);
            sumY += mass * static_cast<double>(acceleration.y);
            sumZ += mass * static_cast<double>(acceleration.z);
            totalMass += mass;
        }

        if (totalMass <= 0.0) return 0.0f;
        const double magnitude = std::sqrt(sumX * sumX + sumY * sumY + sumZ * sumZ) / totalMass;
        return static_cast<float>(magnitude);
    }

    float adaptiveTimeStep(const float maxAcceleration, const float softeningSquared, const float dtMax,
                           const float safety) {
        if (maxAcceleration <= 0.0f) return dtMax;
        const float limit = safety * std::sqrt(softeningSquared / maxAcceleration);
        return std::min(dtMax, limit);
    }
}
