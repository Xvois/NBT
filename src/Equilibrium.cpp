#include "Equilibrium.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "OctTree.h"

namespace {

struct Profile {
    std::vector<double> r, value;

    double at(double x) const {
        if (r.empty()) return 0.0;
        if (x <= r.front()) return value.front();
        if (x >= r.back()) return value.back();
        const auto it = std::upper_bound(r.begin(), r.end(), x);
        const size_t k = static_cast<size_t>(it - r.begin());
        const double t = (x - r[k - 1]) / (r[k] - r[k - 1]);
        return value[k - 1] + t * (value[k] - value[k - 1]);
    }
};

// Bins holding equal numbers of particles, so every bin has the same noise
std::vector<std::vector<int>> equalCountBins(const std::vector<double> &radius, int bins) {
    std::vector<int> order(radius.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return radius[a] < radius[b]; });
    std::vector<std::vector<int>> out(bins);
    for (size_t k = 0; k < order.size(); ++k) {
        out[std::min<size_t>(bins - 1, k * bins / order.size())].push_back(order[k]);
    }
    return out;
}

// Three-point running mean, to take the shot noise out of a binned profile
void smooth(std::vector<double> &v) {
    if (v.size() < 3) return;
    std::vector<double> s(v);
    for (size_t k = 1; k + 1 < v.size(); ++k) s[k] = (v[k - 1] + v[k] + v[k + 1]) / 3.0;
    v = s;
}

}  // namespace

namespace Init {

void equilibriumVelocities(std::vector<std::shared_ptr<Particle>> &particles,
                           const std::vector<GalaxyLayout> &galaxies, const float toomreQ, std::mt19937 &gen) {
    std::normal_distribution<double> normal(0.0, 1.0);
    const double G = Physics::GravityConstant;

    for (const auto &galaxy : galaxies) {
        if (galaxy.core < 0) continue;
        const fVector3 centre = particles[galaxy.core]->getPosition();
        const fVector3 bulkVelocity = particles[galaxy.core]->getVelocity();

        // The galaxy as a whole is pulled by its neighbours; only the pull relative to that counts
        double massSum = 0.0;
        fVector3 bulk(0.0f, 0.0f, 0.0f);
        const auto addBulk = [&](int i) {
            const double m = particles[i]->getMass();
            bulk += particles[i]->getAcceleration() * static_cast<float>(m);
            massSum += m;
        };
        addBulk(galaxy.core);
        for (int i = galaxy.discBegin; i < galaxy.discEnd; ++i) addBulk(i);
        for (int i = galaxy.haloBegin; i < galaxy.haloEnd; ++i) addBulk(i);
        if (massSum > 0.0) bulk = bulk / static_cast<float>(massSum);
        const auto internalPull = [&](int i) { return particles[i]->getAcceleration() - bulk; };

        // ---------------- disc
        const int nDisc = galaxy.discEnd - galaxy.discBegin;
        if (nDisc > 200) {
            const fVector3 axis = galaxy.axis;
            std::vector<double> R(nDisc);
            std::vector<fVector3> radial(nDisc), azimuthal(nDisc);
            for (int k = 0; k < nDisc; ++k) {
                const fVector3 d = particles[galaxy.discBegin + k]->getPosition() - centre;
                const fVector3 inPlane = d - axis * fVector3::dot(d, axis);
                R[k] = fVector3::magnitude(inPlane);
                radial[k] = R[k] > 0.0 ? inPlane / static_cast<float>(R[k]) : fVector3(1.0f, 0.0f, 0.0f);
                azimuthal[k] = fVector3::cross(axis, radial[k]);
            }
            const int bins = std::clamp(nDisc / 300, 8, 40);
            const auto groups = equalCountBins(R, bins);
            std::vector<double> rb, vc2, sigma;
            for (const auto &g : groups) {
                if (g.empty()) continue;
                double rs = 0.0, pull = 0.0, mass = 0.0;
                for (int k : g) {
                    rs += R[k];
                    pull += -fVector3::dot(internalPull(galaxy.discBegin + k), radial[k]);
                    mass += particles[galaxy.discBegin + k]->getMass();
                }
                const double rMean = rs / g.size();
                const double inner = R[g.front()], outer = R[g.back()];
                rb.push_back(rMean);
                vc2.push_back(std::max(0.0, rMean * pull / g.size()));
                sigma.push_back(mass / (M_PI * std::max(1e-6, outer * outer - inner * inner)));
            }
            smooth(vc2);
            smooth(sigma);
            const size_t nb = rb.size();

            // Epicyclic frequency, kappa^2 = R d(Omega^2)/dR + 4 Omega^2, then the radial dispersion
            // that gives the requested Q = sigma_R kappa / (3.36 G Sigma)
            Profile vcP{rb, vc2}, sigRP{rb, {}}, sigPhiP{rb, {}}, phiP{rb, {}};
            std::vector<double> omega2(nb), kappa(nb), sigR(nb);
            for (size_t k = 0; k < nb; ++k) omega2[k] = vc2[k] / (rb[k] * rb[k]);
            for (size_t k = 0; k < nb; ++k) {
                const size_t a = k == 0 ? 0 : k - 1, b = k + 1 == nb ? k : k + 1;
                const double slope = (omega2[b] - omega2[a]) / std::max(1e-9, rb[b] - rb[a]);
                kappa[k] = std::sqrt(std::max(0.25 * omega2[k], rb[k] * slope + 4.0 * omega2[k]));
                const double vc = std::sqrt(vc2[k]);
                sigR[k] = std::min(toomreQ * 3.36 * G * sigma[k] / kappa[k], 0.5 * vc);
            }
            // Asymmetric drift for the dispersion just chosen:
            // v_phi^2 = v_c^2 + sigma_R^2 (1 - sigma_phi^2 / sigma_R^2 + dln(Sigma sigma_R^2)/dlnR)
            std::vector<double> sigPhi(nb), vPhi(nb);
            for (size_t k = 0; k < nb; ++k) {
                const double ratio2 = std::min(1.0, kappa[k] * kappa[k] / (4.0 * omega2[k]));
                sigPhi[k] = sigR[k] * std::sqrt(ratio2);
                const size_t a = k == 0 ? 0 : k - 1, b = k + 1 == nb ? k : k + 1;
                const double la = std::log(std::max(1e-30, sigma[a] * sigR[a] * sigR[a]));
                const double lb = std::log(std::max(1e-30, sigma[b] * sigR[b] * sigR[b]));
                const double dlog = (lb - la) / std::max(1e-9, std::log(rb[b] / rb[a]));
                vPhi[k] = std::sqrt(std::max(0.0, vc2[k] + sigR[k] * sigR[k] * (1.0 - ratio2 + dlog)));
            }
            sigRP.value = sigR;
            sigPhiP.value = sigPhi;
            phiP.value = vPhi;

            for (int k = 0; k < nDisc; ++k) {
                const double sr = sigRP.at(R[k]);
                const fVector3 v = bulkVelocity
                                   + azimuthal[k] * static_cast<float>(phiP.at(R[k]) + sigPhiP.at(R[k]) * normal(gen))
                                   + radial[k] * static_cast<float>(sr * normal(gen))
                                   + axis * static_cast<float>(0.5 * sr * normal(gen));
                particles[galaxy.discBegin + k]->setVelocity(v);
            }
        }

        // ---------------- halo: isotropic Jeans, sigma^2(r) = (1/rho) int_r^inf rho v_c^2 / r' dr'
        const int nHalo = galaxy.haloEnd - galaxy.haloBegin;
        if (nHalo > 200) {
            std::vector<double> r(nHalo);
            std::vector<fVector3> rhat(nHalo);
            for (int k = 0; k < nHalo; ++k) {
                const fVector3 d = particles[galaxy.haloBegin + k]->getPosition() - centre;
                r[k] = fVector3::magnitude(d);
                rhat[k] = r[k] > 0.0 ? d / static_cast<float>(r[k]) : fVector3(1.0f, 0.0f, 0.0f);
            }
            const int bins = std::clamp(nHalo / 300, 8, 40);
            const auto groups = equalCountBins(r, bins);
            std::vector<double> rb, rho, vc2, edgesIn, edgesOut;
            for (const auto &g : groups) {
                if (g.empty()) continue;
                double rs = 0.0, pull = 0.0, mass = 0.0;
                for (int k : g) {
                    rs += r[k];
                    pull += -fVector3::dot(internalPull(galaxy.haloBegin + k), rhat[k]);
                    mass += particles[galaxy.haloBegin + k]->getMass();
                }
                const double inner = r[g.front()], outer = r[g.back()];
                rb.push_back(rs / g.size());
                vc2.push_back(std::max(0.0, rb.back() * pull / g.size()));
                rho.push_back(mass / (4.0 / 3.0 * M_PI * std::max(1e-6, outer * outer * outer - inner * inner * inner)));
                edgesIn.push_back(inner);
                edgesOut.push_back(outer);
            }
            smooth(vc2);
            const size_t nb = rb.size();
            std::vector<double> sigma2(nb, 0.0);
            double integral = 0.0;
            for (size_t k = nb; k-- > 0;) {
                // the outermost bin closes with the pressure it would need to hold its own shell
                const double width = edgesOut[k] - edgesIn[k];
                integral += rho[k] * vc2[k] / rb[k] * width;
                sigma2[k] = integral / rho[k];
            }
            Profile sigP{rb, {}};
            for (double &s : sigma2) s = std::sqrt(std::max(0.0, s));
            sigP.value = sigma2;
            for (int k = 0; k < nHalo; ++k) {
                const double s = sigP.at(r[k]);
                const fVector3 v(static_cast<float>(s * normal(gen)), static_cast<float>(s * normal(gen)),
                                 static_cast<float>(s * normal(gen)));
                particles[galaxy.haloBegin + k]->setVelocity(bulkVelocity + v);
            }
        }
    }
}

}  // namespace Init
