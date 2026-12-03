//
// Created by Sonny Parker on 06/02/2025.
//


#include "../include/OctTree.h"

#include <float.h>
#include <cmath>
#include <GL/glew.h>

void OctTree::computePseudo() const {
    std::vector<PseudoParticle> consideredPseudos;

    if (divided) {
        for (const auto &child: children) {
            PseudoParticle childPsuedo = child->getPseudoParticle();
            if (childPsuedo.mass > 0) {
                consideredPseudos.push_back(childPsuedo);
            }
        }
    }

    if (particle) {
        consideredPseudos.push_back({particle->getPosition(), particle->getMass()});
    }

    PseudoParticle total = {fVector3::NullVector, 0};

    for (const auto &psuedo: consideredPseudos) {
        total.position += psuedo.position * static_cast<float>(psuedo.mass);
        total.mass += psuedo.mass;
    }

    if (total.mass > 0) {
        total.position /= static_cast<float>(total.mass);
    }

    pseudo_ = total;
}

PseudoParticle OctTree::getPseudoParticle() const {
    if (pseudo_.mass == 0 && pseudo_.position == fVector3::NullVector) {
        computePseudo();
    }
    return pseudo_;
}

void OctTree::flatten(std::vector<DeviceNode> &nodes) const {
    nodes.clear();
    flattenInto(nodes);

    // Compact in place: drop the octants that hold nothing and patch each next once its subtree is closed
    std::vector<std::pair<int, int>> open;
    open.reserve(64);

    int writeIndex = 0;
    for (int index = 0; index < static_cast<int>(nodes.size()); ++index) {
        const DeviceNode node = nodes[index];

        if (node.mass > 0) {
            nodes[writeIndex] = node;
            nodes[writeIndex].next = -1;
            open.emplace_back(node.next, writeIndex);
            ++writeIndex;
        }

        while (!open.empty() && open.back().first == index + 1) {
            nodes[open.back().second].next = writeIndex;
            open.pop_back();
        }
    }

    nodes.resize(writeIndex);

    // Terminator, so a leaf can always point at the following index
    nodes.push_back({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, -1});
}

int OctTree::flattenInto(std::vector<DeviceNode> &nodes) const {
    const int index = static_cast<int>(nodes.size());

    DeviceNode node;
    node.minX = position.x;
    node.minY = position.y;
    node.minZ = position.z;
    node.size = dimension.x;
    node.pseudoX = 0.0f;
    node.pseudoY = 0.0f;
    node.pseudoZ = 0.0f;
    node.mass = 0;
    node.next = -1;
    nodes.push_back(node);

    // Same mass weighted centre as computePseudo, built bottom up while flattening
    int totalMass = 0;
    float weightedX = 0.0f;
    float weightedY = 0.0f;
    float weightedZ = 0.0f;

    // Children go straight after this node, which is what makes the preorder walk work
    int previousChild = -1;
    if (divided) {
        for (const auto &child: children) {
            const int childIndex = static_cast<int>(nodes.size());
            child->flattenInto(nodes);
            if (previousChild >= 0) {
                nodes[previousChild].next = childIndex;
            }
            previousChild = childIndex;

            const DeviceNode &flatChild = nodes[childIndex];
            weightedX += flatChild.pseudoX * static_cast<float>(flatChild.mass);
            weightedY += flatChild.pseudoY * static_cast<float>(flatChild.mass);
            weightedZ += flatChild.pseudoZ * static_cast<float>(flatChild.mass);
            totalMass += flatChild.mass;
        }
    }

    const int next = static_cast<int>(nodes.size());
    nodes[index].next = next;
    if (previousChild >= 0) {
        nodes[previousChild].next = next;
    }

    if (particle) {
        const fVector3 particlePosition = particle->getPosition();
        const float massWeight = static_cast<float>(particle->getMass());
        weightedX += particlePosition.x * massWeight;
        weightedY += particlePosition.y * massWeight;
        weightedZ += particlePosition.z * massWeight;
        totalMass += particle->getMass();
    }

    if (totalMass > 0) {
        weightedX /= static_cast<float>(totalMass);
        weightedY /= static_cast<float>(totalMass);
        weightedZ /= static_cast<float>(totalMass);
    }

    // A leaf stands for its particle exactly. Multiplying by the mass and dividing again rounds the
    // position by up to an ulp, and the GPU walk then sees the particle a hair away from itself
    // and adds a softened self force; the exact copy makes the distance zero and the walk skip it.
    if (particle && !divided) {
        const fVector3 particlePosition = particle->getPosition();
        weightedX = particlePosition.x;
        weightedY = particlePosition.y;
        weightedZ = particlePosition.z;
    }

    nodes[index].pseudoX = weightedX;
    nodes[index].pseudoY = weightedY;
    nodes[index].pseudoZ = weightedZ;
    nodes[index].mass = totalMass;

    return next;
}


void OctTree::resolveForce(const std::shared_ptr<Particle>& p, float theta) const {
    const fVector3 position = p->getPosition();
    const float thetaSquare = theta * theta;
    const bool containsTarget = contains(position);
    const PseudoParticle pseudo = getPseudoParticle();

    // Judge the opening on the distance to the mass this node stands for rather than to the
    // centre of the box it sits in: a lopsided node has its centre of mass well away from its
    // geometric centre, and the box test accepts cells that are much too close.
    const fVector3 toPseudo = pseudo.position - position;
    const float pseudoDistanceSquared = fVector3::magnitudeSquare(toPseudo);
    const float quotientSquare = (pseudo.mass > 0 && pseudoDistanceSquared > 0.0f)
                                     ? dimension.x * dimension.x / pseudoDistanceSquared
                                     : std::numeric_limits<float>::max();

    if (!containsTarget && quotientSquare < thetaSquare) {
        const fVector3 direction = toPseudo;
        const float d2 = fVector3::magnitudeSquare(direction);
        if (d2 > 0.0f && pseudo.mass > 0) {
            const float softened = d2 + Physics::SofteningSquared;
            const float invDistance = 1.0f / std::sqrt(softened);
            const float invDistanceCubed = invDistance * invDistance * invDistance;
            const float scale = Physics::GravityConstant * static_cast<float>(p->getMass()) * static_cast<float>(pseudo.mass) * invDistanceCubed;
            p->impulse(direction * scale);
        }
        return;
    }

    if (divided) {
        for (const auto &child: children) {
            child->resolveForce(p, theta);
        }
        return;
    }

    if (particle && particle.get() != p.get()) {
        const fVector3 direction = particle->getPosition() - position;
        const float d2 = fVector3::magnitudeSquare(direction);
        if (d2 > 0.0f) {
            const float softened = d2 + Physics::SofteningSquared;
            const float invDistance = 1.0f / std::sqrt(softened);
            const float invDistanceCubed = invDistance * invDistance * invDistance;
            const float scale = Physics::GravityConstant * static_cast<float>(p->getMass()) * static_cast<float>(particle->getMass()) * invDistanceCubed;
            p->impulse(direction * scale);
        }
    }
}

void OctTree::drawOutline() const {
    glEnable(GL_BLEND); // Enable blending
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); // Set the blend function

    glColor4f(1.0f, 0.0f, 0.0f, 0.1f); // Set color to red with full opacity
    glBegin(GL_LINES); // Start drawing lines

    // Draw the outline of the node
    glVertex3f(position.x, position.y, position.z);
    glVertex3f(position.x + dimension.x, position.y, position.z);

    glVertex3f(position.x + dimension.x, position.y, position.z);
    glVertex3f(position.x + dimension.x, position.y + dimension.y, position.z);

    glVertex3f(position.x + dimension.x, position.y + dimension.y, position.z);
    glVertex3f(position.x, position.y + dimension.y, position.z);

    glVertex3f(position.x, position.y + dimension.y, position.z);
    glVertex3f(position.x, position.y, position.z);

    glVertex3f(position.x, position.y, position.z + dimension.z);
    glVertex3f(position.x + dimension.x, position.y, position.z + dimension.z);

    glVertex3f(position.x + dimension.x, position.y, position.z + dimension.z);
    glVertex3f(position.x + dimension.x, position.y + dimension.y, position.z + dimension.z);

    glVertex3f(position.x + dimension.x, position.y + dimension.y, position.z + dimension.z);
    glVertex3f(position.x, position.y + dimension.y, position.z + dimension.z);

    glVertex3f(position.x, position.y + dimension.y, position.z + dimension.z);
    glVertex3f(position.x, position.y, position.z + dimension.z);

    glVertex3f(position.x, position.y, position.z);
    glVertex3f(position.x, position.y, position.z + dimension.z);

    glVertex3f(position.x + dimension.x, position.y, position.z);
    glVertex3f(position.x + dimension.x, position.y, position.z + dimension.z);

    glVertex3f(position.x + dimension.x, position.y + dimension.y, position.z);
    glVertex3f(position.x + dimension.x, position.y + dimension.y, position.z + dimension.z);

    glVertex3f(position.x, position.y + dimension.y, position.z);
    glVertex3f(position.x, position.y + dimension.y, position.z + dimension.z);

    glEnd(); // End drawing lines

    glDisable(GL_BLEND); // Disable blending

    // Recursively draw the children
    if (divided) {
        for (const auto &child: children) {
            child->drawOutline();
        }
    }
}
