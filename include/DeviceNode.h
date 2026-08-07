//
// Created by Sonny Parker on 03/12/2026.
//

#ifndef NBT_DEVICENODE_H
#define NBT_DEVICENODE_H

/// Flat copy of a single octree node. Nodes are laid out in preorder with nothing in between, so a
/// node's children always start at index + 1 and a leaf points at index + 1 as well. Octants that
/// hold nothing are dropped, so a node with mass 0 only ever shows up as the terminator at the end.
struct DeviceNode {
    float minX, minY, minZ; // Lower corner of the node
    float size; // Edge length, nodes stay cubic
    float pseudoX, pseudoY, pseudoZ; // Mass weighted centre of everything inside the node
    int mass; // Total mass inside the node
    int next; // Index of the first node after this subtree, -1 at the end
};

#endif // NBT_DEVICENODE_H
