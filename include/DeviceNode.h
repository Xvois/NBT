//
// Created by Sonny Parker on 03/12/2026.
//

#ifndef NBT_DEVICENODE_H
#define NBT_DEVICENODE_H

/// Flat copy of a single octree node. Nodes are laid out in preorder and each one knows the
/// index that follows its subtree, so the tree can be walked on the device without a stack.
struct DeviceNode {
    float minX, minY, minZ; // Lower corner of the node
    float size; // Edge length, nodes stay cubic
    float pseudoX, pseudoY, pseudoZ; // Mass weighted centre of everything inside the node
    int mass; // Total mass inside the node
    int firstChild; // Index of the first child, -1 for a leaf
    int next; // Index of the first node after this subtree, -1 at the end
};

#endif // NBT_DEVICENODE_H
