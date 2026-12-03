# Physics tests

Six tests for the integrator and the tree force. Each one builds its own system, runs the same
leapfrog loop the simulation runs, and prints a number that can be compared against a limit. The
tests do not open a window and do not read or write snapshots.

```
cmake -S . -B build && cmake --build build --target nbt_tests
./build/nbt_tests              # everything, CPU forces
./build/nbt_tests --gpu        # everything, forces through the CUDA kernel
./build/nbt_tests tree --gpu   # one test
```

`--gpu` builds the octree on the host, flattens it and walks it with the CUDA kernel. The simulation
itself now builds the tree on the GPU too (`src/DeviceTree.cu`). On snapshots of 35,000 to 40,000
particles that tree gives the same accelerations as the host tree to a mean of 1e-4, and both are
2e-4 to 6e-4 from direct summation at θ = 0.2.

Numbers from a 12-thread machine with an RTX 2080 Ti, softening length 100, run with `--gpu`.

## The self force

Until December 2026 most of the tables below were far worse, for one reason. When the tree was
flattened for the GPU, a leaf's centre of mass was worked out as position times mass, divided by
mass. In single precision that moves the position by up to one unit in the last place, so the walk
found each particle a hair away from its own leaf and added a softened pull towards that point. The
pull has nothing to balance it, so it leaked momentum, put a ten per cent error into the tree force
and drove an energy drift that did not change with the timestep. A leaf now copies its particle's
position exactly, the distance comes out as zero and the walk skips it. The CPU walk never had the
problem, because it compares particle pointers, not distances.

A second fix went in with it. A node that has already split no longer keeps a particle of its own:
inserting into a split node could park the particle there, counted in the node's mass but never
visited once the walk opened the node.

## Two body orbit

A 5×10⁴ mass at rest and a 50 mass particle on the softened circular orbit at r = 300. The reference
period is the circular period for the softened force, 49.97 time units.

| dt | orbits | max dE/E | measured period | error |
|---|---|---|---|---|
| 0.02 | 5 | 1.5e-5 | 49.83 | −0.27 % |
| 0.01 | 5 | 1.8e-5 | 49.84 | −0.26 % |
| 0.005 | 5 | 2.0e-5 | 49.84 | −0.26 % |

Five orbits for a relative energy error of 10⁻⁵, and the period does not move with the timestep.

## Momentum against opening angle

2000 particles, two galaxies, 100 steps at dt = 0.02, no momentum correction.

| theta | net acceleration | max abs(dP/P) | max dE/E |
|---|---|---|---|
| 0.0 | 4.3e-7 | 2.0e-6 | 7.1e-8 |
| 0.2 | 2.1e-4 | 1.8e-5 | 2.8e-6 |
| 0.5 | 3.2e-3 | 1.9e-4 | 6.5e-5 |

The net acceleration is the mass weighted mean of **a**, which is exactly zero for a pairwise force.
At θ = 0 the walk is a direct sum, and it is zero to single precision. It grows with the opening
angle because a star pulls on a pseudo particle with a force the pseudo particle does not return
exactly. That is the Barnes–Hut approximation itself, and it is the only leak left.

## Momentum correction

Same system, with `Dynamics::removeNetAcceleration` called after every force evaluation.

| theta | max abs(dP/P) | max dE/E |
|---|---|---|
| 0.2 | 1.2e-6 | 2.2e-6 |
| 0.5 | 2.5e-6 | 6.5e-5 |

The correction subtracts the net acceleration from every particle, which is the same as integrating
in the centre of mass frame. The energy error is the same with and without it, so it does not
distort the dynamics.

## Energy against timestep

500 particles, to t = 10, θ = 0.2, momentum correction on.

| dt | steps | max dE/E |
|---|---|---|
| 0.04 | 250 | 1.5e-5 |
| 0.02 | 500 | 1.4e-5 |
| 0.01 | 1000 | 1.5e-5 |
| 0.005 | 2000 | 1.3e-5 |

Flat in dt at 1.4e-5, about a thousand times lower than the 1e-2 this test gave with the self force.
What remains comes from the tree, not from the step.

## Adaptive timestep

Same system, to t = 20.

| mode | steps | max dE/E |
|---|---|---|
| fixed, dt = 0.02 | 1000 | 9.6e-5 |
| adaptive, dt = 0.02 | 1000 | 9.6e-5 |

No difference, because at this softening length the criterion `dt = 0.02 sqrt(eps²/a_max)` never
comes close to binding: accelerations would have to be a few hundred times larger.

## Tree force against direct summation

5000 particles, per particle relative error in the acceleration, θ = 0 walk as the reference.

| theta | mean | 99th percentile | max |
|---|---|---|---|
| 0.2 | 3.4e-4 | 1.3e-3 | 2.5e-3 |
| 0.5 | 3.2e-3 | 1.6e-2 | 5.2e-2 |
| 0.8 | 1.0e-2 | 4.4e-2 | 1.6e-1 |

The error now grows with the opening angle, as a Barnes–Hut force should.

## Large run

The tree and the integrator together on the two galaxy system, momentum correction on.

| steps | dE/E | abs(dP/P) |
|---|---|---|
| 10 | 2.4e-6 | 6.4e-6 |
| 50 | 5.6e-6 | 2.4e-5 |

Most of the time per step in this test goes on the energy diagnostic, an O(N²) sum on the CPU. The
simulation runs that sum on the GPU.
