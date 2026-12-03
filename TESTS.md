# Physics tests

Six tests for the integrator and the tree force. Each one builds its own system, runs the same
leapfrog loop the simulation runs, and prints a number that can be compared against a limit. The
tests do not open a window and do not read or write snapshots.

```
cmake -S . -B build && cmake --build build --target nbt_tests
./build/nbt_tests              # everything, CPU forces
./build/nbt_tests --gpu        # everything, through the device code the simulation uses
./build/nbt_tests tree --gpu   # one test
```

`--gpu` builds the tree and walks it on the GPU with `src/DeviceTree.cu`, the same code a run uses,
and does the O(N²) energy sums there too. The whole set takes 15 seconds that way; with the energy
sums on the CPU it took twelve minutes.

Numbers from a 12-thread machine with an RTX 2080 Ti, softening length 100, run with `--gpu`.

## The warp walk

The GPU walks the tree one warp at a time: 32 particles that sit next to each other in the key order
follow one path through the tree, and a box is opened when any of them needs it opened. Each
particle's force is then summed from boxes that pass its own opening test, and some of them are
smaller than it needed. On 20,000 and 100,000 particle systems the mean and 99th percentile errors
against direct summation came out 12 to 31% lower than with the old walk, one particle at a time.
The largest relative error went up. It is always one of the galaxy cores, where the pulls from all
sides nearly cancel and the acceleration is thirty times smaller than a typical star's. Measured
against a typical acceleration, the error at a core is 5e-4, the same as the worst stars had with
the old walk.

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
| 0.02 | 5 | 1.0e-5 | 49.83 | −0.27 % |
| 0.01 | 5 | 1.3e-5 | 49.84 | −0.26 % |
| 0.005 | 5 | 1.9e-5 | 49.84 | −0.26 % |

Five orbits for a relative energy error of 10⁻⁵, and the period does not move with the timestep.

## Momentum against opening angle

2000 particles, two galaxies, 100 steps at dt = 0.02, no momentum correction.

| theta | net acceleration | max abs(dP/P) | max dE/E |
|---|---|---|---|
| 0.0 | 4.4e-7 | 2.0e-6 | 1.8e-7 |
| 0.2 | 1.4e-4 | 4.1e-5 | 3.2e-6 |
| 0.5 | 2.5e-3 | 6.6e-4 | 8.1e-5 |

The net acceleration is the mass weighted mean of **a**, which is exactly zero for a pairwise force.
At θ = 0 the walk is a direct sum, and it is zero to single precision. It grows with the opening
angle because a star pulls on a pseudo particle with a force the pseudo particle does not return
exactly. That is the Barnes–Hut approximation itself, and it is the only leak left. With the warp
walk the momentum drift over the 100 steps is two to three times what the old walk gave (1.8e-5 and
1.9e-4), although the net acceleration is lower; I have not traced why. Runs use the correction
below by default.

## Momentum correction

Same system, with `Dynamics::removeNetAcceleration` called after every force evaluation. A run on
the GPU does the same subtraction on the device.

| theta | max abs(dP/P) | max dE/E |
|---|---|---|
| 0.2 | 1.5e-6 | 2.0e-6 |
| 0.5 | 3.2e-6 | 6.1e-5 |

The correction subtracts the net acceleration from every particle, which is the same as integrating
in the centre of mass frame. The energy error is the same with and without it, so it does not
distort the dynamics.

## Energy against timestep

500 particles, to t = 10, θ = 0.2, momentum correction on.

| dt | steps | max dE/E |
|---|---|---|
| 0.04 | 250 | 1.1e-5 |
| 0.02 | 500 | 1.2e-5 |
| 0.01 | 1000 | 1.2e-5 |
| 0.005 | 2000 | 1.1e-5 |

Flat in dt at about 1e-5, a thousand times lower than the 1e-2 this test gave with the self force.
What remains comes from the tree, not from the step.

## Adaptive timestep

Same system, to t = 20.

| mode | steps | max dE/E |
|---|---|---|
| fixed, dt = 0.02 | 1000 | 5.5e-5 |
| adaptive, dt = 0.02 | 1000 | 5.5e-5 |

No difference, because at this softening length the criterion `dt = 0.02 sqrt(eps²/a_max)` never
comes close to binding: accelerations would have to be a few hundred times larger.

## Tree force against direct summation

5000 particles, per particle relative error in the acceleration, θ = 0 walk as the reference.

| theta | mean | 99th percentile | max |
|---|---|---|---|
| 0.2 | 1.7e-4 | 8.1e-4 | 4.6e-3 |
| 0.5 | 2.1e-3 | 1.0e-2 | 4.3e-2 |
| 0.8 | 6.0e-3 | 2.4e-2 | 2.3e-1 |

The error grows with the opening angle, as a Barnes–Hut force should. The maximum is a galaxy core,
as described under the warp walk.

## Large run

200,000 particles, the tree and the integrator together on the two galaxy system, momentum correction
on. Each row starts from its own copy of the same initial state.

| steps | dE/E | abs(dP/P) |
|---|---|---|
| 10 | 2.3e-6 | 7.9e-6 |
| 50 | 6.4e-7 | 2.8e-6 |
