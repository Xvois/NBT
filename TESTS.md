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

`--gpu` builds the octree on the host, flattens it and calls the same kernel the simulation uses,
so the numbers below are the ones the GPU path produces. Run them one at a time: each test uses the
whole card and the whole CPU while it runs.

Numbers from a 12-thread machine with an RTX 2080 Ti, softening length 100.

## Two body orbit

A 5×10⁴ mass at rest and a 50 mass particle on the softened circular orbit at r = 300. The reference
period is the circular period for the softened force, 49.97 time units.

| dt | orbits | max dE/E | measured period | error |
|---|---|---|---|---|
| 0.02 | 5 | 8.5e-6 | 49.83 | −0.27 % |
| 0.01 | 5 | 1.8e-5 | 49.84 | −0.26 % |
| 0.005 | 5 | 2.1e-5 | 49.84 | −0.26 % |

The integrator is fine when the force is smooth: five orbits for a relative energy error of 10⁻⁵,
and the period does not move with the timestep.

## Momentum against opening angle

2000 particles, two galaxies, 100 steps at dt = 0.02, no momentum correction.

| theta | net acceleration | max abs(dP/P) | max dE/E |
|---|---|---|---|
| 0.0 | 2.1e-2 | 7.7e-3 | 1.7e-3 |
| 0.2 | 2.3e-2 | 5.1e-3 | 1.4e-3 |
| 0.5 | 2.1e-2 | 1.8e-3 | 6.6e-4 |

The net acceleration is the mass weighted mean of **a**, which is exactly zero for a pairwise force.
It is not zero here, and it barely moves with the opening angle, so the leak is in the bookkeeping
rather than in the approximation: the tree walk is not exactly pairwise even when nothing is
accepted as a pseudo particle.

## Momentum correction

Same system, with `Dynamics::removeNetAcceleration` called after every force evaluation.

| theta | max abs(dP/P) | max dE/E |
|---|---|---|
| 0.2 | 2.2e-6 | 1.2e-3 |
| 0.5 | 2.4e-6 | 6.1e-4 |

Three orders of magnitude better, and the energy drift is unchanged, so the correction is not
distorting the dynamics. The correction subtracts the net acceleration from every particle, which is
the same as integrating in the centre of mass frame; it removes the drift, not the cause.

## Energy against timestep

500 particles, to t = 10, forces on the GPU, momentum correction on.

| dt | steps | max dE/E, theta 0.0 | theta 0.2 | theta 0.5 |
|---|---|---|---|---|
| 0.04 | 250 | 1.03e-2 | 1.00e-2 | 5.3e-3 |
| 0.02 | 500 | 1.03e-2 | 1.00e-2 | 5.3e-3 |
| 0.01 | 1000 | 1.02e-2 | 1.00e-2 | 5.3e-3 |
| 0.005 | 2000 | 1.02e-2 | 1.00e-2 | 5.3e-3 |

The energy error is flat in dt and flat in the opening angle, including theta = 0 where the walk is
a direct sum. Neither the timestep nor the approximation in the tree is doing it, and the two body
test in the next section conserves energy to 1e-5, so the integrator is fine in a smooth field.
What is left is the force itself not being exactly the gradient of the potential the diagnostic
uses: with direct summation the net force on a 400 particle box is 1.4e-9, through the walk at
theta = 0 it is 6.3e-4, and in the two galaxy configuration 2.1e-2. That residual is what the energy
diagnostic sees as drift as the configuration relaxes, and it does not shrink with the timestep
because it is not a time integration error. Finding exactly where the walk loses that symmetry is
the open item.

## Adaptive timestep

Same system, to t = 20.

| mode | steps | max dE/E |
|---|---|---|
| fixed, dt = 0.02 | 1000 | 3.1e-3 |
| adaptive, dt = 0.02 | 1000 | 3.1e-3 |

No difference, because at this softening length the criterion `dt = 0.02 sqrt(eps²/a_max)` never
comes close to binding: accelerations would have to be a few hundred times larger. Adaptive stepping
is a tool for a much softer potential or a much larger particle count, and it is not what is costing
energy here.

## Tree force against direct summation

5000 particles, per particle relative error in the acceleration, θ = 0 walk as the reference.

| theta | mean | 99th percentile | max |
|---|---|---|---|
| 0.2 | 9.4e-2 | 1.7e-1 | 3.0e-1 |
| 0.5 | 1.3e-1 | 2.1e-1 | 3.9e-1 |
| 0.8 | 1.2e-1 | 2.2e-1 | 7.6e-1 |

A mean error of ten per cent at θ = 0.2 is high for a Barnes-Hut tree, and it barely grows with the
opening angle, which says the error is concentrated in a subset of particles rather than spread
evenly. The most likely cause is the same non-pairwise bookkeeping that leaks momentum: a particle
whose force is assembled from a slightly different set of pseudo particles than its neighbours'.
Worth chasing, because both the energy drift and this table probably have one cause.

## What this says about the simulation

- Momentum loss is fixed in practice by the correction, and the cause is now reproducible in a
  four second test rather than guessed at.
- Energy loss is not the timestep. The next thing to try is a smoother opening criterion, for
  example accepting a node when the distance exceeds `size/theta` with a buffer zone, so the force
  does not jump when a particle crosses a boundary.
- The two body test is the one that passes cleanly, which is what a code should do when the force is
  analytic: it isolates the integrator from the tree.
