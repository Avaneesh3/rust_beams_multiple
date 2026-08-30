# Rust Bernoulli Beam FEM - Connected Beam Framework

This is the second-stage extension of the single Bernoulli beam project.

The original project used one 1D Euler-Bernoulli beam with two degrees of freedom per node:

`[w, theta]`

The framework extension uses a planar beam/frame element with three degrees of freedom per node:

`[ux, uy, theta]`

This change is necessary when connected beams may have different orientations. Each physical connection is represented by one shared node, so the beams are assembled into one global structural system rather than animated independently.

## Geometry

The current example is an open chain:

- Beam 1: length 4.0, angle 0.00 rad
- Beam 2: length 3.0, angle 0.55 rad
- Beam 3: length 3.5, angle -0.25 rad
- Beam 4: length 2.5, angle 0.65 rad

The angles are measured counter-clockwise from the global +x axis.

Change these arrays in `src/main.rs`:

```rust
let lengths = [4.0, 3.0, 3.5, 2.5];
let angles = [0.0, 0.55, -0.25, 0.65];
```

The number of entries must be the same in both arrays.

## Files

- `src/beam.rs`: one Euler-Bernoulli frame element, local stiffness/mass matrices, coordinate transformation, and Hermite interpolation.
- `src/framework.rs`: nodes, end-to-end beam connectivity, global matrix assembly, clamped boundary condition, and first-mode calculation.
- `src/newmark.rs`: unchanged Newmark average-acceleration time integrator from the original project.
- `src/main.rs`: framework construction, global vibration animation, drawing, and controls.

## Boundary condition

Node 0 is fully clamped:

`ux(0) = 0`

`uy(0) = 0`

`theta(0) = 0`

All remaining nodes are free.

## Dynamic model

After assembly and boundary-condition reduction, the system is

`M u¨ + K u = f`

and the free-vibration animation starts from the first generalized eigenmode with zero initial velocity.

The Newmark method uses

`beta = 1/4`

`gamma = 1/2`

which is the average-acceleration form already used in the original project.

## Why the element is transformed

For each beam, stiffness and mass are first constructed in its local coordinate system. They are then transformed into global coordinates using

`K_global = T^T K_local T`

`M_global = T^T M_local T`

The shared node IDs cause the endpoint DOFs of adjacent beams to occupy the same global matrix rows/columns. Therefore the connection is physically continuous.

## Run

```bash
cargo run --release
```

## Controls

- `1` — static equilibrium
- `2` — dynamic first global mode
- `Space` — pause/resume
- `R` — reset dynamic simulation
- `-` / `=` — decrease/increase animation amplitude

## Reference

The implementation retains the original project's FEM ideas: piecewise cubic Hermite functions, element assembly, mass and stiffness matrices, dynamic equation, and Newmark time integration. The attached project document explicitly lists combining several beams into a framework and showing the vibrating framework as the extended project. 
