# Solvers

The **BSDESolver** class is the base class for the Deep BSDE solvers. The class takes as arguments
a config dictionary, an Equation class instance and a sub-net class instance. The solver performs
the training of the deep neural network and outputs the solution of the BSDE, as well as $Z_0$.

Currently, the available solvers are:

- **ForwardSolver**: implements the Forward Deep BSDE method (see propagation methods).
- **BackwardSolve**: implements the Backward Deep BSDE method (see propagation methods).

::: solvers
    options:
      show_source: false
      heading_level: 7