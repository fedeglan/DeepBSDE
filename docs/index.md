# Welcome to DeepBSDE Documentation

DeepBSDE package offers a series of neural network methods for solving Partial Differential Equations (PDEs)
written as Backward Stochastic Differential Equations (BSDEs).

## How DeepBSDE is structured?
The DeepBSDE environment comprises of four main object classes:

- Equations
- Networks
- Propagation methods
- Solvers

The following figure illustrates the worflow of DeepBSDE package:

![Package workflow](/docs_images/worflow.png)

All the dots are connected in the solver class. The solver class takes an **Equation** class, a **config** dictionary,
and a **Propagation method** and solves the BSDE for t = t0. 

The **Equation** class has three methods: sample, f_func and g_func. The sample method produces samples of X, the underlying dynamic of the BSDE/PDE. The f_func method corresponds to the PDE generator function, and the g_tf method
corresponds to the terminal condition of the PDE.

The **config** dictionary is divided into *network_config* and *eqn_config*. *network_config* is a sub-dictionary containing parameters/objects related to the DNN set-up, while the *eqn_config* is another sub-dictionary
which contains parameters related to the BSDE equation.

The **Propagation method** is the algorithm that integrates the BSDE for a given time interval. Currently, there 
are two propagation methods implemented: Forward Deep BSDE method (ForwardMethod class), and Backward Deep BSDE method
(BackwardMethod class). Each propagation method takes a config dictionary, an Equation class and a neural network of
type tf.keras.Model. This last item is called the sub-network.

The result of the **Solvers** is the value of the BSDE at t = t0 (Y(t0)). Also, each solver saves Y0 and the loss function
for each training epoch.

## Project layout

    src/                        # source code
        equations.py            # BSDE equation classes.
        networks.py             # Neural sub-network classes.
        propagation_methods.py  # Propagation method classes.
        solvers.py              # Solver classes.

    requirements.txt            # packages required
    README.md                   # github readme
    mkdocs.yml                  # mkdocs configuration file.
    docs/...                    # documentation folder