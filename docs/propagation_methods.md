# Propagation Methods

The propagation methods are numerical methdos to integrate the BSDE. Currently, there are two 
algorithms implemented: Forward Deep BSDE and Backward Deep BSDE.

Any propagation method takes as arguments an Equation object, a config dictionary, and a
sub-net class.

## Forward Deep BSDE
The Forward Deep BSDE method integrates the BSDE forwardly. The following figure illustrates
the functioning of the algorithm:

![Forward Deep BSDE scheme](/docs_images/forward_method.png)

At first, we select an arbitrary value for $Y_0$ and $Z_0$. At each time $t$, a neural network (called sub-network)
approximates $Z_t$. Then, the approximation of $Z_t$ is plugged into the BSDE equation to compute $Y_t$. The sub-network
takes as inputs the underlying dynamic $X_t$ and the Wiener process $dW_t$. When we reach to $Y_T$ the following loss/cost
function is computed:
$$
Loss = (Y_T - g(T, X_T))^2
$$

Via backpropagation, this loss function is minimized by tuning the parameters of the sub-networks, $Y_0$ and $Z_0$.
The result of the optimization process is the solution of the BSDE, $Y_0$ optimum.

## Backward Deep BSDE