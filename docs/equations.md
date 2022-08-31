# Equations

The **Equation** class is the base class for the package's BSDEs libary. Any class of type **Equation** contains
three methods: sample, f_func and g_func.

- sample: produces samples of X, the underlying dynamic of the BSDE/PDE
- f_func: corresponds to the PDE/BSDE generator function
- g_func: corresponds to the terminal condition of the PDE/BSDE.

A generic BSDE has the following form
$$
-d Y_t=f\left(t, X_t, Y_t, Z_t\right) d t-Z_t^{\prime} d W_t, \ for \ t \in[0, T]\\
$$
$$
Y_T=\xi=g\left(X_T\right)
$$

Where $X$ is the underlying dynamics of the PDE, $Y_t$ is the value of the BSDE for time $t$, $Z_t$ is a function of the gradient of the PDE, $f\left(t, X_t, Y_t, Z_t\right)$ is the generator function of the PDE and $g\left(X_T\right)$ its terminal condition.


<table>
    <tr>
        <th style="width:0%"> <span style="font-family: courier, serif; font-size:12pt; font-style:bold; color :#f05b5b">Equation</span>
    </tr>
</table>

::: equations.Equation
    options:
      show_source: false
      heading_level: 7

## Available BSDEs

### Black-Scholes-Merton Equation

The Black-Scholes-Merton equation is well-known in finance for pricing call or put options.
The PDE has the following form:
$$
\frac{\partial V}{\partial t}+\frac{1}{2} \sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}+r S \frac{\partial V}{\partial S}-r V=0
$$

Its generator function is
$$
f(t, X_t, Y_t, Z_t) = -rY_t
$$

And its terminal condition varies depending on the option's payoff. For the vanilla calls and puts, the BSM equation has a
closed form in dimensions 1 and 2.

The *eqn_config* dictionary has to contain the following paramaters:

- mu (float, list): drift of the underlying asset/s.
- sigma (float, list): volatility of the underlying asset/s.
- x0 (float, list): initial value for the underlying asset/s.
- corr_matrix (array): correlation matrix between the underlying assets. For a single asset, this field is not relevant.
- risk_free_rate (float): risk-free rate of the market.
- strike_price (float): strike price of the option.
- option_type (str): takes 'put' or 'call'.