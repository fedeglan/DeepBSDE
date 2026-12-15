"""BSDE equations. Same interface as the original src/equations.py:
sample(n) -> (dw, x), f_func(t, x, y, z), g_func(t, x).

Shapes: dw (n, d, N), x (n, d, N+1), y (n, 1), z (n, d).
"""
import numpy as np
import torch


class Equation:
    def __init__(self, dims, time, dtype=torch.float32, seed=None):
        self.dims = dims
        self.time = np.asarray(time, dtype=float)
        self.n_time_steps = len(self.time) - 1
        self.dtype = dtype
        self.rng = np.random.default_rng(seed)

    def sample(self, n_samples):
        return self._sample(n_samples)

    def f_func(self, t, x, y, z):
        return self._f_func(t, x, y, z)

    def g_func(self, t, x):
        return self._g_func(t, x)


class _GBMEquation(Equation):
    """Geometric Brownian assets with common sigma, equicorrelation rho:
    dX_i = mu X_i dt + sigma X_i dW_i,  d<W_i, W_j> = rho dt."""

    def __init__(self, dims, time, x0=100.0, mu=0.05, sigma=0.2, rho=0.0,
                 risk_free_rate=0.05, strike_price=100.0, dtype=torch.float32, seed=None):
        super().__init__(dims, time, dtype, seed)
        self.x0, self.mu, self.sigma, self.rho = x0, mu, sigma, rho
        self.risk_free_rate, self.strike_price = risk_free_rate, strike_price
        corr = np.full((dims, dims), rho) + (1 - rho) * np.eye(dims)
        self.chol = np.linalg.cholesky(corr)

    def _sample(self, n):
        N, d = self.n_time_steps, self.dims
        dt = np.diff(self.time)
        z = self.rng.standard_normal((n, N, d)) @ self.chol.T      # correlated N(0, I-corr)
        dw = (np.sqrt(dt)[None, :, None] * z).transpose(0, 2, 1)   # (n, d, N)
        logx = np.log(self.x0) + np.concatenate(
            [np.zeros((n, d, 1)),
             np.cumsum((self.mu - 0.5 * self.sigma ** 2) * dt + self.sigma * dw, axis=2)], axis=2)
        return (torch.as_tensor(dw, dtype=self.dtype),
                torch.as_tensor(np.exp(logx), dtype=self.dtype))

    def _f_func(self, t, x, y, z):
        return -self.risk_free_rate * y


class BlackScholesBasket(_GBMEquation):
    """Arithmetic basket call: g(x) = (mean_i x_i - K)+ ; f = -r y. Set mu = r for pricing."""
    def _g_func(self, t, x):
        return torch.clamp(x.mean(dim=1, keepdim=True) - self.strike_price, min=0.0)


class MaxCall(_GBMEquation):
    """Call on the maximum (rainbow): g(x) = (max_i x_i - K)+ ; f = -r y. Set mu = r."""
    def _g_func(self, t, x):
        return torch.clamp(x.max(dim=1, keepdim=True).values - self.strike_price, min=0.0)


class DifferentialRates(_GBMEquation):
    """Nonlinear pricing with different borrowing/lending rates (Bergman 1995; as in
    Han-Jentzen-E 2018). Z is the full diffusion coefficient (sigma x grad u), so
      f = -R_l y - (mu - R_l)/sigma * sum(z) + (R_b - R_l) * max(0, sum(z)/sigma - y)
    Terminal: call spread on the max, (max x - K1)+ - 2 (max x - K2)+ ."""

    def __init__(self, dims, time, x0=100.0, mu=0.06, sigma=0.2, rho=0.0, r_lend=0.04,
                 r_borrow=0.06, k1=120.0, k2=150.0, dtype=torch.float32, seed=None):
        super().__init__(dims, time, x0, mu, sigma, rho, r_lend, k1, dtype, seed)
        self.r_lend, self.r_borrow, self.k1, self.k2 = r_lend, r_borrow, k1, k2

    def _f_func(self, t, x, y, z):
        zs = z.sum(dim=1, keepdim=True)
        return (-self.r_lend * y - (self.mu - self.r_lend) / self.sigma * zs
                + (self.r_borrow - self.r_lend) * torch.clamp(zs / self.sigma - y, min=0.0))

    def _g_func(self, t, x):
        m = x.max(dim=1, keepdim=True).values
        return torch.clamp(m - self.k1, min=0.0) - 2.0 * torch.clamp(m - self.k2, min=0.0)
