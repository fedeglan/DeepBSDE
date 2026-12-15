"""Reference prices: Black-Scholes closed form, Monte Carlo (with CI), 1-d finite differences."""
import numpy as np
from scipy.stats import norm


def bs_call(s0, k, r, sigma, T):
    d1 = (np.log(s0 / k) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return s0 * norm.cdf(d1) - k * np.exp(-r * T) * norm.cdf(d1 - sigma * np.sqrt(T))


def mc_price(payoff, d, T, r, sigma, x0, rho=0.0, n=2_000_000, seed=123, batch=200_000):
    """Exact-terminal MC under Q (drift r). Returns (price, half-width of 95% CI)."""
    rng = np.random.default_rng(seed)
    corr = np.full((d, d), rho) + (1 - rho) * np.eye(d)
    L = np.linalg.cholesky(corr)
    s = s2 = 0.0
    done = 0
    while done < n:
        m = min(batch, n - done)
        z = rng.standard_normal((m, d)) @ L.T
        xT = x0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
        v = np.exp(-r * T) * payoff(xT)
        s += v.sum(); s2 += (v ** 2).sum(); done += m
    mean = s / n
    se = np.sqrt((s2 / n - mean ** 2) / n)
    return mean, 1.96 * se


def basket_payoff(k):
    return lambda x: np.maximum(x.mean(axis=1) - k, 0.0)


def maxcall_payoff(k):
    return lambda x: np.maximum(x.max(axis=1) - k, 0.0)


def differential_rates_fd_1d(x0=100.0, T=0.5, mu=0.06, sigma=0.2, r_lend=0.04, r_borrow=0.06,
                             k1=120.0, k2=150.0, nx=2000, nt=200000):
    """1-d PDE u_t + mu x u_x + 0.5 s^2 x^2 u_xx + f(x, u, s x u_x) = 0, u(T)=g, solved by an
    explicit scheme in log-space (stable: nt is large). Returns u(0, x0)."""
    lo, hi = np.log(x0) - 6 * sigma * np.sqrt(T), np.log(x0) + 6 * sigma * np.sqrt(T)
    ls = np.linspace(lo, hi, nx); h = ls[1] - ls[0]; xs = np.exp(ls); dt = T / nt
    u = np.maximum(xs - k1, 0) - 2 * np.maximum(xs - k2, 0)
    a = mu - 0.5 * sigma ** 2
    for _ in range(nt):
        ux = (u[2:] - u[:-2]) / (2 * h); uxx = (u[2:] - 2 * u[1:-1] + u[:-2]) / h ** 2
        z = sigma * ux                         # = sigma x u_x
        y = u[1:-1]
        f = (-r_lend * y - (mu - r_lend) / sigma * z + (r_borrow - r_lend) * np.maximum(z / sigma - y, 0))
        un = y + dt * (a * ux + 0.5 * sigma ** 2 * uxx + f)   # backward in time == forward in tau
        u = np.concatenate([[un[0]], un, [un[-1]]])
    return float(np.interp(np.log(x0), ls, u))
