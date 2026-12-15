import numpy as np
import torch
from deepbsde import MaxCall, BlackScholesBasket, ForwardSolver, ForwardMethod, reference


def test_shapes():
    T = np.linspace(0, 1, 6)
    eq = MaxCall(dims=7, time=T, seed=0)
    dw, x = eq.sample(5)
    assert dw.shape == (5, 7, 5) and x.shape == (5, 7, 6)
    assert eq.g_func(1.0, x[:, :, -1]).shape == (5, 1)
    m = ForwardMethod(eq, [7, 17, 17, 7], seed=0)
    assert len(m.sub_nets) == 4
    assert m(dw, x).shape == (5, 1)


def test_bs_matches_closed_form_d1():
    # d=1 call: Deep BSDE vs Black-Scholes closed form
    T = np.linspace(0, 1, 11)
    eq = MaxCall(dims=1, time=T, x0=100.0, mu=0.05, sigma=0.2, risk_free_rate=0.05,
                 strike_price=100.0, seed=1)
    ex = reference.bs_call(100.0, 100.0, 0.05, 0.2, 1.0)  # 10.4506
    s = ForwardSolver(eq, [1, 11, 11, 1], epochs=1500, batch_size=256, lr=3e-2, y0_range=(5, 15), seed=1)
    y0 = s.solve()['y0']
    assert abs(y0 - ex) / ex < 0.03, (y0, ex)


def test_mc_reference_d1_matches_bs():
    mc, hw = reference.mc_price(reference.maxcall_payoff(100.0), 1, 1.0, 0.05, 0.2, 100.0, n=400_000)
    assert abs(mc - reference.bs_call(100.0, 100.0, 0.05, 0.2, 1.0)) < 3 * hw / 1.96
