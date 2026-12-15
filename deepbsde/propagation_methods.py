import numpy as np
import torch
import torch.nn as nn
from .networks import FeedForwardNet


class ForwardMethod(nn.Module):
    """Forward Deep BSDE (Han, Jentzen, E 2018). Y0, Z0 are free parameters; Z_{t_i}
    (i >= 1) is an MLP of X_{t_i}; Y is propagated with Euler steps
      Y_{i+1} = Y_i - f dt + Z_i . dW_i
    and the loss is E[(Y_T - g(X_T))^2]. Same logic as the TF ForwardMethod."""

    def __init__(self, bsde, n_units, y0_range=(0.0, 20.0), seed=None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.bsde, self.dims = bsde, bsde.dims
        lo, hi = y0_range
        self.y0 = nn.Parameter(torch.empty(1).uniform_(lo, hi))
        self.z0 = nn.Parameter(torch.empty(1, self.dims).uniform_(-0.1, 0.1))
        self.sub_nets = nn.ModuleList(
            [FeedForwardNet(n_units) for _ in range(bsde.n_time_steps - 1)])

    def forward(self, dw, x):
        b, t = self.bsde, self.bsde.time
        y = self.y0 * torch.ones(dw.shape[0], 1, dtype=dw.dtype)
        z = torch.ones(dw.shape[0], 1, dtype=dw.dtype) @ self.z0
        for i in range(b.n_time_steps - 1):
            dt = float(t[i + 1] - t[i])
            y = y - dt * b.f_func(t[i], x[:, :, i], y, z) + (z * dw[:, :, i]).sum(1, keepdim=True)
            z = self.sub_nets[i](x[:, :, i + 1]) / self.dims
        dt = float(t[-1] - t[-2])
        y = y - dt * b.f_func(t[-2], x[:, :, -2], y, z) + (z * dw[:, :, -1]).sum(1, keepdim=True)
        return y
