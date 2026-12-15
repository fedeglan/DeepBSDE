import time
import numpy as np
import torch
from .propagation_methods import ForwardMethod


class ForwardSolver:
    """Trains a ForwardMethod on freshly simulated paths each step (Adam, piecewise-constant lr)."""

    def __init__(self, bsde, n_units, epochs=2000, batch_size=256, lr=3e-2, lr_decay=(0.5, 0.8),
                 y0_range=(0.0, 20.0), seed=0, y0_lr_mult=10.0):
        self.bsde, self.epochs, self.batch_size = bsde, epochs, batch_size
        self.model = ForwardMethod(bsde, n_units, y0_range, seed=seed)
        others = [p for n, p in self.model.named_parameters() if n != 'y0']
        self.opt = torch.optim.Adam([{'params': others, 'lr': lr},
                                     {'params': [self.model.y0], 'lr': lr * y0_lr_mult}])
        # drop lr by 10x at the given fractions of training
        self.sched = torch.optim.lr_scheduler.MultiStepLR(
            self.opt, [int(f * epochs) for f in lr_decay], gamma=0.1)
        self.history = {'y0': [], 'loss': []}

    def loss_fn(self, dw, x):
        y_T = self.model(dw, x)
        return ((y_T - self.bsde.g_func(self.bsde.time[-1], x[:, :, -1])) ** 2).mean()

    def solve(self, log_every=0):
        t0 = time.time()
        self.model.train()
        for e in range(self.epochs):
            dw, x = self.bsde.sample(self.batch_size)
            loss = self.loss_fn(dw, x)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.sched.step()
            self.history['y0'].append(self.model.y0.item())
            self.history['loss'].append(loss.item())
            if log_every and e % log_every == 0:
                print(f"step {e:5d} loss {loss.item():.4f} y0 {self.model.y0.item():.4f}", flush=True)
        # Y0 estimate: average over the last 5% of steps (tames final-step noise)
        k = max(1, self.epochs // 20)
        return {'y0': float(np.mean(self.history['y0'][-k:])),
                'y0_last': self.history['y0'][-1], 'runtime': time.time() - t0}
