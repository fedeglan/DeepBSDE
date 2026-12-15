import torch
import torch.nn as nn


class FeedForwardNet(nn.Module):
    """Same architecture as the original: BN -> [Dense(no bias) -> BN -> ReLU]* -> Dense -> BN.
    n_units = [input_dim, hidden..., output_dim]. Initialisation mirrors the TF code
    (BN beta ~ N(0, 0.1), gamma ~ U(0.1, 0.5), variance-scaling dense weights)."""

    def __init__(self, n_units):
        super().__init__()
        self.bns = nn.ModuleList([nn.BatchNorm1d(n, momentum=0.01, eps=1e-6) for n in n_units])
        self.dense = nn.ModuleList([nn.Linear(n_units[i], n_units[i + 1], bias=False)
                                    for i in range(len(n_units) - 1)])
        for bn in self.bns:
            nn.init.normal_(bn.bias, 0.0, 0.1)
            nn.init.uniform_(bn.weight, 0.1, 0.5)
        for lin in self.dense:
            nn.init.xavier_uniform_(lin.weight)  # ~ VarianceScaling(scale=1, fan_avg, uniform)

    def forward(self, x):
        x = self.bns[0](x)
        for i in range(len(self.dense) - 1):
            x = torch.relu(self.bns[i + 1](self.dense[i](x)))
        return self.bns[-1](self.dense[-1](x))
