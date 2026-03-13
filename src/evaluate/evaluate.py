import torch


class Evaluator:
    def __init__(self):
        raise NotImplementedError()


# To perform retrieval we have to L2 Normalize first
class L2Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.nn.functional.normalize(x, dim=-1)
