"""User-oriented ridge reconstruction with signed implicit targets (LRec+Sq)."""
import torch

@torch.no_grad()
def fit(x, regularization=100.0):
    x = x.double()
    gram = x @ x.T + regularization * torch.eye(len(x), dtype=x.dtype, device=x.device)
    cross = (2 * x - 1) @ x.T
    return torch.linalg.solve(gram, cross.T).T

@torch.no_grad()
def predict(x, weight):
    return (weight @ x.double()).float()
