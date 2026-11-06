"""Mass-normalized rating-weighted listwise cross entropy."""
import torch


def weighted_member_ce(scores, targets):
    mass = targets.sum(1)
    valid = mass > 0
    if not valid.any():
        return scores.sum() * 0
    losses = -(torch.log_softmax(scores, dim=1) * targets[:, :, None]).sum(1)
    losses = losses / mass[:, None].clamp_min(1e-8)
    return losses[valid].mean()
