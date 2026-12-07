"""Equivalent to VERL's masked_mean, without loading the full runtime."""
import torch


def masked_mean(values, mask, axis=None):
    valid = torch.where(mask.bool(), values, 0.0)
    return (valid * mask).sum(axis=axis) / (mask.sum(axis=axis) + 1e-8)
