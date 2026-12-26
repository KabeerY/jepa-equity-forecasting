"""Reference-function whitening and augmented QR, with no coordinate jitter."""

from __future__ import annotations

import numpy as np
import torch


def whiten(bq, tolerance=1e-10):
    _, singular, vt = np.linalg.svd(bq / np.sqrt(len(bq)), full_matrices=False)
    keep = singular > tolerance * singular[0]
    transform = vt.T[:, keep] / singular[keep]
    return transform, {
        "rank": int(keep.sum()),
        "dimension": bq.shape[-1],
        "singular_values": singular,
        "tolerance": tolerance,
        "full_rank": bool(keep.all()),
    }


def qr_fit(psi, features, mask, penalty, prior=None, debias=False):
    """Fit each distinct output mask once; expose the exact observation map."""
    count, length, rank = psi.shape
    dims = features.shape[-1]
    prior = np.zeros((rank, dims)) if prior is None else prior
    coefficients = np.zeros((count, rank, dims))
    observation = np.zeros((count, dims, rank, length))
    shrink = np.zeros((count, dims, rank, rank))
    groups = {}
    for d in range(dims):
        groups.setdefault(mask[..., d].tobytes(), []).append(d)
    for columns in groups.values():
        m = mask[..., columns[0]].astype(float)
        identity = np.broadcast_to(np.eye(rank), (count, rank, rank))
        design = np.concatenate(
            (psi * np.sqrt(m)[..., None], np.sqrt(penalty) * identity), axis=1
        )
        targets = np.concatenate(
            (
                features[..., columns] * np.sqrt(m)[..., None],
                np.broadcast_to(
                    np.sqrt(penalty) * prior[:, columns], (count, rank, len(columns))
                ),
            ),
            axis=1,
        )
        q, r = np.linalg.qr(design, mode="reduced")
        gamma = np.linalg.solve(r, q.swapaxes(-1, -2) @ targets)
        mapping = np.linalg.solve(
            r, q[:, :length].swapaxes(-1, -2) * np.sqrt(m)[:, None]
        )
        c = np.linalg.solve(r, q[:, length:].swapaxes(-1, -2) * np.sqrt(penalty))
        if debias:
            gamma = gamma + c @ (gamma - prior[:, columns][None])
            mapping = (identity + c) @ mapping
            c = c @ c
        for j, d in enumerate(columns):
            coefficients[..., d] = gamma[..., j]
            observation[:, d] = mapping
            shrink[:, d] = c
    return coefficients, observation, shrink


def torch_whiten(bq, tolerance=1e-10):
    _, s, vh = torch.linalg.svd(bq / np.sqrt(len(bq)), full_matrices=False)
    keep = s.detach() > tolerance * s[0].detach()
    return vh.T[:, keep] / s[keep]


def torch_fit(psi, features, mask, penalty, prior=None, debias=False):
    n, length, rank = psi.shape
    d = features.shape[-1]
    prior = (
        torch.zeros((rank, d), dtype=psi.dtype, device=psi.device)
        if prior is None
        else prior
    )
    root = mask.to(psi.dtype).sqrt().transpose(1, 2)
    identity = torch.eye(rank, dtype=psi.dtype, device=psi.device).expand(n, d, -1, -1)
    design = torch.cat(
        (psi[:, None] * root[..., None], np.sqrt(penalty) * identity), -2
    )
    target = torch.cat(
        (
            features.transpose(1, 2) * root,
            np.sqrt(penalty) * prior.T[None].expand(n, -1, -1),
        ),
        -1,
    )[..., None]
    q, r = torch.linalg.qr(design, mode="reduced")
    coefficient = torch.linalg.solve_triangular(
        r, q.transpose(-1, -2) @ target, upper=True
    ).squeeze(-1)
    if debias:
        c = torch.linalg.solve_triangular(
            r, q[..., -rank:, :].transpose(-1, -2) * np.sqrt(penalty), upper=True
        )
        coefficient = coefficient + (
            c @ (coefficient - prior.T[None])[..., None]
        ).squeeze(-1)
    return coefficient.transpose(1, 2)
