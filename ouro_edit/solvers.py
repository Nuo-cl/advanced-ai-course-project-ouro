"""Fit one shared down projection. Keys and residuals are columns."""
import math
import torch


def columns(keys, targets, adapted):
    """keys: [batch, visits, d0], targets: [batch, d1]."""
    if keys.ndim != 3 or targets.ndim != 2 or len(keys) != len(targets) or not len(keys):
        raise ValueError("Expected batched keys and one target per request")
    if not adapted:
        return keys[:, 0].double().T, targets.double().T
    visits = keys.shape[1]
    k = keys.flatten(0, 1).double().T
    r = targets.double().repeat_interleave(visits, dim=0).T
    return k / math.sqrt(visits), r / math.sqrt(visits)


def pooled_basis(moments, adapted, config):
    """Intersection fixes the rank. Directions come from the pooled spectrum."""
    pooled = moments.double().mean(0)
    values, basis = torch.linalg.eigh(pooled)
    if not adapted:
        return basis[:, values.abs() < config["energy_threshold"]]
    excluded = torch.zeros_like(pooled)
    for moment in moments:
        eig, vectors = torch.linalg.eigh(moment.double())
        energy = eig.clamp_min(0)
        cutoff = config["reference_fraction"] * energy.sum()
        count = int((energy.cumsum(0) <= cutoff).sum())
        q = vectors[:, count:]
        excluded.addmm_(q, q.T)
    r = int((torch.linalg.eigvalsh(excluded) <= config["zero_tolerance"]).sum())
    if not r:
        raise ValueError("Empty allowed subspace. Check the reference data.")
    return basis[:, :r].contiguous()


def prepare(moments, solver, adapted, protocol):
    """Precompute one model-independent factor per physical layer."""
    if solver == "alphaedit":
        basis = pooled_basis(moments, adapted, protocol["projection"])
        eta = protocol["editor"]["alpha_eta"]["adapted" if adapted else "direct"]
        return solver, basis, eta
    if solver != "memit":
        raise ValueError(solver)
    c0 = moments.double().mean(0) * protocol["editor"]["memit_lambda"]
    eps = 1e-6 * max(float(c0.diagonal().mean()), 1e-12)
    c0.diagonal().add_(eps)
    return solver, torch.linalg.cholesky(c0), 1.0


def solve(keys, targets, adapted, prepared):
    """Compute the dual form in float64, avoiding an explicit inverse."""
    solver, factor, ridge = prepared
    k, r = columns(keys, targets, adapted)
    if solver == "memit":
        rhs = torch.cholesky_solve(k, factor)
    elif solver == "alphaedit":
        rhs = factor @ (factor.T @ k)
    else:
        raise ValueError(solver)
    system = k.T @ rhs
    system.diagonal().add_(ridge)
    delta = r @ torch.linalg.solve(system, rhs.T)
    if not torch.isfinite(delta).all():
        raise ArithmeticError("Non-finite update")
    return delta
