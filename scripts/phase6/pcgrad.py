
import torch
import random


def pcgrad_project(task_grads, eps=1e-12, seed=42):
    """
    Apply PCGrad to a list of task gradients.

    Each task gradient must be a flattened 1D tensor
    over the same trainable parameter set.

    Returns:
        projected_mean: aggregated projected gradient
        projected_grads: individual projected gradients
        diagnostics: pairwise projection information
    """

    if len(task_grads) < 2:
        raise ValueError("PCGrad requires at least two task gradients.")

    shapes = [g.shape for g in task_grads]

    if len(set(shapes)) != 1:
        raise ValueError("All task gradients must have identical shapes.")

    original = [g.detach().clone() for g in task_grads]
    projected = [g.clone() for g in original]

    rng = random.Random(seed)

    diagnostics = []

    for i in range(len(original)):
        other_indices = list(range(len(original)))
        other_indices.remove(i)
        rng.shuffle(other_indices)

        for j in other_indices:
            gi = projected[i]
            gj = original[j]

            dot = torch.dot(gi, gj)
            norm_sq = torch.dot(gj, gj)

            cosine = dot / (
                torch.norm(gi) * torch.norm(gj) + eps
            )

            conflict = bool(dot.item() < 0)

            if conflict and norm_sq.item() > eps:
                projected[i] = (
                    gi - (dot / (norm_sq + eps)) * gj
                )

            diagnostics.append({
                "task_i": i,
                "task_j": j,
                "dot_product": float(dot.item()),
                "cosine": float(cosine.item()),
                "conflict": conflict,
            })

    projected_mean = torch.stack(projected).mean(dim=0)

    return projected_mean, projected, diagnostics


def pairwise_gradient_metrics(task_grads, eps=1e-12):
    """
    Calculate gradient norms and pairwise cosine similarities.
    """

    results = []

    for i in range(len(task_grads)):
        for j in range(i + 1, len(task_grads)):

            gi = task_grads[i]
            gj = task_grads[j]

            dot = torch.dot(gi, gj)
            norm_i = torch.norm(gi)
            norm_j = torch.norm(gj)

            cosine = dot / (norm_i * norm_j + eps)

            results.append({
                "task_i": i,
                "task_j": j,
                "cosine": float(cosine.item()),
                "dot_product": float(dot.item()),
                "norm_i": float(norm_i.item()),
                "norm_j": float(norm_j.item()),
                "negative_cosine": bool(cosine.item() < 0),
            })

    return results
