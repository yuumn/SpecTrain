"""Draft losses and their masked, distributed reduction."""
import torch
from torch import distributed as dist
from torch.nn import functional as F


def compute_cross_entropy_loss(log_probs, targets):
    """Per-token cross-entropy from draft log-probabilities and token IDs or teacher probabilities."""
    if targets.ndim == log_probs.ndim:
        return -(targets * log_probs).sum(dim=-1)
    return -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def compute_dpace_loss(token_ce, valid, alpha=0.5):
    """Per-anchor sum of token CE weighted by smoothed prefix survival."""
    if not 0 <= alpha <= 1:
        raise ValueError("D-PACE alpha must be in [0, 1]")
    with torch.no_grad():
        smoothed = alpha + (1 - alpha) * (-token_ce).exp()
        prefix = smoothed.masked_fill(~valid, 1).cumprod(dim=-1)
        weights = (prefix * valid).flip([-1]).cumsum(dim=-1).flip([-1])
    return (token_ce * weights * valid).sum(dim=-1)


def compute_l1_loss(log_probs, target_probs):
    """Per-token L1 distance between draft and teacher vocabulary distributions."""
    return (target_probs - log_probs.exp()).abs().sum(dim=-1)


def compute_confidence_loss(confidence_logits, acceptance):
    """Per-token DSpark BCE with detached teacher–draft overlap as its target."""
    return F.binary_cross_entropy_with_logits(
        confidence_logits.float(), acceptance.detach(), reduction="none"
    )


def compute_draft_loss(logits, target_logits, labels, valid, confidence, weights, eagle):
    logits, target_logits = logits.float(), target_logits.float()
    log_probs = logits.log_softmax(dim=-1)
    target_probs = target_logits.softmax(dim=-1)
    count = valid.sum()
    denominators = torch.stack([count, valid.any(-1).sum()]).float()
    if dist.is_initialized():
        dist.all_reduce(denominators)
        # FSDP averages gradients across ranks. Use the mean valid count per rank.
        denominators /= dist.get_world_size()
    tokens, anchors = denominators.clamp_min(torch.finfo(torch.float32).tiny).unbind()

    # The acceptance metric always needs L1, even when L1 has no training weight.
    with torch.set_grad_enabled(torch.is_grad_enabled() and weights.get("l1", 0) > 0):
        distance = compute_l1_loss(log_probs, target_probs)
    overlap = (1 - distance.detach() / 2).clamp(0, 1)

    terms = {}
    if weights.get("d_pace", 0) > 0 or (not eagle and weights.get("ce", 0) > 0):
        hard_ce = compute_cross_entropy_loss(log_probs, labels)
    if weights.get("ce", 0) > 0:
        token_ce = compute_cross_entropy_loss(log_probs, target_probs) if eagle else hard_ce
        terms["ce"] = (token_ce * valid).sum() / tokens
    if weights.get("d_pace", 0) > 0:
        terms["d_pace"] = compute_dpace_loss(hard_ce, valid).sum() / anchors
    if weights.get("l1", 0) > 0:
        terms["l1"] = (distance * valid).sum() / tokens
    if weights.get("confidence_loss", 0) > 0:
        terms["confidence_loss"] = (compute_confidence_loss(confidence, overlap) * valid).sum() / tokens

    loss = sum(terms[name] * weight for name, weight in weights.items() if weight > 0)
    correct = (logits.detach().argmax(-1) == target_logits.argmax(-1)) & valid
    return loss, correct.sum(), (overlap * valid).sum(), count
