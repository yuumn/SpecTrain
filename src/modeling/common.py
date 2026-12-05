"""Shared decoder layers and rollout operations for SpecTrain draft models."""

import torch
from torch import nn
from torch.nn import functional as F


class TokenTransition(nn.Module):
    """A low-rank correction conditioned on the preceding token and draft state."""

    def __init__(self, vocab_size, width):
        super().__init__()
        rank = min(16, width)
        self.previous = nn.Embedding(vocab_size, rank)
        self.next = nn.Embedding(vocab_size, rank)
        self.gate = nn.Linear(width, rank)
        nn.init.zeros_(self.next.weight)

    def conditioned_state(self, hidden, previous):
        return self.previous(previous) * self.gate(hidden).tanh()

    def forward(self, logits, hidden, previous):
        return logits + F.linear(self.conditioned_state(hidden, previous), self.next.weight)


class TopKTokenTransition(TokenTransition):
    """Correct the highest scoring candidates before choosing the next token."""

    def forward(self, logits, hidden, previous):
        transition = self.conditioned_state(hidden, previous)
        values, candidates = logits.topk(min(16, logits.size(-1)), dim=-1)
        values = values + (transition.unsqueeze(-2) * self.next(candidates)).sum(-1)
        # Keep non-candidate logits differentiable during training.
        base = logits if self.training else torch.full_like(logits, -torch.inf)
        return base.scatter(-1, candidates, values)


class DraftDecoder(nn.Module):
    """Fuse teacher features and roll out token proposals for training or sampling."""

    def __init__(self, architecture, output_norm, feature_norms=None):
        super().__init__()
        self.architecture = architecture
        self.kind = architecture["kind"]
        self.length = architecture["length"]
        width = architecture["width"]
        vocab = architecture["vocab_size"]
        self.fuse = nn.Linear(architecture["feature_width"], width)
        self.feature_norms = feature_norms
        self.emb = nn.Embedding(vocab, width)
        self.output = nn.Linear(width, vocab, bias=False)
        self.positions = nn.Embedding(self.length, width)
        self.decode = nn.TransformerDecoderLayer(
            width, 4, 2 * width, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.norm = output_norm(width)

    def _rollout(self, features, previous, length, mask, sampler):
        features = features.to(self.fuse.weight.dtype)
        if self.feature_norms is not None:
            layers = features.chunk(len(self.feature_norms), dim=-1)
            features = torch.cat([norm(layer) for layer, norm in zip(layers, self.feature_norms)], dim=-1)
        memory = self.fuse(features)
        positions = self.positions.weight[:length]
        token = previous[:, 0]
        state = self.initial_state(memory, token, positions, mask)
        logits_per_step, confidences, tokens = [], [], []

        for index in range(length):
            state, logits, confidence = self.decode_step(state, token, index, memory, positions, mask)
            logits_per_step.append(logits)
            if confidence is not None:
                confidences.append(confidence)
            if sampler is not None:
                token = sampler(logits)
                tokens.append(token)
            elif index + 1 < length:
                token = previous[:, index + 1]
        return (torch.stack(logits_per_step, dim=1),
                torch.stack(confidences, dim=1) if confidences else None,
                torch.stack(tokens, dim=1) if tokens else None)

    def forward(self, features, previous, context_padding=None, generate=False):
        sampler = (lambda logits: logits.argmax(-1)) if generate else None
        return self._rollout(features, previous, previous.size(1), context_padding, sampler)

    @torch.no_grad()
    def propose(self, features, anchor_ids, length, sampler):
        if not 0 < length <= self.length:
            raise ValueError(f"起草长度应在 1 至 {self.length} 之间")
        logits, _, tokens = self._rollout(features, anchor_ids.reshape(-1, 1), length, None, sampler)
        return tokens, logits


class RecurrentDraftDecoder(DraftDecoder):
    """Start at the last valid context state and decode one proposal at a time."""

    def initial_state(self, memory, anchor, positions, mask):
        if mask is None:
            return memory[:, -1]
        return memory[torch.arange(len(memory), device=memory.device), (~mask).sum(-1) - 1]

    def decode_step(self, state, token, index, memory, positions, mask):
        query = self.emb(token) + state + positions[index]
        state = self.decode(query[:, None], memory, memory_key_padding_mask=mask)[:, 0]
        return self.readout(state)


class BlockDraftDecoder(DraftDecoder):
    """Decode an anchor and mask slots together, then score the block in order."""

    def make_slots(self, anchor, positions):
        slots = positions.unsqueeze(0).expand(len(anchor), -1, -1).clone()
        slots[:, 0] = slots[:, 0] + self.emb(anchor)
        return slots

    def initial_state(self, memory, anchor, positions, mask):
        return self.decode(self.make_slots(anchor, positions), memory, memory_key_padding_mask=mask)

    def decode_step(self, block, token, index, memory, positions, mask):
        logits, confidence = self.score_token(block[:, index], token)
        return block, logits, confidence
