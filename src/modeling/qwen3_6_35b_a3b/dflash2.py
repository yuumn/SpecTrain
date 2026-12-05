from torch import nn
from torch.nn import functional as F

from ..common import BlockDraftDecoder, TopKTokenTransition


class DFlash2Draft(BlockDraftDecoder):
    """DFlash2 block decoder for Qwen3.6-35B-A3B with causal mixing and top-k selection."""

    def __init__(self, architecture):
        super().__init__(architecture, output_norm=nn.LayerNorm)
        width = architecture["width"]
        self.conv = nn.Linear(width, width // 4)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        self.transition = TopKTokenTransition(architecture["vocab_size"], width)

    def make_slots(self, anchor, positions):
        slots = super().make_slots(anchor, positions)
        prior = F.pad(slots[:, :-1], (0, 0, 1, 0))
        return slots + prior * self.conv(slots).tanh().repeat_interleave(4, dim=-1)

    def score_token(self, hidden, previous):
        logits = self.output(self.norm(hidden))
        return self.transition(logits, hidden, previous), None
