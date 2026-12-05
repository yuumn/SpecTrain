from torch import nn

from ..common import BlockDraftDecoder, TokenTransition


class DSparkDraft(BlockDraftDecoder):
    """DSpark block decoder for Qwen3.6-35B-A3B with a transition head and confidence head."""

    def __init__(self, architecture):
        super().__init__(architecture, output_norm=nn.LayerNorm)
        width = architecture["width"]
        self.transition = TokenTransition(architecture["vocab_size"], width)
        self.confidence = nn.Linear(width, 1)

    def score_token(self, hidden, previous):
        logits = self.output(self.norm(hidden))
        return self.transition(logits, hidden, previous), self.confidence(hidden).squeeze(-1)
