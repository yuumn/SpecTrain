from torch import nn

from ..common import BlockDraftDecoder


class DFlashDraft(BlockDraftDecoder):
    """DFlash block decoder over Qwen3.8-27B features with a vocabulary projection."""

    def __init__(self, architecture):
        super().__init__(architecture, output_norm=nn.LayerNorm)

    def score_token(self, hidden, previous):
        return self.output(self.norm(hidden)), None
