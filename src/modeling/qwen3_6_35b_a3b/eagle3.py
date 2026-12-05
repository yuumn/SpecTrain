from torch import nn

from ..common import RecurrentDraftDecoder


class Eagle3Draft(RecurrentDraftDecoder):
    """EAGLE3 recurrent draft for Qwen3.6-35B-A3B."""

    def __init__(self, architecture):
        super().__init__(architecture, output_norm=nn.LayerNorm)

    def readout(self, state):
        return state, self.output(self.norm(state)), None
