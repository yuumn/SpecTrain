from torch import nn

from ..common import RecurrentDraftDecoder


class Eagle31Draft(RecurrentDraftDecoder):
    """EAGLE3.1 recurrent draft with normalized Qwen3.6-35B-A3B features and feedback."""

    def __init__(self, architecture):
        feature_norms = nn.ModuleList(
            nn.RMSNorm(architecture["target_width"]) for _ in architecture["layer_ids"]
        )
        super().__init__(architecture, output_norm=nn.RMSNorm, feature_norms=feature_norms)

    def readout(self, state):
        normalized = self.norm(state)
        return normalized, self.output(normalized), None
