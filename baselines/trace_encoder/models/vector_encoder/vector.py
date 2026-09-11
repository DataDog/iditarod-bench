import torch.nn as nn

from baselines.trace_encoder.models.utils import IdentityTraceEncoder


def build_vector_encoder(model_name: str, input_dim: int) -> nn.Module:
    """Encoder for a trace already represented as a vector, which is a passthrough.

    ``model_name`` (handcrafted, stv, scpv) selects the FEATURISATION, and that happens in the data
    layer, so nothing is left to encode here and the module only carries the width downstream.
    """
    return IdentityTraceEncoder(input_dim=input_dim)
