"""Neural-network decoders: MLP (M2), with GNN, transformer and recurrent variants to follow."""

from qec_certify.decoders.nn.mlp import MLPConfig, MLPDecoder
from qec_certify.decoders.nn.residual import ResidualMLPConfig, ResidualMLPDecoder

__all__ = ["MLPConfig", "MLPDecoder", "ResidualMLPConfig", "ResidualMLPDecoder"]
