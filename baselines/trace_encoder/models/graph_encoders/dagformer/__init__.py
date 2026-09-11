"""DAGformer (DAG+SAT) trace encoder.

``layers.py`` / ``gnn_layers.py`` / ``utils.py`` are vendored byte-for-byte from upstream DAGformer
(LUOyk1999/DAGformer, MIT — see ``LICENSE``), each with a provenance header listing its modifications
(torch_scatter -> torch_geometric.utils.scatter; dropped the unused ``to_tqk``; re-added SAT's optional
degree-scaler hook). ``encoder.py`` is the IDITAROD wrapper bridging the data contract.
"""
from baselines.trace_encoder.models.graph_encoders.dagformer.encoder import DAGformerTraceEncoder

__all__ = ["DAGformerTraceEncoder"]
