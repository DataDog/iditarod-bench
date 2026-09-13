"""DAGformer (DAG+SAT) trace encoder.

``layers.py``, ``gnn_layers.py``, and ``utils.py`` are adapted from upstream
DAGformer and SAT. See their per-file provenance headers and the bundled
``LICENSE``. ``encoder.py`` is the Iditarod integration.
"""
from baselines.trace_encoder.models.graph_encoders.dagformer.encoder import DAGformerTraceEncoder

__all__ = ["DAGformerTraceEncoder"]
