from __future__ import annotations

from typing import Any

import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import Compose

from baselines.trace_encoder.data.graph import GraphTraceDataset


class SetTraceDataset(GraphTraceDataset):
    """A trace as a permutation-free set of span features, with no edge-derived attributes."""

    encoder_type = "set"
    state_filename = "set_vocab.json"
    store_filename = "sets.db"
    store_name = "sets"
    manifest_filename = "set_manifest.json"

    @classmethod
    def from_config(cls, cfg: Any) -> "SetTraceDataset":
        return cls(
            embed_features=cfg.embed_features,
            embed_dim=cfg.embed_dim,
            onehot_features=cfg.onehot_features,
            numerical_features=cfg.numerical_features,
            numerical_normalization=cfg.numerical_normalization,
            make_undirected=False,
            lap_eig_k=0,
            compute_topo_depth=False,
            compute_pace_struct=False,
            compute_dag_struct=False,
        )

    def cache_fingerprint(self) -> str:
        """Hash only set values: node features and their fitted encodings/normalizations."""
        return (
            f":backend=sqlite"
            f":embed={sorted(self._embed_features)}"
            f":embed_dim={self._embed_dim}"
            f":onehot={sorted(self._onehot_features)}"
            f":num={self._numerical_features}"
            f":num_norm={self._num_norms}"
        )

    def empty(self) -> Data:
        """A one-span zero set used for fixed-width padding."""
        return Data(
            x_cat=torch.zeros((1, len(self._embed_features)), dtype=torch.long),
            x_onehot=torch.zeros((1, self.onehot_total_dim), dtype=torch.float32),
            x_num=torch.zeros((1, len(self._numerical_features)), dtype=torch.float32),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            num_nodes=1,
        )

    def db_schema(self) -> dict:
        """SQLite schema for node features plus the explicit empty-edge contract."""
        if not self._fitted:
            raise RuntimeError(
                "SetTraceDataset.db_schema requires fit() / load() first"
            )
        return {
            "x_cat": {
                "dtype": torch.long,
                "size": (-1, len(self._embed_features)),
            },
            "x_onehot": {
                "dtype": torch.float32,
                "size": (-1, self.onehot_total_dim),
            },
            "x_num": {
                "dtype": torch.float32,
                "size": (-1, len(self._numerical_features)),
            },
            "edge_index": {"dtype": torch.long, "size": (2, -1)},
            "num_nodes": int,
        }

    def _make_pipeline(self) -> Compose:
        """No SPD, centrality, positional encodings, or edge transforms for sets."""
        return Compose([])

    def _build_graph(self, spans: pd.DataFrame) -> Data:
        """Use a PyG ``Data`` only as the batching interface, with no edges."""
        spans = spans.reset_index(drop=True)
        return Data(
            x_cat=self._build_cat_embed(spans),
            x_onehot=self._build_onehot(spans),
            x_num=self._build_numerical(spans),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            num_nodes=len(spans),
        )
