import pickle
from concurrent.futures import ThreadPoolExecutor

import torch
from torch_geometric.data import SQLiteDatabase

from baselines.trace_encoder.data.graph import GraphTraceDataset, storage_schema


def test_graph_sqlite_handle_is_thread_local(tmp_path):
    dataset = _attached_dataset(tmp_path)

    assert dataset._get_row(0)["num_nodes"] == 1
    main_db = dataset._graph_db_local.db

    with ThreadPoolExecutor(max_workers=1) as executor:
        worker_db, num_nodes = executor.submit(_read_row, dataset).result()

    assert num_nodes == 1
    assert worker_db is not main_db
    assert dataset._get_row(0)["num_nodes"] == 1
    assert dataset._graph_db_local.db is main_db


def test_graph_sqlite_thread_local_is_recreated_after_pickle(tmp_path):
    dataset = _attached_dataset(tmp_path)
    assert dataset._get_row(0)["num_nodes"] == 1

    restored = pickle.loads(pickle.dumps(dataset))

    assert restored._get_row(0)["num_nodes"] == 1
    assert restored._graph_db_local.db is not dataset._graph_db_local.db


def _read_row(dataset):
    row = dataset._get_row(0)
    return dataset._graph_db_local.db, row["num_nodes"]


def _attached_dataset(tmp_path):
    dataset = GraphTraceDataset(
        embed_features=[],
        embed_dim=0,
        onehot_features=[],
        numerical_features=[],
        numerical_normalization=[],
        make_undirected=False,
        compute_dag_struct=True,
    )
    dataset._fitted = True
    dataset._graph_db_path = str(tmp_path / "graphs.db")

    schema = storage_schema(dataset.db_schema())
    db = SQLiteDatabase(path=dataset._graph_db_path, name="graphs", schema=schema)
    db.insert(
        0,
        {
            "x_cat": torch.zeros((1, 0), dtype=torch.long),
            "x_onehot": torch.zeros((1, 0), dtype=torch.float32),
            "x_num": torch.zeros((1, 0), dtype=torch.float32),
            "edge_index": torch.zeros((2, 0), dtype=torch.long),
            "dag_rr_edge_index": torch.tensor([[0], [0]], dtype=torch.long),
            "dag_depth": torch.zeros(1, dtype=torch.long),
            "num_nodes": 1,
        },
    )
    db.close()
    return dataset
