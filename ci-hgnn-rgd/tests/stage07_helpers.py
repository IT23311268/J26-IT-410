"""Synthetic Stage 06 publication for end-to-end Stage 07 tests."""

import numpy as np
from stage06_helpers import fixture_config, refresh

from ci_hgnn_rgd.graph.workflow import build_graph
from ci_hgnn_rgd.learning.config import Stage07Config


def graph_config(tmp_path):
    def populate(values):
        papers = values["papers"]
        for i in range(4, 17):
            papers.append(dict(papers[2], canonical_paper_id=f"p:{i}", record_key=f"paper:{i}",
                               source_record_id=str(i), title=f"Paper {i}"))
        template = values["citations"][0]
        values["citations"].clear()
        for i in range(1, 17):
            for offset in (1, 3):
                j = (i + offset - 1) % 16 + 1
                contexts = ["ctx:1", "ctx:2"]
                if (i, j) != (1, 2):
                    key = f"extra:{i}:{j}"
                    contexts = [key]
                    values["intents"].append(dict(values["intents"][0], citation_context_id=key,
                          source_record_id=key, citing_paper_id=f"p:{i}", cited_paper_id=f"p:{j}"))
                values["citations"].append(dict(template, edge_id=f"c:{i}:{j}",
                   source_paper_id=f"p:{i}", target_paper_id=f"p:{j}", citation_context_ids=contexts))

    base = fixture_config(tmp_path, mutate=populate)
    np.save(base.inputs.topic_run / "paper_embeddings.npy",
            np.random.default_rng(12).normal(size=(16, 2)).astype("float32"), allow_pickle=False)
    refresh(base.inputs.topic_run, "stage05_manifest.json")
    result = build_graph(base)
    return Stage07Config(graph_root=base.output_dir, graph_version=result["graph_version"],
            output_dir=tmp_path / "models", export_dir=tmp_path / "exports",
            report_dir=tmp_path / "reports07", epochs=2, hidden_dim=8, num_heads=2,
            batch_size=8, cpu_threads=1, dropout=0.1, fanout=(4, 4))
