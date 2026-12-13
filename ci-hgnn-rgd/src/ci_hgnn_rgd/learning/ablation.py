"""Training-input transformations, never split or candidate changes."""

from .config import change_config


def apply_ablation(data, config):
    result = data.clone()
    name = config.ablation
    if name == "no_intent":
        config = change_config(config, intent_strategy="none")
        for key in result.edge_types:
            if "missing_intent" in result[key]:
                result[key].missing_intent.fill_(True)
                result[key].edge_attr[:, :4].zero_()
    if name == "hard_intent":
        import torch
        for key in result.edge_types:
            store = result[key]
            if "missing_intent" in store:
                present = ~store.missing_intent
                probs = store.edge_attr[present, :3]
                store.edge_attr[present, :3] = torch.nn.functional.one_hot(
                    probs.argmax(1), 3).float()
    for key in list(result.edge_types):
        remove = (
            (name == "no_topics" and "topic" in (key[0], key[2]))
            or (name == "no_authors" and "author" in (key[0], key[2]))
            or (name == "no_investigation" and "investigat" in key[1])
            or (name == "citation_only" and key != ("paper", "cites", "paper"))
        )
        if remove:
            del result[key]
    for kind, relation in (("author", "authored_by"), ("topic", "associated_with_topic")):
        if kind in result.node_types and ("paper", relation, kind) not in result.edge_types:
            result[kind].x.zero_()
    if name == "no_temporal":
        config = change_config(config, include_year=False)
        for kind in result.node_types:
            for attr in ("publication_year", "has_publication_year"):
                if attr in result[kind]:
                    result[kind][attr].zero_()
    return result, config
