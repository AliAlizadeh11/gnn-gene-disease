from gdgnn.data.splits import split_edges


def test_split_fractions_sum_to_total_edges(small_graph):
    splits = split_edges(small_graph, 0.7, 0.15, 0.15, negative_sampling_ratio=1.0, seed=0)
    n_pos_total = (
        int(splits["train"].edge_label.sum().item())
        + int(splits["val"].edge_label.sum().item())
        + int(splits["test"].edge_label.sum().item())
    )
    assert n_pos_total == small_graph.gene_disease_index.size(1)


def test_no_val_test_leakage_into_train_message_passing(small_graph):
    splits = split_edges(small_graph, 0.7, 0.15, 0.15, negative_sampling_ratio=1.0, seed=0)
    train_mp = {
        (int(g), int(d))
        for g, d in splits["train"].message_passing_gd_index.t().tolist()
    }
    val_pos = {
        (int(g), int(d))
        for (g, d), label in zip(
            splits["val"].edge_label_index.t().tolist(), splits["val"].edge_label.tolist()
        )
        if label == 1
    }
    assert train_mp.isdisjoint(val_pos)


def test_negatives_are_not_known_positives(small_graph):
    splits = split_edges(small_graph, 0.7, 0.15, 0.15, negative_sampling_ratio=1.0, seed=0)
    known_positive = {
        (int(g), int(d)) for g, d in small_graph.gene_disease_index.t().tolist()
    }
    for phase in ("train", "val", "test"):
        s = splits[phase]
        for (g, d), label in zip(s.edge_label_index.t().tolist(), s.edge_label.tolist()):
            if label == 0:
                assert (g, d) not in known_positive


def test_negative_sampling_ratio_respected(small_graph):
    splits = split_edges(small_graph, 0.7, 0.15, 0.15, negative_sampling_ratio=2.0, seed=1)
    for phase in ("train", "val", "test"):
        labels = splits[phase].edge_label
        n_pos = int(labels.sum().item())
        n_neg = int((labels == 0).sum().item())
        assert n_neg == 2 * n_pos


def test_global_index_offset(small_graph):
    local = small_graph.gene_disease_index[:, :5]
    glob = small_graph.to_global_pairs(local)
    assert (glob[1] == local[1] + small_graph.num_genes).all()
