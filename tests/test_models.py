import pytest
import torch

from gdgnn.data.splits import split_edges
from gdgnn.models import GeneDiseaseVGAE, build_link_predictor
from gdgnn.models.decoders import InnerProductDecoder, MLPDecoder


@pytest.mark.parametrize("architecture", ["gcn", "graphsage", "gat", "rgcn"])
def test_link_predictor_forward_shape(small_graph, architecture):
    splits = split_edges(small_graph, 0.7, 0.15, 0.15, negative_sampling_ratio=1.0, seed=0)
    model = build_link_predictor(
        architecture=architecture,
        gene_feat_dim=small_graph.gene_feat_dim,
        disease_feat_dim=small_graph.disease_feat_dim,
        hidden_channels=16,
        out_channels=8,
        num_layers=2,
        dropout=0.1,
        decoder_name="inner_product",
        gat_heads=2,
    )
    edge_index, edge_type = small_graph.full_message_passing_edges(
        splits["train"].message_passing_gd_index
    )
    query = small_graph.to_global_pairs(splits["train"].edge_label_index)
    logits = model(small_graph.gene_x, small_graph.disease_x, edge_index, query, edge_type)
    assert logits.shape == (query.size(1),)
    assert torch.isfinite(logits).all()


def test_vgae_forward_and_kl(small_graph):
    splits = split_edges(small_graph, 0.7, 0.15, 0.15, negative_sampling_ratio=1.0, seed=0)
    model = GeneDiseaseVGAE(
        gene_feat_dim=small_graph.gene_feat_dim,
        disease_feat_dim=small_graph.disease_feat_dim,
        hidden_channels=16,
        out_channels=8,
        num_layers=2,
        dropout=0.1,
    )
    edge_index, edge_type = small_graph.full_message_passing_edges(
        splits["train"].message_passing_gd_index
    )
    query = small_graph.to_global_pairs(splits["train"].edge_label_index)
    logits = model(small_graph.gene_x, small_graph.disease_x, edge_index, query, edge_type)
    assert logits.shape == (query.size(1),)
    kl = model.kl_loss()
    assert kl.item() >= 0 or torch.isfinite(kl)


def test_decoders_output_shapes():
    z_src = torch.randn(10, 8)
    z_dst = torch.randn(10, 8)
    inner = InnerProductDecoder()
    assert inner(z_src, z_dst).shape == (10,)
    mlp = MLPDecoder(in_channels=8)
    assert mlp(z_src, z_dst).shape == (10,)
