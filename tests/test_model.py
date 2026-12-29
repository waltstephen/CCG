import numpy as np
import torch
from transformers import RobertaConfig, RobertaModel

from ccg.config import ModelArgs
from ccg.modeling import CCGModel


def _tiny_backbone(path) -> str:
    cfg = RobertaConfig(
        vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=40,
    )
    RobertaModel(cfg).save_pretrained(path)
    return str(path)


def test_labels_are_predicted_by_their_owner_through_intra_player_edges_only(tmp_path):
    torch.manual_seed(0)
    args = ModelArgs(backbone=_tiny_backbone(tmp_path), player_dim=8, sem_hidden=4, dropout=0.0)
    owner = np.array([0, 0, 1, 1])
    ideal = np.full((4, 4), 0.5, dtype=np.float32)
    np.fill_diagonal(ideal, 0.0)
    model = CCGModel(args, 4, owner=owner, ideal=ideal).eval()
    model.set_edges(~torch.eye(4, dtype=torch.bool))
    ids = torch.randint(3, 64, (2, 10))
    with torch.no_grad():
        out = model(ids)
        for label, k in enumerate(owner):
            assert torch.allclose(out.logits[:, label], out.player_logits[k, :, label])
        # edges between labels of different players are masked out (M = sum_k M_k)
        model.causal_w[0, 2] += 5.0
        model.causal_w[2, 0] += 5.0
        assert torch.allclose(model(ids).logits, out.logits)
        # an intra-player edge l_1 -> l_0 changes label 0 and nothing else
        model.causal_w[0, 1] += 5.0
        out3 = model(ids)
    assert not torch.allclose(out3.logits[:, 0], out.logits[:, 0])
    assert torch.allclose(out3.logits[:, 1:], out.logits[:, 1:])
