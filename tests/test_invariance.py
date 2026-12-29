import torch

from ccg.losses import contrastive_invariance


def test_contrastive_invariance_sums_over_environment_pairs():
    g = torch.Generator().manual_seed(0)
    docs = torch.randn(2, 16, 4, generator=g)                       # (players, batch, dims)
    assert contrastive_invariance([docs, docs.clone(), docs.clone()]).item() < 1e-8
    other = torch.randn(2, 16, 4, generator=g)
    # envs [a, b, a]: pairs (a, b) and (b, a) contribute, (a, a) does not
    three = contrastive_invariance([docs, other, docs.clone()])
    x = torch.stack([docs, other, docs])
    z = (x - x.mean(dim=(0, -2), keepdim=True)) / (x.std(dim=(0, -2), keepdim=True) + 1e-6)
    assert torch.allclose(three, 2 * (z[0] - z[1]).pow(2).mean())


def test_contrastive_invariance_does_not_reward_shrinking_features():
    # Distances are measured on batch-standardised features: scaling every feature by 0.01 (the collapse an
    # unstandardised distance rewards) leaves the loss unchanged.
    g = torch.Generator().manual_seed(0)
    docs = torch.randn(5, 16, 8, generator=g)                       # (players, batch, dims)
    views = [docs + 0.3 * torch.randn(docs.shape, generator=g) for _ in range(3)]
    full = contrastive_invariance(views)
    shrunk = contrastive_invariance([0.01 * v for v in views])
    assert abs(full.item() - shrunk.item()) < 1e-3 * full.item()
    # Unrelated views: about 2 per pair (unit variance per dim).
    noise = [torch.randn(5, 512, 8, generator=g) for _ in range(2)]
    assert abs(contrastive_invariance(noise).item() - 2.0) < 0.1
