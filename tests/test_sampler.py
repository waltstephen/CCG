"""Training order under resumes: a run restarted at any epoch, or inside one, must see the batches of an
uninterrupted run (persistent DataLoader workers used to shift the order of every resumed epoch >= 1)."""
from torch.utils.data import DataLoader

from ccg.training.trainer import EpochSampler


def _epochs(sampler, epochs, skips=None, workers=2):
    loader = DataLoader(list(range(23)), batch_sampler=sampler, num_workers=workers, persistent_workers=workers > 0)
    out = []
    for e in epochs:
        sampler.set_epoch(e, (skips or {}).get(e, 0))
        out.append([b.tolist() for b in loader])
    return out


def test_epoch_order_does_not_depend_on_earlier_epochs_or_resumes():
    full = _epochs(EpochSampler(23, 4, seed=1), [0, 1, 2])
    resumed = _epochs(EpochSampler(23, 4, seed=1), [1, 2])               # fresh loader started at epoch 1
    assert resumed == full[1:]
    inside = _epochs(EpochSampler(23, 4, seed=1), [1, 2], skips={1: 2})
    assert inside == [full[1][2:], full[2]]                               # resumed after 2 batches of epoch 1
    assert full[0] != full[1]


def test_uniform_epoch_is_a_permutation_and_seeds_differ():
    a = sum(_epochs(EpochSampler(23, 4, seed=1), [0], workers=0)[0], [])
    b = sum(_epochs(EpochSampler(23, 4, seed=2), [0], workers=0)[0], [])
    assert sorted(a) == list(range(23)) and a != b
