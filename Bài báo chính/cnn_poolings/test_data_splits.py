"""
Regression tests for the data-splitting protocol (PROMPT.md section 1b).

Two invariants, and one demonstration that the legacy code violates both:

  1. No image from the official test set appears in train or validation.
  2. Two different training seeds see exactly the same partition.

`test_legacy_mode_leaks_the_official_test_set` and
`test_legacy_partition_moves_with_the_seed` are the required evidence that these
tests fail on the pre-fix code: they run the same checks against
`split_mode='legacy'` -- which is the old code path, preserved verbatim -- and
assert that they come out violated.  If someone ever "fixes" the legacy path,
those two tests fail and say so, rather than the invariants quietly becoming
untestable.

    python -m cnn_poolings.test_data_splits            # everything, needs CIFAR-10
    python -m cnn_poolings.test_data_splits --fast     # index-level tests only
"""
import hashlib
import sys

import numpy as np

from .data_splits import (DEFAULT_VAL_FRACTION, SPLIT_RANDOM_STATE,
                          official_index_split, prepare_splits, split_id)

DATASET = 'cifar10'


def _image_digests(x):
    """One digest per image, so set operations answer 'is this image in here?'."""
    flat = np.ascontiguousarray(x).reshape(len(x), -1)
    return [hashlib.blake2b(row.tobytes(), digest_size=16).digest() for row in flat]


def _official_test_digests():
    from .data import load_raw_splits
    (_, _), (x_te, _) = load_raw_splits(DATASET)
    return set(_image_digests(x_te))


def _leak_count(splits):
    """
    How many images of the OFFICIAL test set were used for training/validation.

    Measured against the publisher's test set, not against whatever partition the
    run calls "test".  The legacy path partitions its merged pool disjointly, so
    no image is literally in two of its own splits -- the defect is that ~80% of
    the official test set lands in its train/val, which is only visible from
    outside the partition.
    """
    (x_tr, _), (x_va, _), _ = splits
    official = _official_test_digests()
    return sum(1 for d in _image_digests(x_tr) + _image_digests(x_va) if d in official)


# --------------------------------------------------------------------------
# Index-level: cheap, no dataset needed
# --------------------------------------------------------------------------

def test_index_split_is_disjoint_and_covers_the_pool():
    labels = np.repeat(np.arange(10), 500)
    train_idx, val_idx = official_index_split(labels, val_fraction=0.1)

    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert len(train_idx) + len(val_idx) == len(labels)
    np.testing.assert_array_equal(np.union1d(train_idx, val_idx),
                                  np.arange(len(labels)))
    assert len(val_idx) == 500, len(val_idx)


def test_index_split_is_stratified():
    labels = np.repeat(np.arange(10), 500)
    _, val_idx = official_index_split(labels, val_fraction=0.1)
    counts = np.bincount(labels[val_idx], minlength=10)
    assert counts.min() == counts.max() == 50, counts


def test_index_split_ignores_the_training_seed():
    """
    The carve depends on SPLIT_RANDOM_STATE alone.

    This is the invariant that keeps the paired design honest: the seed argument
    the old runner passed here (`random_state=seed`) does not exist any more, so
    there is no way for a caller to make the split follow the seed by accident.
    """
    labels = np.repeat(np.arange(10), 500)
    a = official_index_split(labels)
    b = official_index_split(labels, random_state=SPLIT_RANDOM_STATE)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert split_id(*a) == split_id(*b)


def test_carved_test_set_is_disjoint_fixed_and_stratified():
    """
    The Imagenette path: its published held-out split is 500 images, so the test
    set is carved from the train pool instead (see TEST_FROM_TRAIN_POOL).  Index
    level, so the invariant is checked without loading 13k images.
    """
    from .data_splits import carve_test_from_pool

    labels = np.repeat(np.arange(10), 1289)          # ~ the Imagenette pool
    rest, test = carve_test_from_pool(labels, 0.20)
    assert len(np.intersect1d(rest, test)) == 0
    assert len(rest) + len(test) == len(labels)
    assert abs(len(test) / len(labels) - 0.20) < 0.01, len(test)

    # train/val then come out of `rest` only -- the test rows are gone by then
    train_rel, val_rel = official_index_split(labels[rest], val_fraction=0.20)
    train_idx, val_idx = rest[train_rel], rest[val_rel]
    assert len(np.intersect1d(train_idx, test)) == 0
    assert len(np.intersect1d(val_idx, test)) == 0

    again = carve_test_from_pool(labels, 0.20)[1]
    np.testing.assert_array_equal(test, again)       # same rows every seed
    counts = np.bincount(labels[test], minlength=10)
    assert counts.max() - counts.min() <= 1, counts   # stratified to rounding


def test_split_id_separates_different_partitions():
    labels = np.repeat(np.arange(10), 500)
    fixed = official_index_split(labels)
    moved = official_index_split(labels, random_state=SPLIT_RANDOM_STATE + 1)
    assert split_id(*fixed) != split_id(*moved), \
        'split_id must distinguish partitions, or it cannot prove pairing'


# --------------------------------------------------------------------------
# Dataset-level: the actual protocol, on real CIFAR-10
# --------------------------------------------------------------------------

def test_official_test_set_never_enters_train_or_val():
    splits, sid = prepare_splits(DATASET, split_mode='official', normalise=False)
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = splits

    assert len(x_te) == 10000, f'official CIFAR-10 test is 10,000, got {len(x_te)}'
    assert len(x_tr) + len(x_va) == 50000, (len(x_tr), len(x_va))
    assert len(x_va) == int(50000 * DEFAULT_VAL_FRACTION[DATASET]), len(x_va)

    leaked = _leak_count(splits)
    assert leaked == 0, f'{leaked} official-test images found in train/val'
    assert sid and not sid.startswith('legacy'), sid


def test_official_split_is_identical_across_seeds():
    """
    Simulates the runner's seed loop: seeds must not reach the partition at all.

    `prepare_splits` takes no seed, so the check is that repeated calls -- which
    is what a multi-seed sweep does -- return the same split_id and the same
    validation labels in the same order.
    """
    (_, (_, y_va_a), _), sid_a = prepare_splits(DATASET, split_mode='official',
                                                normalise=False)
    (_, (_, y_va_b), _), sid_b = prepare_splits(DATASET, split_mode='official',
                                                normalise=False)
    assert sid_a == sid_b, (sid_a, sid_b)
    np.testing.assert_array_equal(y_va_a, y_va_b)


def test_legacy_mode_leaks_the_official_test_set():
    """FAILS-ON-OLD-CODE evidence for invariant 1."""
    splits = prepare_splits(DATASET, split_mode='legacy', normalise=False)[0]
    leaked = _leak_count(splits)
    assert leaked > 0, (
        'legacy split no longer leaks -- if the legacy path was changed, the '
        'evidence that the official path fixes something is now void')
    (x_tr, _), (x_va, _), (x_te, _) = splits
    print(f'    legacy: {leaked}/10000 official-test images trained on; '
          f'its "test" set is {len(x_te)} images drawn from the merged 60,000 pool')


def test_legacy_partition_moves_with_the_seed():
    """FAILS-ON-OLD-CODE evidence for invariant 2."""
    (_, (_, y_va_a), _), sid_a = prepare_splits(
        DATASET, split_mode='legacy', legacy_random_state=42, normalise=False)
    (_, (_, y_va_b), _), sid_b = prepare_splits(
        DATASET, split_mode='legacy', legacy_random_state=43, normalise=False)
    assert sid_a != sid_b
    assert not np.array_equal(y_va_a, y_va_b), \
        'legacy validation set was expected to move with random_state=seed'
    print('    legacy: two seeds -> two different partitions (paired design broken)')


FAST_TESTS = [
    test_index_split_is_disjoint_and_covers_the_pool,
    test_index_split_is_stratified,
    test_index_split_ignores_the_training_seed,
    test_carved_test_set_is_disjoint_fixed_and_stratified,
    test_split_id_separates_different_partitions,
]

DATA_TESTS = [
    test_official_test_set_never_enters_train_or_val,
    test_official_split_is_identical_across_seeds,
    test_legacy_mode_leaks_the_official_test_set,
    test_legacy_partition_moves_with_the_seed,
]


if __name__ == '__main__':
    tests = FAST_TESTS if '--fast' in sys.argv else FAST_TESTS + DATA_TESTS
    for test in tests:
        test()
        print(f'PASS: {test.__name__}')
    print(f'\n{len(tests)}/{len(tests)} passed')
