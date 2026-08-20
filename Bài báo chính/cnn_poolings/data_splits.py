"""
Train / validation / test partitioning.

Two protocols live here.  `get_data_splits` is the legacy one: it takes a single
pooled array and re-partitions it, which is only correct if the caller has not
already merged the official test set into that pool -- and `data.load_dataset`
had.  `prepare_splits` is the protocol of PROMPT.md section 1b: the official test
set is locked, only the official train pool is carved into train and validation,
and the carve is the SAME for every seed.

Why the split must not move with the seed: the paired design compares two arms at
one seed and treats the per-seed differences as independent draws.  If the split
is re-drawn per seed, then seed i's test images overlap seed j's training images,
the differences pick up a shared split component, and Var(d) computed as if they
were iid understates the truth -- the confidence interval comes out too narrow
and the type I error exceeds its nominal 5%.  The seed still controls weight
init, batch shuffling and dropout; it just no longer controls the data.
"""
import hashlib

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

# The carve of the official train pool into train/val.  A constant, deliberately
# NOT a seed and deliberately not exposed as one: every run of every arm at every
# seed must see the same validation set, otherwise validation accuracy is not
# comparable across the sweep it is used to steer.
SPLIT_RANDOM_STATE = 20260818

# Fraction of the official train pool held out for validation.
#   CIFAR-10  : 50,000 -> 45,000 train / 5,000 val   (0.10)
#   Imagenette: pool below, 0.20 because the pool is small
DEFAULT_VAL_FRACTION = {'cifar10': 0.10, 'cifar100': 0.10, 'mnist': 0.10,
                        'fashion_mnist': 0.10, 'stl10': 0.20, 'imagenette': 0.20}

# Datasets whose published held-out split is too small to test on.
#
# PROMPT.md section 1b assumed Imagenette ships 9,469 train / 3,925 validation.
# It does not: TFDS `imagenette/320px` has train = 12,894 and validation = 500
# (their sum, 13,394, is the number the old merged pipeline reported, which is
# how the wrong per-split figures survived).  A 500-image test set carries a
# standard error near 2 pp on accuracy, so no effect below about 4 pp could ever
# produce a confidence interval excluding zero -- locking it as THE test set
# would guarantee a null result for arithmetic reasons rather than scientific
# ones.
#
# So for these datasets the locked test set is carved out of the official train
# pool with the fixed split random_state, before train/val are carved from what
# remains.  It never enters training, it is identical for every seed, and it is
# large enough to measure with.  It is NOT the publisher's test set, and must not
# be reported as one; the publisher's 500 images stay untouched and are returned
# separately as an independent secondary check.
TEST_FROM_TRAIN_POOL = {'imagenette': 0.20}


def get_data_splits(x, y, split=5, random_state=42):
    """
    LEGACY holdout/K-fold partitioner.  Kept to reproduce pre-fix numbers.

    반환값: fold_data (리스트)
      fold_data[i] = ((x_train,y_train),(x_val,y_val),(x_test,y_test))

    - split이 0~1 사이의 float이면: holdout
      train_size=split, 나머지를 50:50으로 val/test 분할
    - split이 2 이상의 int이면: K-Fold
      n_splits=split
    """
    y_labels = np.argmax(y, axis=1)  # StratifiedKFold는 정수 라벨 필요
    fold_data = []

    # -------------------------------
    # Case 1: split < 1  → holdout
    # -------------------------------
    if isinstance(split, float) and 0 < split < 1:
        # train vs (val+test)
        x_train, x_rest, y_train, y_rest = train_test_split(
            x, y, train_size=split, random_state=random_state, stratify=y_labels
        )
        # val/test split
        y_rest_labels = np.argmax(y_rest, axis=1)
        x_val, x_test, y_val, y_test = train_test_split(
            x_rest, y_rest, test_size=0.5, random_state=random_state, stratify=y_rest_labels
        )
        fold_data.append(((x_train, y_train), (x_val, y_val), (x_test, y_test)))
        return fold_data

    # -------------------------------
    # Case 2: split >= 2 → K-Fold
    # -------------------------------
    if isinstance(split, int) and split >= 2:
        skf = StratifiedKFold(n_splits=split, shuffle=True, random_state=random_state)
        for train_idx, test_idx in skf.split(x, y_labels):
            x_train, x_test = x[train_idx], x[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            # 기본적으로 validation은 test와 동일하게 반환
            x_val, y_val = x_test, y_test
            fold_data.append(((x_train, y_train), (x_val, y_val), (x_test, y_test)))
        return fold_data

    # -------------------------------
    # Case 3: 잘못된 split 값
    # -------------------------------
    raise ValueError("split must be a float between 0 and 1, or an integer >= 2.")


def official_index_split(labels, val_fraction=0.10, random_state=SPLIT_RANDOM_STATE):
    """
    Stratified carve of an official train pool into (train_idx, val_idx).

    Index-level on purpose: indices are what can be hashed into a `split_id` and
    what a test can check for disjointness, without holding two copies of the
    images.  `random_state` defaults to the module constant -- pass a seed here
    and you have reintroduced the bug this function exists to fix.
    """
    labels = np.asarray(labels)
    if labels.ndim > 1:
        labels = np.argmax(labels, axis=1)
    idx = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        idx, test_size=val_fraction, random_state=random_state, stratify=labels)
    return np.sort(train_idx), np.sort(val_idx)


def split_id(*index_arrays):
    """
    Short digest of a partition, to be written into every CSV row.

    Two runs carrying the same split_id provably saw the same partition; two runs
    carrying different ones are not paired, whatever the seed column says.
    """
    h = hashlib.sha1()
    for arr in index_arrays:
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.int64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:12]


def carve_test_from_pool(labels, test_fraction, random_state=SPLIT_RANDOM_STATE):
    """
    (rest_idx, test_idx) for datasets with no usable published test split.

    Carved first, from the full pool, and with the same fixed random_state as
    everything else here -- so the locked test set is the same rows for every
    seed, every arm and every session, and `split_id` proves it.
    """
    labels = np.asarray(labels)
    if labels.ndim > 1:
        labels = np.argmax(labels, axis=1)
    idx = np.arange(len(labels))
    rest, test = train_test_split(idx, test_size=test_fraction,
                                  random_state=random_state, stratify=labels)
    return np.sort(rest), np.sort(test)


def prepare_splits(dataset, split_mode='official', val_fraction=None,
                   legacy_split=0.6, legacy_random_state=42, normalise=True,
                   include_extra=False):
    """
    ((x_tr, y_tr), (x_va, y_va), (x_te, y_te)), split_id -- the protocol entry point.

    split_mode='official' locks the publisher's test set and carves train/val out
    of the publisher's train pool with a fixed random_state, so the partition is
    identical for every seed.  split_mode='legacy' reproduces the pre-fix
    behaviour (official test merged into the pool, partition moving with
    `legacy_random_state`) and exists only for reproducing PROMPT.md section 0d.

    Imported here rather than at module scope: `data` pulls in TensorFlow, TFDS
    and scikit-image, and the index-level helpers above are used by tests that
    should not pay for that.
    """
    from .data import load_dataset, load_dataset_official

    extra = None
    if split_mode == 'official':
        (x_tv, y_tv), (x_te, y_te) = load_dataset_official(dataset)
        frac = DEFAULT_VAL_FRACTION.get(dataset, 0.10) if val_fraction is None \
            else val_fraction

        if dataset in TEST_FROM_TRAIN_POOL:
            # The published held-out set is too small to test on; keep it aside
            # as a secondary check and carve the real test set from the pool.
            extra = (x_te, y_te)
            rest_idx, test_idx = carve_test_from_pool(
                y_tv, TEST_FROM_TRAIN_POOL[dataset])
            x_te, y_te = x_tv[test_idx], y_tv[test_idx]
            x_pool, y_pool = x_tv[rest_idx], y_tv[rest_idx]
            train_rel, val_rel = official_index_split(y_pool, val_fraction=frac)
            train_idx, val_idx = rest_idx[train_rel], rest_idx[val_rel]
            sid = split_id(train_idx, val_idx, test_idx)
            x_tr, y_tr = x_pool[train_rel], y_pool[train_rel]
            x_va, y_va = x_pool[val_rel], y_pool[val_rel]
        else:
            train_idx, val_idx = official_index_split(y_tv, val_fraction=frac)
            sid = split_id(train_idx, val_idx, np.arange(len(y_te)))
            x_tr, y_tr = x_tv[train_idx], y_tv[train_idx]
            x_va, y_va = x_tv[val_idx], y_tv[val_idx]

    elif split_mode == 'legacy':
        x, y = load_dataset(dataset)
        folds = get_data_splits(x, y, split=legacy_split,
                                random_state=legacy_random_state)
        (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = folds[0]
        # No stable index set exists in this mode -- the partition depends on the
        # random_state, which is the defect.  The id records that fact instead of
        # pretending to a fixed partition.
        sid = f'legacy-rs{legacy_random_state}'

    else:
        raise ValueError(f"split_mode must be 'official' or 'legacy', got {split_mode!r}")

    if normalise:
        x_tr = x_tr.astype(np.float32) / 255.0
        x_va = x_va.astype(np.float32) / 255.0
        x_te = x_te.astype(np.float32) / 255.0
        if extra is not None:
            extra = (extra[0].astype(np.float32) / 255.0, extra[1])

    splits = ((x_tr, y_tr), (x_va, y_va), (x_te, y_te))
    return (splits, sid, extra) if include_extra else (splits, sid)
