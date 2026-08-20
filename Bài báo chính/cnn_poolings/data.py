"""
Dataset loading, with the official train/test boundary kept intact.

Two entry points, and the difference between them is the whole point of this
module:

  `load_dataset(name)`          LEGACY.  Concatenates the official train and test
                                splits into one block, which a downstream
                                `train_test_split` then re-partitions.  Every
                                number produced before 2026-08-18 came from this
                                path.  It leaks the official test set into
                                train/val -- see PROMPT.md section 1b -- so it is
                                kept only to reproduce those old numbers, never to
                                produce new ones.

  `load_dataset_official(name)` The protocol.  Returns the official train pool and
                                the official test set separately, so the test set
                                can be locked away and opened exactly once
                                (PROMPT.md section 5c).

The leak is not academic.  With the legacy path the "test" set for CIFAR-10 was
12,000 images drawn from a 60,000-image pool, roughly 2,000 of which the network
had trained on; it is neither the standard CIFAR-10 test set nor comparable with
any published number.  Worse for the statistics: `random_state=seed` in the old
runner made the split move with the seed, so paired differences across seeds
shared training images with each other's test images and the paired t-test's iid
assumption failed in the direction that narrows confidence intervals.
"""
import os
import urllib.request
import tarfile
import numpy as np
import scipy.io
import tensorflow_datasets as tfds
from tensorflow.keras.datasets import mnist, fashion_mnist, cifar10, cifar100
from sklearn.datasets import fetch_lfw_people
from tensorflow.keras.utils import to_categorical
from PIL import Image, ImageFile

# Datasets that ship a train/test boundary defined by whoever published them.
# Anything not listed here has no official test set, so 'official' split mode is
# refused for it rather than silently inventing a boundary.
OFFICIAL_SPLIT_DATASETS = ('mnist', 'fashion_mnist', 'cifar10', 'cifar100',
                           'stl10', 'imagenette')

IMAGENETTE_IMG_SIZE = 32


def download_and_extract(url, dest_dir, filename):
    os.makedirs(dest_dir, exist_ok=True)
    tar_path = os.path.join(dest_dir, filename)

    if not os.path.exists(tar_path):
        print(f"📥 Downloading {filename}...")
        urllib.request.urlretrieve(url, tar_path)
    else:
        print(f"✅ {filename} already downloaded.")

    print(f"📂 Extracting {filename}...")
    with tarfile.open(tar_path) as tar:
        tar.extractall(path=dest_dir)
    print(f"✔️ Extracted to {dest_dir}\n")


def _tfds_to_numpy(split, name='imagenette/320px', img_size=None):
    ds = tfds.load(name, split=split, as_supervised=True)
    xs, ys = [], []
    for x, y in tfds.as_numpy(ds):
        img = Image.fromarray(x)
        if img_size is not None:
            img = img.resize((img_size, img_size))
        xs.append(np.array(img))
        ys.append(y)
    return np.asarray(xs), np.asarray(ys)


def load_raw_splits(name):
    """
    The dataset as its publisher split it: ((x_train, y_train), (x_test, y_test)).

    Labels are integers here, not one-hot -- one-hot encoding happens once, at the
    end of the public loaders, so that both splits get the same class count even
    when a rare class is missing from one of them.
    """
    if name == 'mnist':
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        x_train = np.expand_dims(x_train, axis=-1)
        x_test = np.expand_dims(x_test, axis=-1)

    elif name == 'fashion_mnist':
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        x_train = np.expand_dims(x_train, axis=-1)
        x_test = np.expand_dims(x_test, axis=-1)

    elif name == 'cifar10':
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        y_train, y_test = y_train.flatten(), y_test.flatten()

    elif name == 'cifar100':
        (x_train, y_train), (x_test, y_test) = cifar100.load_data()
        y_train, y_test = y_train.flatten(), y_test.flatten()

    elif name == 'stl10':
        x_train, y_train = _tfds_to_numpy('train', name='stl10')
        x_test, y_test = _tfds_to_numpy('test', name='stl10')

    elif name == 'imagenette':
        # imagenette has no test split on TFDS; 'validation' (3,925 images) is the
        # held-out set the dataset ships, so that is what gets locked.
        x_train, y_train = _tfds_to_numpy('train', img_size=IMAGENETTE_IMG_SIZE)
        x_test, y_test = _tfds_to_numpy('validation', img_size=IMAGENETTE_IMG_SIZE)

    else:
        raise ValueError(f"Dataset {name!r} has no official train/test split "
                         f"(available: {', '.join(OFFICIAL_SPLIT_DATASETS)})")

    return (x_train, np.asarray(y_train).flatten()), (x_test, np.asarray(y_test).flatten())


def load_dataset_official(name):
    """
    ((x_trainval, y_trainval), (x_test, y_test)) with the official boundary kept.

    `x_test` is the publisher's test set and nothing else; it never enters the
    pool that `data_splits.official_index_split` carves train and validation out
    of.  This is the loader every new experiment uses.
    """
    (x_tr, y_tr), (x_te, y_te) = load_raw_splits(name)
    num_classes = int(max(y_tr.max(), y_te.max())) + 1
    return ((x_tr, to_categorical(y_tr, num_classes)),
            (x_te, to_categorical(y_te, num_classes)))


def load_dataset(name):
    """
    LEGACY: official train and test concatenated into one block.

    Retained only to reproduce results recorded before the split fix (PROMPT.md
    section 0d).  Do not use it for new measurements: the caller cannot tell which
    rows were the official test set, so it cannot keep them out of training.
    """
    if name == 'lfw':
        lfw = fetch_lfw_people(min_faces_per_person=25, resize=2.0,
                               download_if_missing=True, color=True)
        return lfw.images, to_categorical(lfw.target)

    (x_train, y_train), (x_test, y_test) = load_raw_splits(name)
    x_data = np.concatenate((x_train, x_test))
    y_data = np.concatenate((y_train, y_test))
    return x_data, to_categorical(y_data)
