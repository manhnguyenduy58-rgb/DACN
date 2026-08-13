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

def load_dataset(name):
    if name == 'mnist':
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        x_data = np.concatenate((x_train, x_test))
        x_data = np.expand_dims(x_data, axis=-1)
        y_data = np.concatenate((y_train, y_test))

    elif name == 'fashion_mnist':
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        x_data = np.concatenate((x_train, x_test))
        x_data = np.expand_dims(x_data, axis=-1)
        y_data = np.concatenate((y_train, y_test))

    elif name == 'cifar10':
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        x_data = np.concatenate((x_train, x_test))
        y_data = np.concatenate((y_train.flatten(), y_test.flatten()))

    elif name == 'cifar100':
        (x_train, y_train), (x_test, y_test) = cifar100.load_data()
        x_data = np.concatenate((x_train, x_test))
        y_data = np.concatenate((y_train.flatten(), y_test.flatten()))

    elif name == 'lfw':
        lfw = fetch_lfw_people(min_faces_per_person=25, resize=2.0, download_if_missing=True, color=True)
        x_data = lfw.images
        y_data = lfw.target

    elif name == 'stl10':
        ds_train = tfds.load('stl10', split='train', as_supervised=True)
        ds_test = tfds.load('stl10', split='test', as_supervised=True)

        # numpy로 변환 + 리스트로 수집
        x_train, y_train = [], []
        for x, y in tfds.as_numpy(ds_train):
            img = Image.fromarray(x)
            x_train.append(np.array(img))
            y_train.append(y)

        x_test, y_test = [], []
        for x, y in tfds.as_numpy(ds_test):
            img = Image.fromarray(x)
            x_test.append(np.array(img))
            y_test.append(y)

        x_data = np.concatenate([x_train, x_test])
        y_data = np.concatenate([y_train, y_test])

    elif name == 'imagenette':
        IMG_SIZE = 32
        ds_train = tfds.load('imagenette/320px', split='train', as_supervised=True)
        ds_test = tfds.load('imagenette/320px', split='validation', as_supervised=True)

        x_train, y_train = [], []
        for x, y in tfds.as_numpy(ds_train):
            img = Image.fromarray(x).resize((IMG_SIZE, IMG_SIZE))
            x_train.append(np.array(img))
            y_train.append(y)

        x_test, y_test = [], []
        for x, y in tfds.as_numpy(ds_test):
            img = Image.fromarray(x).resize((IMG_SIZE, IMG_SIZE))
            x_test.append(np.array(img))
            y_test.append(y)

        x_data = np.concatenate([x_train, x_test])
        y_data = np.concatenate([y_train, y_test])

    elif name == 'imagenet2012':
        ds_train = tfds.load('imagenet2012', split='train', as_supervised=True)
        ds_test = tfds.load('imagenet2012', split='validation', as_supervised=True)

        x_train, y_train = [], []
        for x, y in tfds.as_numpy(ds_train):
            img = Image.fromarray(x)
            x_train.append(np.array(img))
            y_train.append(y)

        x_test, y_test = [], []
        for x, y in tfds.as_numpy(ds_test):
            img = Image.fromarray(x)
            x_test.append(np.array(img))
            y_test.append(y)

        x_data = np.concatenate([x_train, x_test])
        y_data = np.concatenate([y_train, y_test])

    else:
        raise ValueError("Dataset not recognized.")

    # ✅ y_data를 항상 one-hot 인코딩
    y_data = to_categorical(y_data)

    return x_data, y_data
