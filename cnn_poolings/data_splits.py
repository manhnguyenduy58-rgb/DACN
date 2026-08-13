from sklearn.model_selection import StratifiedKFold, train_test_split
import numpy as np


def get_data_splits(x, y, split=5, random_state=42):
    """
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
