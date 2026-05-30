from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from config_and_utils import Array, QuantConfig, mse, set_seed
from quantization import quantize_vector


@dataclass
class RealEvalResult:
    dataset: str
    model: str
    method: str
    bits: int
    accuracy: float
    nll: float
    logit_mse: float
    balanced_accuracy: float | None = None
    auroc: float | None = None



def load_breast_cancer_splits(
    seed: int = 0,
    test_size: float = 0.2,
    cal_size: float = 0.2,
) -> dict[str, Array]:
    data = load_breast_cancer()
    X = data.data.astype(np.float64)
    y = data.target.astype(np.int64)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    cal_ratio = cal_size / (1.0 - test_size)
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full,
        y_train_full,
        test_size=cal_ratio,
        random_state=seed,
        stratify=y_train_full,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_cal = scaler.transform(X_cal)
    X_test = scaler.transform(X_test)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_cal": X_cal,
        "y_cal": y_cal,
        "X_test": X_test,
        "y_test": y_test,
    }



def load_mnist_splits(
    seed: int = 0,
    subset_train: Optional[int] = 20_000,
    subset_test: Optional[int] = 5_000,
    cal_size: float = 0.2,
) -> dict[str, Array]:
    """
    Try torchvision first; fall back to OpenML if torchvision is unavailable.
    Returns flattened float64 arrays scaled to [0, 1].
    """
    try:
        import torchvision
        from torchvision import transforms

        root = Path("./data")
        ds_train = torchvision.datasets.MNIST(root=root, train=True, download=True, transform=transforms.ToTensor())
        ds_test = torchvision.datasets.MNIST(root=root, train=False, download=True, transform=transforms.ToTensor())

        X_train = ds_train.data.numpy().reshape(len(ds_train), -1).astype(np.float64) / 255.0
        y_train = ds_train.targets.numpy().astype(np.int64)
        X_test = ds_test.data.numpy().reshape(len(ds_test), -1).astype(np.float64) / 255.0
        y_test = ds_test.targets.numpy().astype(np.int64)
    except Exception:
        warnings.warn("torchvision MNIST unavailable; falling back to OpenML mnist_784")
        mnist = fetch_openml("mnist_784", version=1, as_frame=False)
        X_all = mnist.data.astype(np.float64) / 255.0
        y_all = mnist.target.astype(np.int64)
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=10_000, random_state=seed, stratify=y_all
        )

    if subset_train is not None and subset_train < len(X_train):
        rng = set_seed(seed)
        idx = rng.choice(len(X_train), size=subset_train, replace=False)
        X_train, y_train = X_train[idx], y_train[idx]

    if subset_test is not None and subset_test < len(X_test):
        rng = set_seed(seed + 1)
        idx = rng.choice(len(X_test), size=subset_test, replace=False)
        X_test, y_test = X_test[idx], y_test[idx]

    X_train_fit, X_cal, y_train_fit, y_cal = train_test_split(
        X_train, y_train, test_size=cal_size, random_state=seed, stratify=y_train
    )

    scaler = StandardScaler()
    X_train_fit = scaler.fit_transform(X_train_fit)
    X_cal = scaler.transform(X_cal)
    X_test = scaler.transform(X_test)
    return {
        "X_train": X_train_fit,
        "y_train": y_train_fit,
        "X_cal": X_cal,
        "y_cal": y_cal,
        "X_test": X_test,
        "y_test": y_test,
    }




def load_hill_valley_splits(
    seed: int = 0,
    test_size: float = 0.2,
    cal_size: float = 0.2,
) -> dict[str, Array]:
    """
    Load Hill-Valley from OpenML and split into train / calibration / test.

    Note:
    - This uses the OpenML version for minimal code change.
    - If you later want the original UCI predefined noisy / noiseless train-test pairs,
      it is better to switch to the UCI files directly.
    """
    data = fetch_openml("hill-valley", version=1, as_frame=False)
    X = data.data.astype(np.float64)

    # OpenML labels may come as strings; convert safely to int64.
    y = np.asarray(data.target)
    if y.dtype.kind in {"U", "S", "O"}:
        y = y.astype(np.int64)
    else:
        y = y.astype(np.int64)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    cal_ratio = cal_size / (1.0 - test_size)
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full,
        y_train_full,
        test_size=cal_ratio,
        random_state=seed,
        stratify=y_train_full,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_cal = scaler.transform(X_cal)
    X_test = scaler.transform(X_test)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_cal": X_cal,
        "y_cal": y_cal,
        "X_test": X_test,
        "y_test": y_test,
    }





def train_logistic_regression(X_train: Array, y_train: Array, seed: int = 0) -> LogisticRegression:
    clf = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=seed)
    clf.fit(X_train, y_train)
    return clf



def train_mlp_one_hidden_layer(
    X_train: Array,
    y_train: Array,
    hidden_units: int = 128,
    seed: int = 0,
) -> MLPClassifier:
    clf = MLPClassifier(
        hidden_layer_sizes=(hidden_units,),
        activation="relu",
        solver="adam",
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=80,
        random_state=seed,
        verbose=False,
    )
    clf.fit(X_train, y_train)
    return clf



def softmax(logits: Array) -> Array:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)



def sigmoid(z: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-z))



def logistic_forward(X: Array, W: Array, b: Array) -> Array:
    return X @ W.T + b[None, :]



def mlp_forward(X: Array, W1: Array, b1: Array, W2: Array, b2: Array) -> tuple[Array, Array]:
    A1 = np.maximum(X @ W1 + b1[None, :], 0.0)
    logits = A1 @ W2 + b2[None, :]
    return logits, A1



def quantize_logistic_model(
    clf: LogisticRegression,
    X_cal: Array,
    cfg: QuantConfig,
    method: str,
) -> tuple[Array, Array]:
    W = clf.coef_.astype(np.float64).copy()
    b = clf.intercept_.astype(np.float64).copy()
    Wq = np.zeros_like(W)
    for c in range(W.shape[0]):
        Wq[c], _, _ = quantize_vector(W[c], X_cal, method=method, cfg=cfg)
    return Wq, b



def evaluate_quantized_logistic(
    clf: LogisticRegression,
    X_cal: Array,
    X_test: Array,
    y_test: Array,
    cfg: QuantConfig,
    method: str,
    dataset_name: str,
) -> RealEvalResult:
    W = clf.coef_.astype(np.float64).copy()
    b = clf.intercept_.astype(np.float64).copy()
    fp_logits = logistic_forward(X_test, W, b)

    Wq, bq = quantize_logistic_model(clf, X_cal, cfg, method)
    q_logits = logistic_forward(X_test, Wq, bq)

    if W.shape[0] == 1:
        q_prob_pos = sigmoid(q_logits[:, 0])
        preds = (q_prob_pos >= 0.5).astype(np.int64)
        nll = float(log_loss(y_test, q_prob_pos, labels=[0, 1]))
        auroc = float(roc_auc_score(y_test, q_prob_pos))
        bal_acc = float(balanced_accuracy_score(y_test, preds))
        acc = float(accuracy_score(y_test, preds))
    else:
        q_probs = softmax(q_logits)
        preds = np.argmax(q_probs, axis=1)
        nll = float(log_loss(y_test, q_probs))
        auroc = None
        bal_acc = float(balanced_accuracy_score(y_test, preds))
        acc = float(accuracy_score(y_test, preds))

    return RealEvalResult(
        dataset=dataset_name,
        model="logistic_regression",
        method=method,
        bits=cfg.bits,
        accuracy=acc,
        nll=nll,
        logit_mse=mse(fp_logits, q_logits),
        balanced_accuracy=bal_acc,
        auroc=auroc,
    )



def quantize_mlp_one_hidden_layer(
    clf: MLPClassifier,
    X_cal: Array,
    cfg: QuantConfig,
    method: str,
) -> tuple[Array, Array, Array, Array]:
    W1 = clf.coefs_[0].astype(np.float64).copy()  # [d, h]
    W2 = clf.coefs_[1].astype(np.float64).copy()  # [h, C]
    b1 = clf.intercepts_[0].astype(np.float64).copy()
    b2 = clf.intercepts_[1].astype(np.float64).copy()

    W1q = np.zeros_like(W1)
    for j in range(W1.shape[1]):
        W1q[:, j], _, _ = quantize_vector(W1[:, j], X_cal, method=method, cfg=cfg)

    A1_cal = np.maximum(X_cal @ W1 + b1[None, :], 0.0)
    W2q = np.zeros_like(W2)
    for k in range(W2.shape[1]):
        W2q[:, k], _, _ = quantize_vector(W2[:, k], A1_cal, method=method, cfg=cfg)

    return W1q, b1, W2q, b2



def evaluate_quantized_mlp(
    clf: MLPClassifier,
    X_cal: Array,
    X_test: Array,
    y_test: Array,
    cfg: QuantConfig,
    method: str,
    dataset_name: str,
) -> RealEvalResult:
    W1 = clf.coefs_[0].astype(np.float64).copy()
    W2 = clf.coefs_[1].astype(np.float64).copy()
    b1 = clf.intercepts_[0].astype(np.float64).copy()
    b2 = clf.intercepts_[1].astype(np.float64).copy()

    fp_logits, _ = mlp_forward(X_test, W1, b1, W2, b2)
    W1q, b1q, W2q, b2q = quantize_mlp_one_hidden_layer(clf, X_cal, cfg, method)
    q_logits, _ = mlp_forward(X_test, W1q, b1q, W2q, b2q)

    q_probs = softmax(q_logits)
    preds = np.argmax(q_probs, axis=1)
    return RealEvalResult(
        dataset=dataset_name,
        model="mlp_1hidden",
        method=method,
        bits=cfg.bits,
        accuracy=float(accuracy_score(y_test, preds)),
        balanced_accuracy=float(balanced_accuracy_score(y_test, preds)),
        nll=float(log_loss(y_test, q_probs)),
        logit_mse=mse(fp_logits, q_logits),
    )



def run_breast_cancer_logistic_experiment(
    bits_list: Sequence[int] = (1, 2, 3, 4, 5),
    seed: int = 0,
) -> pd.DataFrame:
    data = load_breast_cancer_splits(seed=seed)
    clf = train_logistic_regression(data["X_train"], data["y_train"], seed=seed)
    rows = []
    for bits in bits_list:
        cfg = QuantConfig(bits=bits, seed=seed)
        for method in ("direct", "sigma_delta_1st", "optimized_g"):
            res = evaluate_quantized_logistic(
                clf=clf,
                X_cal=data["X_cal"],
                X_test=data["X_test"],
                y_test=data["y_test"],
                cfg=cfg,
                method=method,
                dataset_name="breast_cancer_wisconsin",
            )
            rows.append(asdict(res))
    return pd.DataFrame(rows)


def run_hill_valley_logistic_experiment(
    bits_list: Sequence[int] = (1, 2, 3, 4, 5),
    seed: int = 0,
) -> pd.DataFrame:
    data = load_hill_valley_splits(seed=seed)
    clf = train_logistic_regression(data["X_train"], data["y_train"], seed=seed)

    rows = []
    for bits in bits_list:
        cfg = QuantConfig(bits=bits, seed=seed)
        for method in ("direct", "sigma_delta_1st", "optimized_g"):
            res = evaluate_quantized_logistic(
                clf=clf,
                X_cal=data["X_cal"],
                X_test=data["X_test"],
                y_test=data["y_test"],
                cfg=cfg,
                method=method,
                dataset_name="hill_valley",
            )
            rows.append(asdict(res))
    return pd.DataFrame(rows)






def run_mnist_mlp_experiment(
    bits_list: Sequence[int] = (1, 2, 3, 4, 5),
    hidden_units: int = 128,
    seed: int = 0,
    subset_train: int = 20_000,
    subset_test: int = 5_000,
) -> pd.DataFrame:
    data = load_mnist_splits(
        seed=seed,
        subset_train=subset_train,
        subset_test=subset_test,
    )
    clf = train_mlp_one_hidden_layer(
        data["X_train"],
        data["y_train"],
        hidden_units=hidden_units,
        seed=seed,
    )
    rows = []
    for bits in bits_list:
        cfg = QuantConfig(bits=bits, seed=seed)
        for method in ("direct", "sigma_delta_1st", "optimized_g"):
            res = evaluate_quantized_mlp(
                clf=clf,
                X_cal=data["X_cal"],
                X_test=data["X_test"],
                y_test=data["y_test"],
                cfg=cfg,
                method=method,
                dataset_name="mnist",
            )
            rows.append(asdict(res))
    return pd.DataFrame(rows)
