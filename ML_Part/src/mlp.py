"""Residual MLP classifier for plot-level blast severity from vegetation indices.

The MLP/ANN reported in the manuscript was trained in a notebook whose code was not part of
this repository, so it could not be re-run. This module is a re-implementation written for the
revision of the manuscript, and it produces every MLP/ANN result in the revised version.

What the manuscript specifies
-----------------------------
PyTorch; random oversampling of the training data only; min-max scaling; six fully connected
layers with residual connections, batch normalization, ReLU and dropout p = 0.5; Adam; batch
size 128; up to 3000 epochs.

What the manuscript leaves open (assumptions made here)
-------------------------------------------------------
Hidden width 128; learning rate 1e-3; cross-entropy loss; early stopping with patience 30 on the
validation loss, restoring the best weights; seed 42; CUDA when available, otherwise CPU.

Leakage
-------
The scaler and the oversampler are fitted on the training part of the fold only, and the
validation set is taken from the training data, never from the test set. The test set is only
ever transformed, never fitted on.

Reproducibility
---------------
Seeds are fixed for PyTorch, NumPy and the oversampler, but training is not bit-reproducible
across execution devices: re-training on a different device changes a small fraction of the
predictions and moves the macro-average F1-score by up to 0.03. The gradient-boosting models in
this repository do reproduce exactly. `info["device"]` records which device was used.

Usage
-----
    from mlp import fit_predict_mlp

    proba, info = fit_predict_mlp(x_train, y_train, x_test, n_classes, val_mask)
    y_pred = proba.argmax(axis=1)

`val_mask` is a boolean array over the rows of `x_train` marking the internal validation split.
Pass an all-False mask to let the function hold out 10% of the training rows instead.
"""

import copy

import numpy as np
import torch
from imblearn.over_sampling import RandomOverSampler
from sklearn.preprocessing import MinMaxScaler
from torch import nn

SEED = 42
HIDDEN = 128
N_RESIDUAL = 4  # input + 4 residual blocks + output = 6 linear layers
DROPOUT = 0.5
BATCH_SIZE = 128
MAX_EPOCHS = 3000
PATIENCE = 30
LR = 1e-3


class ResidualBlock(nn.Module):
    """Fully connected block with a residual connection, batch norm, ReLU and dropout."""

    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)
        self.bn = nn.BatchNorm1d(width)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        return x + self.drop(torch.relu(self.bn(self.fc(x))))


class ResidualMLP(nn.Module):
    """Six fully connected layers: input block, four residual blocks and the output layer."""

    def __init__(self, n_in, n_classes):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(n_in, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT)
        )
        self.blocks = nn.Sequential(*[ResidualBlock(HIDDEN) for _ in range(N_RESIDUAL)])
        self.out = nn.Linear(HIDDEN, n_classes)

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


def fit_predict_mlp(
    x_train,
    y_train,
    x_test,
    n_classes,
    val_mask,
    max_epochs=MAX_EPOCHS,
    patience=PATIENCE,
    on_epoch=None,
):
    """Train the MLP on `x_train` and return class probabilities for `x_test`.

    Parameters
    ----------
    x_train, x_test : numpy arrays of shape (n_samples, n_features)
        The eight plot-level vegetation indices.
    y_train : numpy array of integer class labels (0/1 for the binary task, 0/1/2 for ternary).
    n_classes : 2 or 3.
    val_mask : boolean array over the rows of `x_train` marking the internal validation split.
    max_epochs, patience : early-stopping budget.
    on_epoch : optional callable (epoch, training loss, validation loss) called after every
        epoch. Useful to follow a long run; it does not affect training.

    Returns
    -------
    proba : numpy array of shape (len(x_test), n_classes).
    info : dict with the sizes used, the learning curve and the early-stopping outcome.
    """
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(SEED)

    fit_x, fit_y = x_train[~val_mask], y_train[~val_mask]
    val_x, val_y = x_train[val_mask], y_train[val_mask]
    if len(val_x) == 0:  # no validation split given: hold out 10% of the training rows
        hold = rng.random(len(fit_x)) < 0.1
        fit_x, fit_y, val_x, val_y = fit_x[~hold], fit_y[~hold], fit_x[hold], fit_y[hold]

    scaler = MinMaxScaler().fit(fit_x)
    ros = RandomOverSampler(random_state=SEED)
    res_x, res_y = ros.fit_resample(scaler.transform(fit_x), fit_y)

    model = ResidualMLP(x_train.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.tensor(res_x, dtype=torch.float32, device=device)
    yt = torch.tensor(res_y, dtype=torch.long, device=device)
    xv = torch.tensor(scaler.transform(val_x), dtype=torch.float32, device=device)
    yv = torch.tensor(val_y, dtype=torch.long, device=device)

    best_loss, best_state, best_epoch, waited = float("inf"), None, 0, 0
    epoch = 0
    curve = []  # (epoch, training loss, validation loss); the source of Figure 6
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        total, batches = 0.0, 0
        for start in range(0, len(xt), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            if len(idx) < 2:  # BatchNorm needs at least two rows
                continue
            opt.zero_grad()
            batch_loss = loss_fn(model(xt[idx]), yt[idx])
            batch_loss.backward()
            opt.step()
            total += float(batch_loss.detach())
            batches += 1
        train_loss = total / batches if batches else float("nan")

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xv), yv))
        curve.append((epoch, train_loss, val_loss))
        if on_epoch is not None:
            on_epoch(epoch, train_loss, val_loss)

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            waited = 0
        else:
            waited += 1
            if waited >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        xs = torch.tensor(scaler.transform(x_test), dtype=torch.float32, device=device)
        proba = torch.softmax(model(xs), dim=1).cpu().numpy()

    info = {
        "n_train_in": len(fit_x),
        "n_after_resample": len(res_x),
        "n_test": len(x_test),
        "resampled_index_max": int(ros.sample_indices_.max()),
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_val_loss": round(best_loss, 4),
        "device": device.type,
        "loss_curve": curve,
    }
    return proba, info
