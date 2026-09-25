"""The two classifiers compared in the experiments: hand-picked features with logistic regression, and a small CNN.

Both see the same input, a window of the Doppler-time and range-time maps (see radar.dataset).
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


def window_features(doppler: np.ndarray, rng_map: np.ndarray, vel: np.ndarray, range_m: np.ndarray) -> np.ndarray:
    """Summary features of one window. Maps are in dB, shaped (bins, time)."""
    pd, pr = 10 ** (doppler / 10), 10 ** (rng_map / 10)
    total_t = pd.sum(axis=0)
    w = pd / total_t
    v_mean = (w * vel[:, None]).sum(axis=0)
    v_spread = np.sqrt((w * (vel[:, None] - v_mean) ** 2).sum(axis=0))
    pos_share = pd[vel > 0].sum() / pd.sum()
    cum = np.cumsum(pd.sum(axis=1)[np.argsort(np.abs(vel))]) / pd.sum()
    v95 = np.sort(np.abs(vel))[np.searchsorted(cum, 0.95)]
    wr = pr / pr.sum(axis=0)
    r_mean = (wr * range_m[:, None]).sum(axis=0)
    r_spread = np.sqrt((wr * (range_m[:, None] - r_mean) ** 2).sum(axis=0))
    t = np.arange(len(r_mean))
    total_db = 10 * np.log10(total_t)
    return np.array([
        total_db.mean(), total_db.std(), total_db.max() - total_db.min(),
        v_mean.mean(), v_mean.std(), v_spread.mean(), v95, pos_share,
        r_mean.mean(), r_mean.std(), np.polyfit(t, r_mean, 1)[0], r_spread.mean(),
    ])


def make_baseline(seed: int):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=seed))


class SmallCNN(nn.Module):
    """One small 2D conv branch per map, global pooling, then a linear classifier."""

    def __init__(self, n_classes: int, width: int = 16, dropout: float = 0.3):
        super().__init__()

        def branch():
            return nn.Sequential(
                nn.Conv2d(1, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(2 * width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )

        self.doppler, self.range = branch(), branch()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * width, n_classes))

    def forward(self, doppler, rng_map):
        return self.head(torch.cat([self.doppler(doppler), self.range(rng_map)], dim=1))


def train_cnn(doppler, rng_map, y, n_classes, seed, epochs=40, batch=64, lr=1e-3, device="cpu"):
    """Train on normalised maps shaped (n, 1, bins, time). Fixed epochs: there is too little data for a validation split."""
    torch.manual_seed(seed)
    model = SmallCNN(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    d, r, t = (torch.as_tensor(a, device=device) for a in (doppler, rng_map, y))
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(t), generator=gen).split(batch):
            idx = idx.to(device)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(d[idx], r[idx]), t[idx])
            loss.backward()
            opt.step()
    return model


def save_cnn(path, model: SmallCNN, info: dict) -> None:
    """Save weights plus what is needed to use them: normalisation, window length, classes, frame interval."""
    torch.save({"state_dict": model.state_dict(), "info": info}, path)


def load_cnn(path, device="cpu") -> tuple[SmallCNN, dict]:
    saved = torch.load(path, map_location=device)
    model = SmallCNN(len(saved["info"]["classes"])).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved["info"]


@torch.no_grad()
def predict_cnn(model, doppler, rng_map, device="cpu") -> np.ndarray:
    model.eval()
    logits = model(torch.as_tensor(doppler, device=device), torch.as_tensor(rng_map, device=device))
    return torch.softmax(logits, dim=1).cpu().numpy()
