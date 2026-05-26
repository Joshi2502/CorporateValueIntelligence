import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

SIGNAL_COLS = [
    "ebitda_margin",
    "net_income_margin",
    "return_on_assets",
    "return_on_equity",
    "debt_to_equity",
    "capex_ratio",
    "cash_conversion_ratio",
]


class SignalScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _synthetic_features(n=500, seed=42):
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(0.05, 0.35, n),   # ebitda_margin
        rng.uniform(0.02, 0.25, n),   # net_income_margin
        rng.uniform(0.01, 0.15, n),   # return_on_assets
        rng.uniform(0.05, 0.30, n),   # return_on_equity
        rng.uniform(0.2, 3.0, n),     # debt_to_equity
        rng.uniform(0.02, 0.15, n),   # capex_ratio
        rng.uniform(0.1, 0.9, n),     # cash_conversion_ratio
    ]).astype(np.float32)


def _expert_score(X_norm: np.ndarray) -> np.ndarray:
    return (
        X_norm[:, 0] * 0.18
        + X_norm[:, 1] * 0.18
        + X_norm[:, 2] * 0.16
        + X_norm[:, 3] * 0.16
        + (1 - X_norm[:, 4]) * 0.14
        + (1 - X_norm[:, 5]) * 0.10
        + X_norm[:, 6] * 0.08
    ).astype(np.float32)


def train_and_score(df) -> np.ndarray:
    X_synth = _synthetic_features()
    scaler = MinMaxScaler()
    X_synth_norm = scaler.fit_transform(X_synth).astype(np.float32)
    y_synth = _expert_score(X_synth_norm)

    model = SignalScorer()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    X_t = torch.from_numpy(X_synth_norm)
    y_t = torch.from_numpy(y_synth)

    model.train()
    for _ in range(150):
        optimizer.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    X_real = df[SIGNAL_COLS].values.astype(np.float32)
    X_real_norm = scaler.transform(X_real).astype(np.float32)
    with torch.no_grad():
        scores = model(torch.from_numpy(X_real_norm)).numpy()
    return scores
