"""Optional PyTorch probabilistic ML-FAR model with a diagonal Gaussian head."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from functional_mlfar.models.base import ScoreForecaster

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only when the extra is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


EncoderType = Literal["mlp", "gru", "lstm"]


if nn is not None:

    class _GaussianNetwork(nn.Module):
        def __init__(
            self,
            *,
            n_components: int,
            lag: int,
            encoder: EncoderType,
            hidden_size: int,
            num_layers: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.encoder = encoder
            if encoder == "mlp":
                self.encoder_module = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(lag * n_components, hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    *[
                        layer
                        for _ in range(max(0, num_layers - 1))
                        for layer in (
                            nn.Linear(hidden_size, hidden_size),
                            nn.ReLU(),
                            nn.Dropout(dropout),
                        )
                    ],
                )
            else:
                recurrent = nn.GRU if encoder == "gru" else nn.LSTM
                self.encoder_module = recurrent(
                    n_components,
                    hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0.0,
                )
            self.head = nn.Linear(hidden_size, 2 * n_components)

        def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if self.encoder == "mlp":
                hidden = self.encoder_module(inputs)
            else:
                outputs, _ = self.encoder_module(inputs)
                hidden = outputs[:, -1]
            parameters = self.head(hidden)
            mean, log_std = parameters.chunk(2, dim=-1)
            log_std = log_std.clamp(min=-8.0, max=5.0)
            return mean, log_std


class NeuralScoreForecaster(ScoreForecaster):
    """Nonlinear score forecaster with an optional GRU, LSTM or MLP encoder."""

    def __init__(
        self,
        *,
        name: str = "prob_mlp",
        encoder: EncoderType = "mlp",
        lag: int = 7,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        epochs: int = 100,
        patience: int = 15,
        val_fraction: float = 0.2,
        hybrid_mse_weight: float = 0.05,
        seed: int = 42,
        device: str | None = None,
    ):
        if torch is None or nn is None:
            raise ImportError("PyTorch is required for NeuralScoreForecaster")
        if encoder not in {"mlp", "gru", "lstm"}:
            raise ValueError("encoder must be 'mlp', 'gru' or 'lstm'")
        if lag < 1 or hidden_size < 1 or num_layers < 1 or epochs < 1:
            raise ValueError("lag, hidden_size, num_layers and epochs must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not 0 <= val_fraction < 1:
            raise ValueError("val_fraction must be in [0, 1)")
        self.name = name
        self.encoder = encoder
        self.lag = int(lag)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.val_fraction = float(val_fraction)
        self.hybrid_mse_weight = float(hybrid_mse_weight)
        self.seed = int(seed)
        self.requested_device = device
        self.model_: _GaussianNetwork | None = None
        self.mean_: NDArray[np.floating] | None = None
        self.scale_: NDArray[np.floating] | None = None
        self.n_components_: int | None = None
        self.device_: torch.device | None = None
        self.best_epoch_: int | None = None
        self.training_history_: list[dict[str, float]] = []

    def _make_windows(
        self,
        scores: NDArray[np.floating],
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        inputs = np.stack(
            [scores[end - self.lag : end] for end in range(self.lag, len(scores))],
            axis=0,
        )
        targets = scores[self.lag :]
        return inputs, targets

    def _resolve_device(self) -> torch.device:
        if self.requested_device is not None:
            return torch.device(self.requested_device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def fit(
        self,
        scores: NDArray[np.floating],
        validation_scores: NDArray[np.floating] | None = None,
    ) -> NeuralScoreForecaster:
        data = np.asarray(scores, dtype=float)
        if data.ndim != 2 or len(data) <= self.lag:
            raise ValueError("neural model needs more scores than the configured lag")

        torch.manual_seed(self.seed)
        self.device_ = self._resolve_device()
        self.n_components_ = int(data.shape[1])
        self.mean_ = data.mean(axis=0)
        scale = data.std(axis=0, ddof=0)
        self.scale_ = np.where(scale > np.finfo(float).eps, scale, 1.0)
        normalized = (data - self.mean_) / self.scale_
        inputs, targets = self._make_windows(normalized)

        if validation_scores is not None and len(validation_scores) >= self.lag + 1:
            all_scores = np.vstack([data[-self.lag :], validation_scores])
            val_normalized = (all_scores - self.mean_) / self.scale_
            val_inputs, val_targets = self._make_windows(val_normalized)
            train_inputs, train_targets = inputs, targets
        else:
            val_size = int(round(len(inputs) * self.val_fraction))
            if self.val_fraction > 0 and val_size >= 1 and len(inputs) - val_size >= 2:
                train_inputs, train_targets = inputs[:-val_size], targets[:-val_size]
                val_inputs, val_targets = inputs[-val_size:], targets[-val_size:]
            else:
                train_inputs, train_targets = inputs, targets
                val_inputs = val_targets = None

        self.model_ = _GaussianNetwork(
            n_components=self.n_components_,
            lag=self.lag,
            encoder=self.encoder,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device_)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        train_x = torch.as_tensor(train_inputs, dtype=torch.float32, device=self.device_)
        train_y = torch.as_tensor(train_targets, dtype=torch.float32, device=self.device_)
        val_x = (
            torch.as_tensor(val_inputs, dtype=torch.float32, device=self.device_)
            if val_inputs is not None
            else None
        )
        val_y = (
            torch.as_tensor(val_targets, dtype=torch.float32, device=self.device_)
            if val_targets is not None
            else None
        )

        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        self.training_history_ = []

        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            permutation = torch.randperm(len(train_x), generator=generator).to(self.device_)
            train_losses = []
            for start in range(0, len(train_x), self.batch_size):
                batch = permutation[start : start + self.batch_size]
                optimizer.zero_grad(set_to_none=True)
                mean, log_std = self.model_(train_x[batch])
                loss = self._loss(mean, log_std, train_y[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            train_loss = float(np.mean(train_losses))
            if val_x is not None and val_y is not None:
                self.model_.eval()
                with torch.no_grad():
                    mean, log_std = self.model_(val_x)
                    val_loss = float(self._loss(mean, log_std, val_y).detach().cpu())
                monitored = val_loss
            else:
                val_loss = train_loss
                monitored = train_loss
            self.training_history_.append(
                {"epoch": float(epoch), "train_loss": train_loss, "validation_loss": val_loss}
            )
            if monitored < best_loss - 1e-6:
                best_loss = monitored
                self.best_epoch_ = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model_.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def _loss(
        self,
        mean: torch.Tensor,
        log_std: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        sigma = torch.exp(log_std) + 1e-6
        nll = 0.5 * (np.log(2.0 * np.pi) + 2.0 * log_std + ((target - mean) / sigma) ** 2).mean()
        mse = torch.mean((target - mean) ** 2)
        return nll + self.hybrid_mse_weight * mse

    def _normalized_history(self, history: NDArray[np.floating]) -> NDArray[np.floating]:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before prediction")
        data = np.asarray(history, dtype=float)
        if len(data) < self.lag:
            raise ValueError("history is shorter than the configured lag")
        return (data - self.mean_) / self.scale_

    def _predict_normalized(
        self,
        history: NDArray[np.floating],
        *,
        horizon: int,
        n_samples: int | None,
        rng: np.random.Generator | None,
    ) -> NDArray[np.floating]:
        if self.model_ is None or self.n_components_ is None or self.device_ is None:
            raise RuntimeError("fit must be called before prediction")
        self.model_.eval()
        normalized_history = self._normalized_history(history)
        if n_samples is None:
            histories = normalized_history[None, :, :].copy()
        else:
            if rng is None:
                raise ValueError("rng is required when n_samples is provided")
            histories = np.repeat(normalized_history[None, :, :], n_samples, axis=0)
        output = np.empty((histories.shape[0], horizon, self.n_components_), dtype=float)
        for step in range(horizon):
            window = torch.as_tensor(
                histories[:, -self.lag :, :],
                dtype=torch.float32,
                device=self.device_,
            )
            with torch.no_grad():
                mean, log_std = self.model_(window)
            mean_np = mean.detach().cpu().numpy()
            if n_samples is None:
                next_values = mean_np
            else:
                sigma_np = np.exp(log_std.detach().cpu().numpy())
                next_values = mean_np + sigma_np * rng.normal(size=mean_np.shape)
            output[:, step] = next_values
            histories = np.concatenate([histories, next_values[:, None, :]], axis=1)
        raw = output * self.scale_[None, None, :] + self.mean_[None, None, :]
        return raw

    def predict(self, history: NDArray[np.floating], *, horizon: int) -> NDArray[np.floating]:
        result = self._predict_normalized(history, horizon=horizon, n_samples=None, rng=None)
        return result[0]

    def predict_samples(
        self,
        history: NDArray[np.floating],
        *,
        horizon: int,
        n_samples: int,
        rng: np.random.Generator,
    ) -> NDArray[np.floating]:
        return self._predict_normalized(history, horizon=horizon, n_samples=n_samples, rng=rng)
