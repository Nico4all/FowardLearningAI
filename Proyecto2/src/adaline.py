import torch
from dataclasses import dataclass

@dataclass
class AdalineConfig:
    lr: float = 0.1
    epochs: int = 50
    device: str = "cpu"

class Adaline:
    """Adaline con salida lineal y entrenamiento por gradiente descendente (batch).
    Minimiza MSE: (1/N) * sum((y - d)^2).
    """
    def __init__(self, n_features: int, config: AdalineConfig):
        self.cfg = config
        self.device = torch.device(config.device)
        # pesos y bias como parámetros entrenables
        self.w = torch.zeros(n_features, device=self.device, dtype=torch.float32, requires_grad=True)
        self.b = torch.zeros(1, device=self.device, dtype=torch.float32, requires_grad=True)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        return X @ self.w + self.b

    def fit(self, X: torch.Tensor, d: torch.Tensor):
        X = X.to(self.device).float()
        d = d.to(self.device).float().view(-1)

        losses = []
        for _ in range(self.cfg.epochs):
            y = self.predict(X).view(-1)
            loss = torch.mean((y - d) ** 2)

            loss.backward()

            with torch.no_grad():
                self.w -= self.cfg.lr * self.w.grad
                self.b -= self.cfg.lr * self.b.grad
                self.w.grad.zero_()
                self.b.grad.zero_()

            losses.append(loss.item())
        return losses
