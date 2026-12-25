import numpy as np
import torch

from qcnnspec.surrogates.pauli_surrogate import LowOrderFourierModel


def order_features(x: np.ndarray, w: int, chunk: int = 512) -> np.ndarray:
    x = np.asarray(x)
    n = x.shape[1]
    lom = LowOrderFourierModel(n, max_order=w)
    out = np.empty((x.shape[0], lom.n_features + 1), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, x.shape[0], chunk):
            xb = torch.as_tensor(np.asarray(x[i : i + chunk], dtype=np.float64))
            out[i : i + chunk, :-1] = lom.features(xb).numpy()
    out[:, -1] = 1.0
    return out


class RidgePath:
    def __init__(self, F: np.ndarray, y: np.ndarray):
        F = np.asarray(F, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.B, self.P = F.shape
        self.primal = self.P <= self.B
        if self.primal:
            s, V = np.linalg.eigh(F.T @ F)
            self.basis = V
            self.proj = V.T @ (F.T @ y)
        else:
            s, U = np.linalg.eigh(F @ F.T)
            self.basis = U
            self.proj = U.T @ y
            self.F = F
        self.s = np.clip(s, 0.0, None)

    def _coef(self, lams: np.ndarray) -> np.ndarray:
        lams = np.atleast_1d(np.asarray(lams, dtype=np.float64))
        return self.proj[:, None] / (self.s[:, None] + lams[None, :])

    def predict(self, Fe: np.ndarray, lams) -> np.ndarray:
        Fe = np.asarray(Fe, dtype=np.float64)
        G = Fe @ self.basis if self.primal else (Fe @ self.F.T) @ self.basis
        return G @ self._coef(lams)

    def weights(self, lam: float) -> np.ndarray:
        c = self.basis @ self._coef([lam])[:, 0]
        return c if self.primal else self.F.T @ c
