"""Temperature scaling on the validation set: one scalar T per class, logits / T.
Reduces over-confident wrong predictions (our practical defence against 'hallucinated' certainty)."""
import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature(logits, y, m, iters=300):
    T = []
    z_all, y_all, m_all = map(lambda a: torch.as_tensor(a, dtype=torch.float32), (logits, y, m))
    for k in range(z_all.shape[1]):
        s = m_all[:, k] == 1
        z, t = z_all[s, k], y_all[s, k]
        logT = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=iters)

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(z / logT.exp(), t)
            loss.backward()
            return loss
        opt.step(closure)
        t_k = float(logT.detach().exp().clamp(0.3, 5.0))
        if not np.isfinite(t_k):
            # LBFGS diverged (degenerate validation data): bounded grid search over the same [0.3, 5] range
            grid = np.exp(np.linspace(np.log(0.3), np.log(5.0), 400))
            with torch.no_grad():
                nll = [float(F.binary_cross_entropy_with_logits(z / g, t)) for g in grid]
            t_k = float(grid[int(np.nanargmin(nll))]) if np.isfinite(nll).any() else 1.0
            print(f"[calibrate] class {k}: LBFGS diverged, grid-search T = {t_k:.3f}")
        T.append(t_k)
    return np.array(T)
