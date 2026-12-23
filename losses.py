import numpy as np


def probabs(logits: np.ndarray) -> np.ndarray:
    l_max = np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits - l_max)
    return exp_l / np.sum(exp_l, axis=-1, keepdims=True)

def log_probabs(logits_2d: np.ndarray) -> np.ndarray:
    l_max = np.max(logits_2d, axis=-1, keepdims=True)
    exp_l = np.exp(logits_2d - l_max)
    return logits_2d - l_max - np.log(np.sum(exp_l, axis=-1, keepdims=True))

def cross_entropy_loss(logits_2d: np.ndarray, targets_1d: np.ndarray) -> float:
    valid = targets_1d >= 0
    if not np.any(valid): return 0.0
    probs = probabs(logits_2d[valid])
    targets = targets_1d[valid]
    rows = np.arange(targets.shape[0])
    return float(-np.mean(np.log(probs[rows, targets])))

def label_smoothing_loss(logits_2d: np.ndarray, targets_1d: np.ndarray, eps: float) -> float:
    valid = targets_1d >= 0
    if not np.any(valid): return 0.0
    ce = cross_entropy_loss(logits_2d, targets_1d)
    log = log_probabs(logits_2d[valid])
    return float((1.0 - eps) * ce + eps * np.mean(-np.mean(log, axis=-1)))

def z_loss(logits_2d: np.ndarray, targets_1d: np.ndarray, lambd: float) -> float:
    valid = targets_1d >= 0
    if not np.any(valid): return 0.0
    ce = cross_entropy_loss(logits_2d, targets_1d)
    l_valid = logits_2d[valid]
    max = np.max(l_valid, axis=-1, keepdims=True)
    log = max[..., 0] + np.log(np.sum(np.exp(l_valid - max), axis=-1))
    return float(ce + lambd * np.mean(log ** 2))

def focal_loss(logits_2d: np.ndarray, targets_1d: np.ndarray, gamma: float) -> float:
    valid = targets_1d >= 0
    if not np.any(valid): return 0.0
    l_valid = logits_2d[valid]
    targets = targets_1d[valid]
    rows = np.arange(targets.shape[0])
    p = probabs(l_valid)[rows, targets]
    ce = -log_probabs(l_valid)[rows, targets]
    return float(np.mean(((1.0 - p) ** gamma) * ce))

def unlikelihood_loss(logits: np.ndarray, logits_2d: np.ndarray, targets: np.ndarray, targets_1d: np.ndarray, limit: int, alpha: float = 0.5,) -> float:
    if not np.any(targets_1d >= 0): return 0.0
    ce = cross_entropy_loss(logits_2d, targets_1d)
    probs = probabs(logits.reshape(-1, logits.shape[-1])).reshape(logits.shape)

    B, T = targets.shape
    V = logits.shape[-1]
    neg_can = np.zeros((B, T, V), dtype=bool)

    for t in range(1, T):
        start = max(0, t - limit)
        context = targets[:, start:t]
        valid = context >= 0
        if np.any(valid):
            b, cols = np.where(valid)
            neg_can[b, t, context[b, cols]] = True

    ts = targets >= 0
    if np.any(ts):
        b, t = np.where(ts)
        neg_can[b, t, targets[b, t]] = False

    if not np.any(neg_can): un = 0.0
    else:
        p_neg = np.clip(probs[neg_can], 0.0, 1.0 - 1e-12)
        un = float(-np.mean(np.log1p(-p_neg)))

    return float(ce + alpha * un)

def brier_score_loss(logits_2d: np.ndarray, targets_1d: np.ndarray) -> float:
    valid = targets_1d >= 0
    if not np.any(valid): return 0.0
    probs = probabs(logits_2d[valid])
    targets = targets_1d[valid]
    target = np.eye(probs.shape[-1])[targets]
    return float(np.mean(np.sum((probs - target) ** 2, axis=-1)))