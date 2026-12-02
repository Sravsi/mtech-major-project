"""Classification metrics: accuracy, precision, recall, F1, ROC-AUC, specificity."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


@torch.no_grad()
def predict(model, loader, device, use_amp: bool = False):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
        ps.append(torch.softmax(logits.float(), dim=1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    k = probs.shape[1]
    y_pred = probs.argmax(1)
    binary = k == 2
    avg = "binary" if binary else "macro"
    m = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
    }
    try:
        m["roc_auc"] = (roc_auc_score(y_true, probs[:, 1]) if binary
                        else roc_auc_score(y_true, probs, multi_class="ovr", average="macro",
                                           labels=list(range(k))))
    except ValueError:
        m["roc_auc"] = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(k)))
    m["confusion_matrix"] = cm.tolist()
    if binary:
        tn, fp, fn, tp = cm.ravel()
        m["sensitivity"] = tp / max(tp + fn, 1)
        m["specificity"] = tn / max(tn + fp, 1)
    return {key: (float(v) if isinstance(v, (np.floating, float)) else v) for key, v in m.items()}
