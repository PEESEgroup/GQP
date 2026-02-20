import os
from typing import List, Optional

import numpy as np

from ..deps import HAVE_MPL, plt


def plot_feature_importance(net, out_dir: str, feature_names: Optional[List[str]] = None):
    if not HAVE_MPL or plt is None:
        print("[viz] matplotlib not available; skip feature importance.")
        return
    os.makedirs(out_dir, exist_ok=True)
    fi = net.attribute_feature_scores()
    if fi is None:
        print("[viz] attribute scores unavailable.")
        return
    fig = plt.figure()
    idx = np.argsort(-fi)
    topk = min(50, len(fi))
    idx = idx[:topk]
    labels = [
        (feature_names[i] if feature_names and i < len(feature_names) else f"f{i}")
        for i in idx
    ]
    plt.bar(range(len(idx)), fi[idx])
    plt.xticks(range(len(idx)), labels, rotation=45, ha='right', fontsize=8)
    plt.title("CLS feature importance (top dims)")
    plt.tight_layout()
    p = os.path.join(out_dir, "feature_importance.png")
    plt.savefig(p, dpi=200)
    plt.close(fig)
    print(f"[viz] feature importance -> {p}")


__all__ = ["plot_feature_importance"]
