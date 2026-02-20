from typing import Dict, List
import numpy as np

from ..config import TrainConfig

AA_GROUPS = {
    "hydrophobic": list("AVLIMFWY"),   # hydrophobic
    "polar":       list("STNQCH"),     # polar (uncharged)
    "positive":    list("KRH"),        # positively charged
    "negative":    list("DE"),         # negatively charged
    "other":       list("GPX"),        # special / other
}

AA2GROUP: Dict[str, str] = {}
for g, aas in AA_GROUPS.items():
    for a in aas:
        AA2GROUP[a] = g


def _random_replace_same_group(a: str, rng: np.random.Generator) -> str:
    a_up = a.upper()
    g = AA2GROUP.get(a_up)
    if g is None:
        return a
    cand = AA_GROUPS[g]
    if len(cand) <= 1:
        return a
    pool = [x for x in cand if x != a_up]
    if not pool:
        return a
    return rng.choice(pool)


def augment_sequence(seq: str, cfg: TrainConfig, rng: np.random.Generator) -> str:
    """
    Simple protein augmentation:
      - With aug_random_replace_prob, replace an amino acid by another AA from the same physicochemical group.
      - With aug_random_mask_prob, replace an amino acid with 'X'.
    """
    if cfg.aug_random_replace_prob <= 0.0 and cfg.aug_random_mask_prob <= 0.0:
        return seq
    chars = list(seq)
    p_rep = float(cfg.aug_random_replace_prob)
    p_mask = float(cfg.aug_random_mask_prob)
    for i, ch in enumerate(chars):
        r = rng.random()
        if r < p_mask:
            chars[i] = "X"
        elif r < p_mask + p_rep:
            chars[i] = _random_replace_same_group(ch, rng)
    return "".join(chars)


def augment_batch(seqs: List[str], cfg: TrainConfig, rng: np.random.Generator) -> List[str]:
    if cfg.aug_random_replace_prob <= 0.0 and cfg.aug_random_mask_prob <= 0.0:
        return seqs
    return [augment_sequence(s, cfg, rng) for s in seqs]


__all__ = ["augment_sequence", "augment_batch"]
