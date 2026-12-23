"""Paired bootstrap of corpus BLEU. Resample images with all five references."""

from pathlib import Path
from nltk.translate.bleu_score import modified_precision, closest_ref_length
import json, sys, numpy as np

refs, base, pred, _ = json.loads((Path(sys.argv[1]) / "captions.json").read_text())
rng = np.random.default_rng(452)
draws = rng.integers(len(refs), size=(2000, len(refs)))


def samples(hypotheses):
    rows = []
    for r, h in zip(refs, hypotheses):
        p = [modified_precision(r, h, i) for i in range(1, 5)]
        rows.append(
            [len(h), closest_ref_length(r, len(h))]
            + [x.numerator for x in p]
            + [x.denominator for x in p]
        )
    a = np.array(rows)[draws].sum(axis=1)
    bp = np.exp(np.minimum(0, 1 - a[:, 1] / a[:, 0]))
    ratio = a[:, 2:6] / a[:, 6:]
    return np.column_stack((bp * ratio[:, 0], bp * ratio.prod(1) ** 0.25))


d = samples(pred) - samples(base)
out = {
    "paired_draws": len(draws),
    "delta_bleu1_bleu4_ci95": np.quantile(d, [0.025, 0.975], axis=0).tolist(),
}
Path("uncertainty.json").write_text(json.dumps(out, indent=2) + "\n")
print(out)
