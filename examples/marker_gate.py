"""Illustrate the marker gate with synthetic data. Run from the repository root."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from privacy_reconstruction.models.restoration import FixedMarkerAuthorizationGate


def main():
    # Use ten toy bits to illustrate the decision boundary at 90% agreement.
    marker = torch.tensor([1, 0] * 5, dtype=torch.float32)
    queries = marker.repeat(3, 1)
    queries[1, 0] = 0
    queries[2, :2] = 1 - queries[2, :2]
    gate = FixedMarkerAuthorizationGate(marker, minimum_bit_accuracy=0.90)
    accepted, agreement = gate.authorize(queries)
    assert accepted.tolist() == [True, True, False]
    for score, allowed in zip(agreement, accepted):
        print(f"{score.item():.0%} bit agreement -> {'accept' if allowed else 'reject'}")


if __name__ == "__main__":
    main()
