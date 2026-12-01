"""Nearest fixed-centroid assignment for two-dimensional teaching points."""

from collections.abc import Sequence
from numbers import Real

from preprocessing import _numeric_pair


def assign_nearest_centroid(
    points: Sequence[Sequence[Real]],
    centroids: Sequence[Sequence[Real]],
) -> tuple[int, ...]:
    if not centroids:
        raise ValueError("at least one centroid is required")
    checked_centroids = tuple(_numeric_pair(centroid) for centroid in centroids)
    assignments = []
    for point in points:
        x1, x2 = _numeric_pair(point)
        distances = tuple(
            (x1 - center_x) ** 2 + (x2 - center_y) ** 2
            for center_x, center_y in checked_centroids
        )
        assignments.append(min(range(len(distances)), key=distances.__getitem__))
    return tuple(assignments)
