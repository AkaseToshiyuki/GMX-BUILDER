"""All candidate scores must agree with an unrestricted nearest-neighbour search."""

import numpy as np
import pytest
from scipy import spatial

from gmxbuilder.geometry.relax import relax_interleaflet_clashes_xy


@pytest.mark.parametrize("workers", [1, 2, 4])
@pytest.mark.parametrize("box", [None, 3.0])
@pytest.mark.parametrize("size", [1, 100, 101, 202])
def test_every_shift_matches_full_query(monkeypatch, workers, box, size):
    rng = np.random.default_rng(911)
    lower = rng.uniform(0, 3, size=(size, 3))
    # Align at the first grid point. Its very small bound will miss enough
    # neighbours at the next point to exercise the full-query fallback.
    upper = lower + [-0.201, -0.20, 0.0]
    obstacles = np.array([[-0.03, 2.95, -4.0], [2.98, 0.04, 4.0]])
    tree_class = spatial.cKDTree
    percentile = np.percentile

    def evaluate(force_full):
        scores = []
        queries = []

        class RecordingTree(tree_class):
            def query(self, points, **kwargs):
                assert kwargs["workers"] == workers
                bound = kwargs.get("distance_upper_bound")
                if force_full:
                    kwargs.pop("distance_upper_bound", None)
                distances, indices = super().query(points, **kwargs)
                queries.append((bound, np.count_nonzero(np.isfinite(distances))))
                return distances, indices

        def record(distances, ranks):
            values = percentile(distances, ranks)
            scores.append(values)
            return values

        with monkeypatch.context() as patch:
            patch.setattr(spatial, "cKDTree", RecordingTree)
            patch.setattr(np, "percentile", record)
            out = relax_interleaflet_clashes_xy(
                upper.copy(),
                lower.copy(),
                [size],
                [size],
                obstacles=obstacles,
                workers=workers,
                box_xy=box,
                n_iterations=25,
            )
        return np.stack(scores), out, queries

    expected_scores, expected_coords, _ = evaluate(force_full=True)
    scores, coords, queries = evaluate(force_full=False)
    assert scores.shape == (25, 3)
    np.testing.assert_array_equal(scores, expected_scores)
    np.testing.assert_array_equal(coords[0], upper)
    np.testing.assert_array_equal(coords[1], expected_coords[1])
    np.testing.assert_array_equal(coords[1][:, 2], lower[:, 2])
    assert len(queries) > len(scores)  # At least one candidate needed a second query.
    if size >= 100:
        assert any(bound is not None and 3 < count < size for bound, count in queries)
