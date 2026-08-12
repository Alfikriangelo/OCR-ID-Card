"""Unit tests for C++ bridge and candidate geometry scoring."""

import numpy as np
from app.pipeline.cpp_bridge import cpp_bridge


def test_cpp_bridge_candidate_score():
    """Verify C++ bridge returns valid score between 0.0 and 1.0 for candidate quad."""
    corners = np.array([[100, 100], [500, 100], [500, 300], [100, 300]], dtype="float32")
    score = cpp_bridge.score_candidate(
        corners,
        contour_area=80000.0,
        img_width=1000.0,
        img_height=800.0,
        ideal_aspect_ratio=1.6,
    )
    assert 0.0 <= score <= 1.0
    assert score > 0.4  # Rectangle with aspect 2.0 and high orthogonality should score high
