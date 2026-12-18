import pytest
from training.sit_transfer import align


def test_ambiguous_rssi_and_skipped_points():
    assert align([-45,-45,-70],[-45,-45,-45,-70])=={3:-70}
    assert align([-40,-70],[-50,-40,-60,-70])=={1:-40,3:-70}
    assert align([-45,-45],[-45,-45])=={0:-45,1:-45}


def test_inconsistent_order():
    with pytest.raises(ValueError):
        align([-70,-40],[-40,-70])
