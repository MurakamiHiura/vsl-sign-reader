import numpy as np
import pytest

from vsl.landmarks import (
    FEATURE_DIM,
    NUM_LANDMARKS,
    augment_landmarks,
    normalize_landmarks,
    raw_landmarks_vector,
    square_pad_crop,
    strip_source_id,
)


def test_constants_match_mediapipe_hand_shape():
    assert NUM_LANDMARKS == 21
    assert FEATURE_DIM == 63


def test_normalize_is_translation_and_scale_invariant():
    pts = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.01
    shifted_scaled = (pts + np.array([5.0, -3.0, 2.0], dtype=np.float32)) * 4.5
    v1 = normalize_landmarks(pts)
    v2 = normalize_landmarks(shifted_scaled)
    assert v1.shape == (FEATURE_DIM,)
    assert v1.dtype == np.float32
    np.testing.assert_allclose(v1[:3], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(v1, v2, atol=1e-5)


def test_normalize_accepts_python_sequence():
    pts = [[float(i * 3 + j) * 0.01 for j in range(3)] for i in range(21)]
    vec = normalize_landmarks(pts)
    assert vec.shape == (FEATURE_DIM,)
    assert vec.dtype == np.float32
    np.testing.assert_allclose(vec[:3], [0.0, 0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize(
    "bad_pts",
    [
        np.zeros((21, 3), dtype=np.float32),
        np.full((21, 3), 1e-8, dtype=np.float32),
        np.ones((20, 3), dtype=np.float32),
        np.ones((21, 2), dtype=np.float32),
        np.ones((63,), dtype=np.float32),
        np.full((21, 3), np.nan, dtype=np.float32),
        np.full((21, 3), np.inf, dtype=np.float32),
        np.full((21, 3), -np.inf, dtype=np.float32),
    ],
)
def test_normalize_rejects_degenerate_or_malformed(bad_pts):
    with pytest.raises(ValueError):
        normalize_landmarks(bad_pts)


def test_raw_landmarks_vector_preserves_values():
    pts = np.arange(63, dtype=np.float64).reshape(21, 3)
    raw = raw_landmarks_vector(pts)
    assert raw.shape == (FEATURE_DIM,)
    assert raw.dtype == np.float32
    np.testing.assert_allclose(raw, pts.reshape(-1))


def test_raw_landmarks_vector_accepts_python_sequence():
    pts = [[float(i), float(i + 1), float(i + 2)] for i in range(21)]
    raw = raw_landmarks_vector(pts)
    assert raw.shape == (FEATURE_DIM,)
    assert raw.dtype == np.float32


@pytest.mark.parametrize(
    "bad_pts",
    [
        np.ones((20, 3), dtype=np.float32),
        np.ones((21, 2), dtype=np.float32),
        np.ones((63,), dtype=np.float32),
        np.ones((1, 21, 3), dtype=np.float32),
        np.full((21, 3), np.nan, dtype=np.float32),
        np.full((21, 3), np.inf, dtype=np.float32),
        np.full((21, 3), -np.inf, dtype=np.float32),
        [[1.0, 2.0, float("nan")]] * 21,
    ],
)
def test_raw_landmarks_vector_rejects_malformed_or_non_finite(bad_pts):
    with pytest.raises(ValueError):
        raw_landmarks_vector(bad_pts)


def test_augment_includes_mirror_and_does_not_mutate_input():
    pts = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.01
    original = pts.copy()
    rng = np.random.default_rng(42)
    variants = augment_landmarks(pts, rng=rng, num_jitter=2)
    np.testing.assert_array_equal(pts, original)
    assert len(variants) >= 4
    for variant in variants:
        assert variant.shape == (NUM_LANDMARKS, 3)
        assert variant.dtype == np.float32
    mirrored = variants[1]
    centered_orig = pts - pts[0]
    centered_mir = mirrored - mirrored[0]
    np.testing.assert_allclose(centered_mir[:, 0], -centered_orig[:, 0], atol=1e-6)
    np.testing.assert_allclose(centered_mir[:, 1:], centered_orig[:, 1:], atol=1e-6)


def test_augment_rejects_malformed_input():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        augment_landmarks(np.ones((20, 3), dtype=np.float32), rng=rng)
    with pytest.raises(ValueError):
        augment_landmarks(np.full((21, 3), np.nan, dtype=np.float32), rng=rng)


def test_augment_jitter_scales_with_hand_size_and_preserves_wrist():
    base = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.002
    offset = np.array([0.05, -0.02, 0.01], dtype=np.float32)
    small_pts = base + offset
    large_pts = base * 10.0 + offset

    variants_small = augment_landmarks(
        small_pts,
        rng=np.random.default_rng(123),
        num_jitter=3,
        max_angle_deg=0.0,
        jitter_std=0.015,
    )
    variants_large = augment_landmarks(
        large_pts,
        rng=np.random.default_rng(123),
        num_jitter=3,
        max_angle_deg=0.0,
        jitter_std=0.015,
    )

    for v_small, v_large in zip(variants_small[2:], variants_large[2:]):
        np.testing.assert_array_equal(v_small[0], small_pts[0])
        np.testing.assert_array_equal(v_large[0], large_pts[0])
        delta_small = v_small - small_pts
        delta_large = v_large - large_pts
        assert float(np.linalg.norm(delta_small[1:])) > 0.0
        np.testing.assert_allclose(delta_large, delta_small * 10.0, rtol=1e-4, atol=1e-6)

    rotated_variants = augment_landmarks(
        small_pts,
        rng=np.random.default_rng(7),
        num_jitter=3,
        max_angle_deg=15.0,
        jitter_std=0.015,
    )
    for variant in rotated_variants:
        np.testing.assert_array_equal(variant[0], small_pts[0])

    zero_scale_pts = np.broadcast_to(offset, (NUM_LANDMARKS, 3)).copy()
    zero_variants = augment_landmarks(
        zero_scale_pts,
        rng=np.random.default_rng(9),
        num_jitter=2,
        max_angle_deg=15.0,
        jitter_std=0.015,
    )
    for variant in zero_variants:
        np.testing.assert_array_equal(variant, zero_scale_pts)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("A_001_jpg.rf.a1b2c3d4e5.jpg", "A_001"),
        ("B_002_png.rf.deadbeef.png", "B_002"),
        ("C_003_jpeg.rf.123456.jpeg", "C_003"),
        ("hand-12.rf.998877.png", "hand-12"),
        ("plain_sample.JPG", "plain_sample"),
        ("dataset/train/D_004_jpg.rf.abc123.jpg", "D_004"),
        ("sample.with.dots_jpg.rf.00ff11.jpg", "sample.with.dots"),
    ],
)
def test_strip_source_id_groups_roboflow_augmentations(filename, expected):
    assert strip_source_id(filename) == expected


def test_square_pad_crop_returns_square_image():
    img = np.full((200, 400, 3), 128, dtype=np.uint8)
    crop = square_pad_crop(img, (50, 20, 150, 180), margin=0.20)
    assert crop.shape[0] == crop.shape[1]
    assert crop.shape[2] == 3
    assert crop.shape[0] >= 160
    assert crop.dtype == np.uint8


def test_square_pad_crop_clips_out_of_bounds_boxes_cleanly():
    img = np.full((100, 120, 3), 200, dtype=np.uint8)

    # Box extends past top-left and bottom-right simultaneously
    crop_tl = square_pad_crop(img, (-25, -30, 40, 50), margin=0.20)
    assert crop_tl.shape[0] == crop_tl.shape[1]
    assert crop_tl.shape[2] == 3
    assert crop_tl.max() == 200
    assert crop_tl.min() == 0  # black padding on narrower side

    crop_br = square_pad_crop(img, (80, 60, 160, 140), margin=0.20)
    assert crop_br.shape[0] == crop_br.shape[1]
    assert crop_br.shape[2] == 3
    assert crop_br.max() == 200


@pytest.mark.parametrize(
    "bad_bbox",
    [
        (100, 20, 50, 80),     # x2 <= x1
        (20, 80, 50, 20),      # y2 <= y1
        (150, 10, 200, 50),    # completely past right edge
        (-50, -50, -10, -10),  # completely past top-left edge
    ],
)
def test_square_pad_crop_rejects_invalid_or_disjoint_bbox(bad_bbox):
    img = np.full((100, 120, 3), 128, dtype=np.uint8)
    with pytest.raises(ValueError):
        square_pad_crop(img, bad_bbox, margin=0.20)


def test_square_pad_crop_rejects_invalid_image():
    with pytest.raises(ValueError):
        square_pad_crop(np.empty((0, 0, 3), dtype=np.uint8), (0, 0, 10, 10))
