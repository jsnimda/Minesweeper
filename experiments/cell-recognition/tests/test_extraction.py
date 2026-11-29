import numpy as np
import pytest

from cell_recognition import CellExtraction, extract_cells


def test_integer_slots_preserve_exact_pixels_and_row_major_order():
    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    result = extract_cells(image, [0, 4, 8], [0, 3, 6], output_height=3, output_width=4)

    assert isinstance(result, CellExtraction)
    assert result.images.dtype == np.uint8
    assert (result.rows, result.columns, result.output_height, result.output_width) == (2, 2, 3, 4)
    np.testing.assert_array_equal(result.valid, [[True, True], [True, True]])
    for row in range(2):
        for column in range(2):
            np.testing.assert_array_equal(
                result.images[row, column], image[3*row:3*(row+1), 4*column:4*(column+1)],
            )


def test_fractional_edges_sample_rgb_gradient_at_mapped_pixel_centers():
    y, x = np.indices((4, 5))
    image = np.stack((8*x, 12*y, 4*(x+y)), axis=-1).astype(np.uint8)
    result = extract_cells(image, [1.25, 3.25], [0.75, 2.75], output_height=2, output_width=2)

    np.testing.assert_array_equal(result.images[0, 0], [
        [[10, 9, 8], [18, 9, 12]],
        [[10, 21, 12], [18, 21, 16]],
    ])
    np.testing.assert_array_equal(result.source_rectangles, [[[1.25, 0.75, 3.25, 2.75]]])


def test_upsampling_at_image_boundary_uses_available_filter_support():
    image = np.array([[[20, 40, 60], [100, 120, 140]]], dtype=np.uint8)
    result = extract_cells(image, [0, 1], [0, 1], output_height=2, output_width=2)

    assert result.valid[0, 0]
    # x = .25 has only one available contributing center. x = .75 blends
    # the two real pixels, including the one outside the requested slot.
    np.testing.assert_array_equal(result.images[0, 0], [
        [[20, 40, 60], [40, 60, 80]],
        [[20, 40, 60], [40, 60, 80]],
    ])


def test_downsampling_widens_filter_support_in_both_axes():
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[3, 3] = [128, 64, 0]
    result = extract_cells(image, [4, 8], [4, 8], output_height=1, output_width=1)

    # Center 6 and radius 4 give the impulse at 3.5 a normalized weight
    # of 3/32 on each axis. A unit-radius bilinear sample would miss it.
    np.testing.assert_array_equal(result.images[0, 0, 0, 0], [1, 1, 0])


def test_mixed_axis_scaling_filters_each_axis_independently():
    y, x = np.indices((4, 8))
    image = np.stack((200*(x % 2), 20*y, np.full_like(x, 93)), axis=-1).astype(np.uint8)
    result = extract_cells(image, [0, 8], [1, 3], output_height=4, output_width=1)

    np.testing.assert_array_equal(result.images[0, 0, :, 0], [
        [100, 15, 93], [100, 25, 93], [100, 35, 93], [100, 45, 93],
    ])


def test_nonuniform_rectangles_preserve_constant_color_and_source_array():
    image = np.full((8, 10, 3), [57, 123, 249], dtype=np.uint8)
    original = image.copy()
    image.setflags(write=False)
    result = extract_cells(image, [0, 1.25, 10], [0, 6.5, 8], output_height=2, output_width=4)

    expected = np.broadcast_to([57, 123, 249], (2, 2, 2, 4, 3))
    np.testing.assert_array_equal(result.images, expected)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(result.source_rectangles, [
        [[0, 0, 1.25, 6.5], [1.25, 0, 10, 6.5]],
        [[0, 6.5, 1.25, 8], [1.25, 6.5, 10, 8]],
    ])


def test_invalid_slots_keep_their_indices_and_unclipped_rectangles():
    image = np.full((3, 4, 3), 90, dtype=np.uint8)
    result = extract_cells(
        image, [-4, -1, 1, 4, 5, 6], [-1, 0, 3, 4], output_height=1, output_width=1,
    )

    assert result.valid.dtype == np.bool_
    np.testing.assert_array_equal(result.valid, [
        [False, False, False, False, False],
        [False, False, True, False, False],
        [False, False, False, False, False],
    ])
    assert not result.images[~result.valid].any()
    np.testing.assert_array_equal(result.images[1, 2, 0, 0], [90, 90, 90])
    np.testing.assert_array_equal(result.source_rectangles[1, :2], [[-4, 0, -1, 3], [-1, 0, 1, 3]])


@pytest.mark.parametrize("image", [
    [[[0, 0, 0]]], np.zeros((2, 2), np.uint8), np.zeros((2, 2, 1), np.uint8),
    np.zeros((2, 2, 4), np.uint8), np.zeros((0, 2, 3), np.uint8),
    np.zeros((2, 0, 3), np.uint8), np.zeros((2, 2, 3), np.float32),
    np.zeros((2, 2, 3), np.uint16),
])
def test_rejects_invalid_images(image):
    with pytest.raises(ValueError, match="image"):
        extract_cells(image, [0, 1], [0, 1])


@pytest.mark.parametrize("axis", ["x_edges", "y_edges"])
@pytest.mark.parametrize("edges", [
    [], [1], [[0, 1]], [[0], [1, 2]], [0, np.nan], [0, np.inf], [-np.inf, 1], [0, 0], [1, 0],
    ["0", "1"], [0j, 1j], [False, True],
])
def test_rejects_invalid_edges(axis, edges):
    axes = {"x_edges": [0, 1], "y_edges": [0, 1]}
    axes[axis] = edges
    with pytest.raises(ValueError, match=axis):
        extract_cells(np.zeros((1, 1, 3), np.uint8), **axes)


@pytest.mark.parametrize("dimension", ["output_height", "output_width"])
@pytest.mark.parametrize("size", [0, -1, 1.0, True, np.bool_(True), "2"])
def test_rejects_invalid_output_dimensions(dimension, size):
    with pytest.raises(ValueError, match="positive integers"):
        extract_cells(np.zeros((1, 1, 3), np.uint8), [0, 1], [0, 1], **{dimension: size})


def test_default_output_on_representative_large_board():
    image = np.full((64, 120, 3), 31, dtype=np.uint8)
    result = extract_cells(image, np.arange(31) * 4, np.arange(17) * 4)

    assert result.images.shape == (16, 30, 32, 32, 3)
    assert result.source_rectangles.shape == (16, 30, 4)
    np.testing.assert_array_equal(result.source_rectangles[-1, -1], [116, 60, 120, 64])
    assert result.valid.shape == (16, 30)
    assert result.valid.all()
    assert (result.images == 31).all()
