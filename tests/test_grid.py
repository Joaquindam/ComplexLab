import numpy as np
import pytest

from complexlab.core.grid import create_grid


def test_grid_3x3():
    """Check the exact values of a simple 3x3 complex grid."""
    expected = np.array(
        [
            [-1 - 1j, -1j, 1 - 1j],
            [-1, 0, 1],
            [-1 + 1j, 1j, 1 + 1j],
        ],
        dtype=np.complex128,
    )

    grid = create_grid(-1, 1, -1, 1, 3, 3)

    np.testing.assert_array_equal(grid, expected)


def test_grid_shape():
    """Check that the grid has shape (height, width)."""
    grid = create_grid(-2, 2, -1, 1, 5, 3)

    assert grid.shape == (3, 5)


def test_grid_dtype():
    """Check that the output uses complex128 precision."""
    grid = create_grid(-1, 1, -1, 1, 3, 3)

    assert grid.dtype == np.complex128


def test_grid_corners():
    """Check that all four domain corners are included."""
    xmin, xmax = -2.0, 4.0
    ymin, ymax = -3.0, 1.0

    grid = create_grid(xmin, xmax, ymin, ymax, 5, 3)

    assert grid[0, 0] == complex(xmin, ymin)
    assert grid[0, -1] == complex(xmax, ymin)
    assert grid[-1, 0] == complex(xmin, ymax)
    assert grid[-1, -1] == complex(xmax, ymax)


def test_grid_uniform_spacing():
    """Check uniform spacing along both coordinate axes."""
    xmin, xmax = -2.0, 3.0
    ymin, ymax = -1.0, 2.0
    width, height = 8, 6

    grid = create_grid(xmin, xmax, ymin, ymax, width, height)

    expected_dx = (xmax - xmin) / (width - 1)
    expected_dy = (ymax - ymin) / (height - 1)

    dx = np.diff(grid.real, axis=1)
    dy = np.diff(grid.imag, axis=0)

    np.testing.assert_allclose(dx, expected_dx, rtol=1e-12, atol=0)
    np.testing.assert_allclose(dy, expected_dy, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "xmin, xmax, ymin, ymax",
    [
        (2, -2, -1, 1),
        (-1, 1, 2, -2),
        (0, 0, -1, 1),
        (-1, 1, 0, 0),
    ],
)
def test_grid_invalid_bounds(xmin, xmax, ymin, ymax):
    """Reject inverted or degenerate domain bounds."""
    with pytest.raises(ValueError):
        create_grid(xmin, xmax, ymin, ymax, 5, 5)


@pytest.mark.parametrize(
    "width, height",
    [
        (1, 5),
        (5, 1),
        (0, 5),
        (5, 0),
        (-3, 5),
        (5, -3),
    ],
)
def test_grid_invalid_resolution(width, height):
    """Reject resolutions smaller than two."""
    with pytest.raises(ValueError):
        create_grid(-1, 1, -1, 1, width, height)


@pytest.mark.parametrize(
    "width, height",
    [
        (3.5, 5),
        (5, 3.5),
        (True, 5),
        (5, False),
        ("5", 5),
        (5, "5"),
    ],
)
def test_grid_invalid_resolution_type(width, height):
    """Reject non-integer and boolean resolutions."""
    with pytest.raises(TypeError):
        create_grid(-1, 1, -1, 1, width, height)


@pytest.mark.parametrize(
    "xmin, xmax, ymin, ymax",
    [
        (np.nan, 1, -1, 1),
        (-1, np.inf, -1, 1),
        (-1, 1, -np.inf, 1),
        (-1, 1, -1, np.nan),
    ],
)
def test_grid_nonfinite_bounds(xmin, xmax, ymin, ymax):
    """Reject non-finite domain bounds."""
    with pytest.raises(ValueError):
        create_grid(xmin, xmax, ymin, ymax, 5, 5)


@pytest.mark.parametrize(
    "xmin, xmax, ymin, ymax",
    [
        ("-1", 1, -1, 1),
        (-1, 1 + 2j, -1, 1),
        (-1, 1, True, 2),
        (-1, 1, -1, None),
    ],
)
def test_grid_invalid_bound_type(xmin, xmax, ymin, ymax):
    """Reject unsupported types for domain bounds."""
    with pytest.raises(TypeError):
        create_grid(xmin, xmax, ymin, ymax, 5, 5)


def test_grid_collapsed_bounds():
    """Reject bounds that become equal after float64 conversion."""
    with pytest.raises(ValueError):
        create_grid(10**16, 10**16 + 1, -1, 1, 5, 5)


def test_grid_duplicate_coordinates():
    """Reject grids with repeated coordinates due to rounding."""
    with pytest.raises(ValueError):
        create_grid(10**16, 10**16 + 4, -1, 1, 5, 5)


def test_grid_small_representable_interval():
    """Accept narrow intervals when all points are representable."""
    eps = np.finfo(np.float64).eps

    grid = create_grid(1.0, 1.0 + 4 * eps, -1, 1, 3, 3)

    expected = np.array([1.0, 1.0 + 2 * eps, 1.0 + 4 * eps])

    np.testing.assert_array_equal(grid.real[0, :], expected)


def test_grid_large_interval():
    """Generate finite coordinates even if the interval span overflows."""
    limit = np.finfo(np.float64).max

    grid = create_grid(-limit, limit, -1, 1, 5, 3)

    expected = np.array([-limit, -limit / 2, 0, limit / 2, limit])

    assert np.all(np.isfinite(grid))

    np.testing.assert_allclose(grid.real[0, :], expected, rtol=1e-12, atol=0)


def test_grid_minimum_resolution():
    """Check that the smallest valid grid contains all four corners."""
    grid = create_grid(-1, 1, -1, 1, 2, 2)

    expected = np.array(
        [
            [-1 - 1j, 1 - 1j],
            [-1 + 1j, 1 + 1j],
        ],
        dtype=np.complex128,
    )

    np.testing.assert_array_equal(grid, expected)


def test_grid_numpy_scalar_inputs():
    """Accept supported NumPy scalar types."""
    grid = create_grid(
        np.float32(-1),
        np.float64(1),
        np.int32(-1),
        np.int64(1),
        np.int32(5),
        np.int64(3),
    )

    assert grid.shape == (3, 5)
    assert grid.dtype == np.complex128


def test_grid_coordinate_independence():
    """Check that each axis varies independently."""
    grid = create_grid(-2, 2, -3, 3, 5, 7)

    assert np.all(grid.real == grid.real[0, :])
    assert np.all(grid.imag == grid.imag[:, 0, None])
