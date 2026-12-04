import numpy as np


def _validate_bound(value: float, name: str) -> float:
    """
    Validate and normalize a domain boundary.

    The boundary must be a finite real numeric scalar.
    Boolean and complex values are not accepted.
    """
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        raise TypeError(f"{name} must be a real number")

    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number")

    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds float64 range") from exc

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")

    return value


def _validate_resolution(value: int, name: str) -> int:
    """
    Validate the number of grid points along an axis.

    The resolution must be an integer greater than or equal
    to two. Boolean values are not accepted.
    """
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        raise TypeError(f"{name} must be an integer")

    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")

    if value < 2:
        raise ValueError(f"{name} must be at least 2")

    return int(value)


def _create_axis(
    start: float,
    stop: float,
    count: int,
) -> np.ndarray:
    """
    Generate finite and strictly increasing float64 coordinates.

    A convex interpolation formula is used when the interval
    span exceeds the representable float64 range.

    Raises
    ------
    ValueError
        If finite and strictly increasing coordinates cannot
        be generated at the requested resolution.
    """
    span = stop - start

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if np.isfinite(span):
            coordinates = np.linspace(start, stop, count, dtype=np.float64)
        else:
            t = np.linspace(0.0, 1.0, count, dtype=np.float64)

            coordinates = (1.0 - t) * start + t * stop

            coordinates[0] = start
            coordinates[-1] = stop

    if not np.all(np.isfinite(coordinates)):
        raise ValueError("Grid coordinates must be finite")

    if not np.all(coordinates[1:] > coordinates[:-1]):
        raise ValueError("Requested resolution exceeds float64 precision")

    return coordinates


def create_grid(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    width: int,
    height: int,
) -> np.ndarray:
    """
    Generate a uniformly spaced two-dimensional complex grid.

    The grid covers the rectangular domain defined by
    [xmin, xmax] x [ymin, ymax], including both endpoints
    along each axis.

    Each grid element is defined as:

        Z[j, k] = x[k] + 1j * y[j]

    Parameters
    ----------
    xmin : float
        Lower bound of the real axis.
    xmax : float
        Upper bound of the real axis.
    ymin : float
        Lower bound of the imaginary axis.
    ymax : float
        Upper bound of the imaginary axis.
    width : int
        Number of points along the real axis.
    height : int
        Number of points along the imaginary axis.

    Returns
    -------
    np.ndarray
        Complex-valued array of shape (height, width)
        and dtype complex128.

    Raises
    ------
    TypeError
        If a boundary is not a real numeric scalar or
        a resolution is not an integer.
    ValueError
        If a boundary is non-finite, the domain bounds
        are incorrectly ordered, or a resolution is
        smaller than two.

    Notes
    -----
    The first row corresponds to ymin and the last row
    corresponds to ymax.

    NumPy broadcasting is used to construct the complex
    grid without allocating two full coordinate matrices.
    """
    xmin = _validate_bound(xmin, "xmin")
    xmax = _validate_bound(xmax, "xmax")
    ymin = _validate_bound(ymin, "ymin")
    ymax = _validate_bound(ymax, "ymax")

    width = _validate_resolution(width, "width")
    height = _validate_resolution(height, "height")

    if xmin >= xmax:
        raise ValueError("xmin must be smaller than xmax")

    if ymin >= ymax:
        raise ValueError("ymin must be smaller than ymax")

    x = _create_axis(xmin, xmax, width)
    y = _create_axis(ymin, ymax, height)

    return x[None, :] + 1j * y[:, None]
