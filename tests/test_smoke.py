import complexlab
from complexlab.core.grid import create_grid


def test_package_imports():
    """Check that the package can be imported."""
    assert complexlab.__name__ == "complexlab"


def test_public_grid_api():
    """Check that create_grid is exposed through the public API."""
    assert complexlab.create_grid is create_grid
