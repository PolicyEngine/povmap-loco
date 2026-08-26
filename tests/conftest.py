import pytest

from povmap.paths import PROCESSED


@pytest.fixture
def processed_dir():
    return PROCESSED


def require_file(path):
    """Skip a test when its data artifact has not been built yet."""
    if not path.exists():
        pytest.skip(f"{path.name} not built")
    return path
