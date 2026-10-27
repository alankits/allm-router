from importlib.metadata import version

import router


def test_version_matches_installed_metadata() -> None:
    """Proves tests import the installed package (src layout), not loose source files."""
    assert router.__version__ == version("allm-router")
