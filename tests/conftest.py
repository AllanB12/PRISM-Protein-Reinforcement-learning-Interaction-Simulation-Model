import pytest

from prism.literature.cache import Cache, set_cache


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path):
    """Give every test its own empty cache so tests never touch the real one."""
    cache = Cache(tmp_path / "cache.sqlite")
    set_cache(cache)
    return cache
