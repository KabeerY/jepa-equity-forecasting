import sys
from types import SimpleNamespace

import pytest

from worldline_models import runtime_resources


def test_native_peak_memory_is_available_in_bytes():
    value = runtime_resources.peak_rss_bytes()
    assert isinstance(value, int) and value > 0


@pytest.mark.parametrize("platform,expected", [("darwin", 123), ("linux", 123 * 1024)])
def test_unix_peak_memory_units_are_normalized(monkeypatch, platform, expected):
    monkeypatch.setattr(runtime_resources, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setitem(sys.modules, "resource", SimpleNamespace(
        RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=123),
    ))
    assert runtime_resources.peak_rss_bytes() == expected


def test_missing_optional_resource_module_does_not_block_imports(monkeypatch):
    monkeypatch.setattr(runtime_resources, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setitem(sys.modules, "resource", None)
    assert runtime_resources.peak_rss_bytes() is None


def test_unavailable_windows_counter_is_explicit(monkeypatch):
    monkeypatch.setattr(runtime_resources, "sys", SimpleNamespace(platform="win32"))

    def unavailable():
        raise OSError("Process counter unavailable")

    monkeypatch.setattr(runtime_resources, "_windows_peak_rss_bytes", unavailable)
    assert runtime_resources.peak_rss_bytes() is None
