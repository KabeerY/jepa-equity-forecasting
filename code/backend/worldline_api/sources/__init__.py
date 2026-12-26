"""Source-specific ingestion adapters."""

from worldline_api.sources.macro import MacroContextAdapter
from worldline_api.sources.sec import SecCompanyFactsAdapter
from worldline_api.sources.universe import Sp500UniverseAdapter
from worldline_api.sources.usmpd import UsmpdAdapter
from worldline_api.sources.yahoo import YahooPriceAdapter

__all__ = [
    "MacroContextAdapter",
    "SecCompanyFactsAdapter",
    "Sp500UniverseAdapter",
    "UsmpdAdapter",
    "YahooPriceAdapter",
]
