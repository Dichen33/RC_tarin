"""Compatibility exports for the native 2027RC runner.

Shares the single minidog runner so checkpoint transfer, CSV diagnostics and
optimizer handling cannot diverge by robot.
"""

from minidog_native.runner import CsvMetricsLogger, CsvMetricsRunner

__all__ = ("CsvMetricsLogger", "CsvMetricsRunner")