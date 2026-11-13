"""Optional framework-integration packages.

Integration packages are intentionally import-light. A framework dependency is
loaded only when an integration operation that needs it runs, so the NumPy-only
installation path is unaffected.
"""

from __future__ import annotations

__all__: list[str] = []
