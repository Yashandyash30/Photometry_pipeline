"""Unified CCD photometry pipeline package.

Keep top-level package imports free of CLI-only dependencies (typer/rich/questionary)
so both `pyraf` and `astro_photometry` environments can import shared modules.
"""

__version__ = "0.1.0"
