"""Generalised-SLS coefficient fitting.

The routines that produce the ``w_sls`` / ``tau_sls`` arrays in
``DATA/config.yaml``. Each module is also a command-line tool::

    python -m wsem.attenuation.fit_sls --help
    python -m wsem.attenuation.fit_sls_compliance --help
    python -m wsem.attenuation.fit_powerlaw --help
    python -m wsem.attenuation.powerlaw_table --help
    python -m wsem.attenuation.dtau --help

scipy is required here (and matplotlib for the plots), but only here -- this
subpackage is not imported by ``import wsem``.
"""

from __future__ import annotations

__all__ = ["dtau", "fit_powerlaw", "fit_sls", "fit_sls_compliance", "powerlaw_table"]
