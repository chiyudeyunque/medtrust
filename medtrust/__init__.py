"""MedTrust: a lightweight trustworthiness audit toolkit for clinical AI."""

from ._version import __version__
from .config import AuditConfig
from .pipeline import run_audit

__all__ = ["AuditConfig", "run_audit", "__version__"]
