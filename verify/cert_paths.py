"""Locations of the certificate files and of the Lean sources, for both directory layouts.

Working tree of the project:      theory/checks/<script>.py, theory/checks/<cert>.json,
                                  ProxExactRates/ProxExactRates/<file>.lean
Public repository (release/):     verify/<script>.py, certificates/<cert>.json,
                                  lean/ProxExactRates/<file>.lean

The scripts import this module instead of hard-coding either layout.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(HERE)
_REPO_CERTS = os.path.join(_PARENT, "certificates")
IS_REPO_LAYOUT = os.path.isdir(_REPO_CERTS)

# directory holding the *_certificate.json files
CERT_DIR = _REPO_CERTS if IS_REPO_LAYOUT else HERE

# directory holding the Lean source files (CertSilver3.lean, ...)
if IS_REPO_LAYOUT:
    LEAN_SRC_DIR = os.path.join(_PARENT, "lean", "ProxExactRates")
else:
    LEAN_SRC_DIR = os.path.join(os.path.dirname(_PARENT), "ProxExactRates", "ProxExactRates")


def cert(name):
    """Full path of a certificate file."""
    return os.path.join(CERT_DIR, name)
