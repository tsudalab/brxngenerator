"""
brxngenerator - Binary Variational Autoencoder for Molecular Generation

A Python package for generating novel molecules using binary VAE with optional
error-correcting codes for improved quality.
"""

__version__ = "0.1.0"
__author__ = "brxngenerator team"

from .core.vae import bFTRXNVAE
from .core.ecc import RepetitionECC, create_ecc_codec
from .utils.core import get_device, safe_to_device
from .chemistry.utils.evaluate import Evaluator
from .chemistry.utils.sascorer import calculateScore

__all__ = [
    'bFTRXNVAE',
    'RepetitionECC',
    'create_ecc_codec',
    'get_device',
    'safe_to_device',
    'Evaluator',
    'calculateScore',
]
