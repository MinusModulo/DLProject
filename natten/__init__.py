"""Minimal local NATTEN compatibility shim.

This project uses All-In-One music-structure analysis, whose DiNAT model imports
legacy functions from ``natten.functional``.  On machines where a matching CUDA
NATTEN wheel is unavailable, these pure PyTorch compatibility kernels keep inference usable.
They are intentionally small and slow, and should be replaced by real NATTEN
when the environment supports it.
"""
