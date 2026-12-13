"""
AI-Powered Grocery Shopping Assistant
CS 4701 - Cornell University
"""

# Load PyTorch before numpy/OpenMP/pycrfsuite extensions to avoid macOS ABI segfaults.
try:
    import torch  # noqa: F401
except ImportError:
    pass

__version__ = "0.1.0"
