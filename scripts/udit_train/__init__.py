"""U-DiT-0.4B 8GB training and LAN streaming package.

Keep this package `__init__.py` torch-free so lightweight server processes
(`scripts/ram_server.py`) can import `udit_train.wire` without installing PyTorch.
"""
