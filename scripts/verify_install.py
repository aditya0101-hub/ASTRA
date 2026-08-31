"""
scripts/verify_install.py
==========================
Checks that all required dependencies are installed and working.
Run this after setting up the environment.

Usage
-----
    python scripts/verify_install.py
"""

import sys
import importlib

CHECKS = [
    # (import_name, pip_name, required)
    ("cv2",           "opencv-python",         True),
    ("numpy",         "numpy",                 True),
    ("pandas",        "pandas",                True),
    ("sklearn",       "scikit-learn",          True),
    ("streamlit",     "streamlit",             True),
    ("plotly",        "plotly",                True),
    ("pytesseract",   "pytesseract",           True),
    ("pygame",        "pygame",                True),
    ("scipy",         "scipy",                 True),
    ("joblib",        "joblib",                True),
    ("torch",         "torch",                 False),   # optional
    ("torchvision",   "torchvision",           False),
    ("transformers",  "transformers",          False),
    ("timm",          "timm",                  False),
    ("imageio",       "imageio",               False),
    ("moviepy.editor","moviepy",               False),
    ("tqdm",          "tqdm",                  False),
]

passed  = 0
failed  = 0
missing = 0

print("=" * 60)
print(" DroneAnalyzer — Dependency Check")
print("=" * 60)

for import_name, pip_name, required in CHECKS:
    try:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, "__version__", "?")
        tag = "REQUIRED" if required else "optional"
        print(f"  ✓  {import_name:<20s}  {ver:<12s}  ({tag})")
        passed += 1
    except ImportError:
        if required:
            print(f"  ✗  {import_name:<20s}  MISSING   ← run: pip install {pip_name}")
            failed += 1
        else:
            print(f"  -  {import_name:<20s}  not found (optional)")
            missing += 1

print()
print(f"Result: {passed} OK   {failed} missing (required)   {missing} not installed (optional)")

# Extra checks
print()
print("Extra checks:")

# Tesseract binary
try:
    import pytesseract
    v = pytesseract.get_tesseract_version()
    print(f"  ✓  Tesseract binary: {v}")
except Exception as e:
    print(f"  ✗  Tesseract binary not found: {e}")
    print("      Install from https://github.com/UB-Mannheim/tesseract/wiki")
    failed += 1

# PyTorch CUDA
try:
    import torch
    cuda = "available" if torch.cuda.is_available() else "not available (CPU only)"
    print(f"  ✓  PyTorch CUDA: {cuda}")
except ImportError:
    print("  -  PyTorch not installed (optional for LSTM model)")

# Python version
major, minor = sys.version_info[:2]
if major == 3 and minor == 11:
    print(f"  ✓  Python {major}.{minor} (correct)")
else:
    print(f"  ✗  Python {major}.{minor} detected — Python 3.11 is required")
    failed += 1

print()
if failed == 0:
    print("✅  All required dependencies satisfied.")
else:
    print(f"❌  {failed} required dependency issue(s) found. Install above packages and retry.")
    sys.exit(1)
