import os
import sys

# Ensure the repo root is importable as `src.*` during tests.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
