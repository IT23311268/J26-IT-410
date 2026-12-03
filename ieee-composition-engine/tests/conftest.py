"""
conftest.py - pytest reads this file first.

It tells Python where the engine lives (backend/), so every test can write
`from engine...` and `import server`.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
