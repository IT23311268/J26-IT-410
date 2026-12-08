import os, sys
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT_DIR, "api"))

import asyncio
from services.analysis_pipeline import run_analysis_pipeline

async def main():
    try:
        res = run_analysis_pipeline("req-123", "test_lr", [os.path.join(_ROOT_DIR, "api", "uploads", "Graphing_the_Truth_Structured_Visualizations_for_A_6cddbe09.pdf")])
        print("Success!")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()

asyncio.run(main())
