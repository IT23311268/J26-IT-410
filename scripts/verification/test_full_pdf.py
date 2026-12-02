import os, sys
import glob
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT_DIR, "api"))
from services.reference_verifier import verify_document_references

pdfs = glob.glob(os.path.join(_ROOT_DIR, "api", "uploads", "*.pdf"))
if pdfs:
    pdf_path = pdfs[0]
    print(f"Testing against {pdf_path}...")
    res = verify_document_references(pdf_path)
    print("\nSummary:")
    print(res["summary"])
else:
    print("PDF not found.")
