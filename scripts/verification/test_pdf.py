import os, sys
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT_DIR, "api"))
from services.reference_verifier import extract_references_from_pdf
refs = extract_references_from_pdf(os.path.join(_ROOT_DIR, "api", "uploads", "2023.eacl-main.199_ad404a46.pdf"))
print("Extracted", len(refs))
