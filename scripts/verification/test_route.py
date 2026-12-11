import requests
import json
import time

# Wait a moment if the server needs to start
# Actually, I am not starting a server, I can just call the service function directly for testing.
import os, sys
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT_DIR, "api"))
from services.reference_verifier import verify_document_references

pdf_file = os.path.join(_ROOT_DIR, "api", "uploads", "v1_covered_83f58e01-73ab-4238-a32f-e65c70c5f73d_a0f8b952.pdf")
print(f"Testing document: {pdf_file}")
result = verify_document_references(pdf_file)
print(json.dumps(result, indent=2))
