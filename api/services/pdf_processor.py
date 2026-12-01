"""
PDF Processing Service.

Extracts text from uploaded PDF files using PyMuPDF,
extracts approximate paper metadata from the first pages,
and splits text into overlapping sentence-based chunks while
retaining source-paper and page-number metadata.
"""

import hashlib
import os
import re
from typing import List, Dict, Tuple, Optional


# -------------------------------------------------------------------
# PyMuPDF import
# -------------------------------------------------------------------

# New PyMuPDF versions prefer "pymupdf".
# Fall back to "fitz" for compatibility with older installations.
try:
    import pymupdf
except ImportError:
    import fitz as pymupdf


# -------------------------------------------------------------------
# Sentence splitting
# -------------------------------------------------------------------

# We intentionally avoid variable-width look-behind because Python's
# regex engine rejects patterns such as (?<!et al)(?<!Dr)... when
# the alternatives have different lengths.

_SENTENCE_SPLIT = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\[(\"'])"
)

# Protect common academic abbreviations before sentence splitting.
_ABBREVIATIONS = [
    "et al.",
    "e.g.",
    "i.e.",
    "Dr.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Prof.",
    "Fig.",
    "Eq.",
    "Vol.",
    "No.",
    "vs.",
]


def _split_sentences(text: str) -> List[str]:
    """
    Split text into sentences without using variable-width look-behind.

    Common abbreviations are temporarily protected so that periods
    inside expressions such as "et al." do not incorrectly split a sentence.
    """
    if not text:
        return []

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text.strip())

    if not text:
        return []

    protected = text

    # Replace abbreviation periods temporarily.
    abbreviation_map = {}

    for index, abbreviation in enumerate(_ABBREVIATIONS):
        token = f"__ABBR_{index}__"
        protected_abbreviation = abbreviation.replace(".", token)
        abbreviation_map[token] = "."
        protected = protected.replace(abbreviation, protected_abbreviation)

    parts = _SENTENCE_SPLIT.split(protected)

    sentences: List[str] = []

    for part in parts:
        # Restore protected periods.
        for token, replacement in abbreviation_map.items():
            part = part.replace(token, replacement)

        part = part.strip()

        if len(part) > 10:
            sentences.append(part)

    return sentences


# -------------------------------------------------------------------
# Metadata extraction
# -------------------------------------------------------------------

def _clean_line(line: str) -> str:
    """Normalize one extracted PDF line."""
    return re.sub(r"\s+", " ", line).strip()


_LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
    "\u00ad": "",
}


def _normalize_pdf_text_artifacts(text: str) -> str:
    """Replace common PDF ligatures and soft hyphens without altering meaning."""
    if not text:
        return ""
    for src, dst in _LIGATURE_MAP.items():
        if src in text:
            text = text.replace(src, dst)
    # Remove stray copyright glyph artifacts like "c⃝"
    text = text.replace("c\u20dd", "©")
    return text


_HEADER_NOISE_PATTERNS = [
    r"^\s*proceedings\s+of\b",
    r"^\s*and\s+the\s+\d+(?:st|nd|rd|th)\s+international\b",
    r"^\s*in\s+proceedings\b",
    r"^\s*volume\s+\d+\s*:",
    r"^\s*pages\s+\d+",
    r"^\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\s*[-–]\s*\d{1,2}",
    r"^\s*\d{4}\s*(?:©|c\u20dd|\(c\))",
    r"association\s+for\s+computational\s+linguistics",
    r"conference\s+on\s+empirical\s+methods",
    r"european\s+chapter\s+of\s+the\s+association",
    r"international\s+joint\s+conference\s+on\s+natural\s+language",
]

_AFFILIATION_MARKERS = [
    "abstract",
    "university",
    "institute",
    "department",
    "school of",
    "center for",
    "centre for",
    "laboratory",
    "publication date",
    "arxiv:",
    "doi.org",
    "equal contribution",
    "meta ai",
    "amazon science",
    "google research",
]

_NON_AUTHOR_TOKENS = {
    "et", "al", "university", "institute", "center", "centre",
    "department", "school", "laboratory", "proceedings", "conference",
    "workshop", "association", "computational", "linguistics", "volume",
    "pages", "demonstrations", "empirical", "methods", "natural",
    "language", "processing", "measuring", "updating", "visualizing",
    "representation", "information", "seeking", "framework", "system",
    "abstract", "keywords", "introduction", "prompt", "adhd", "treatment",
    "study", "studied", "population", "reported", "effect", "children",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "hong", "kong", "china", "canada", "toronto", "dubrovnik", "croatia",
    "georgia", "tech", "apple", "amazon", "google", "meta", "microsoft",
    "uk", "usa", "bristol", "computing", "interactive", "science",
}


def _is_header_noise_line(line: str) -> bool:
    """Return True if a line on page 1 is a venue/copyright/date/page header."""
    lower = line.lower().strip()
    if len(line) < 4:
        return True
    if re.fullmatch(r"\d+", line):
        return True
    if lower.startswith("http") or "doi.org" in lower:
        return True
    if "publication date" in lower or "authors' address" in lower or "authors’ address" in lower:
        return True
    if "arxiv:" in lower:
        return True
    if "©" in line and len(line) < 120:
        return True
    for pat in _HEADER_NOISE_PATTERNS:
        if re.search(pat, lower):
            return True
    # Short city/country header lines like "Hong Kong, China"
    if re.fullmatch(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*,\s*[A-Z][a-z]+", line):
        return True
    return False


def _looks_like_author_start(line: str) -> bool:
    """Heuristic to detect when a line starts the author block rather than continuing the title."""
    lower = line.lower()
    if "@" in line:
        return True
    if any(m in lower for m in _AFFILIATION_MARKERS):
        return True
    # Footnote/affiliation markers attached to names: "Sansford1,*", "Wiegreffe⇤", "Hase1,2"
    if re.search(r"[A-Za-z][1-9*†‡⇤]+(?:\s*,|\s|$)", line):
        return True
    # Comma-separated short person names (2-3 capitalized words each, no lowercase title prepositions)
    if ("," in line or " and " in line) and not re.search(
        r"\b(?:for|of|in|on|with|using|via|based|towards|into|from|how|between)\b",
        lower,
    ):
        parts = [p.strip() for p in re.split(r",|\band\b", line) if p.strip()]
        if (
            len(parts) >= 2
            and all(1 <= len(p.split()) <= 4 and p[0].isupper() for p in parts)
            and not any(w.lower() in _NON_AUTHOR_TOKENS for p in parts for w in p.split())
        ):
            return True
    # Single "First Last" or "First M. Last" line when short and no colon/title words
    words = line.split()
    if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words) and not re.search(
        r"[:\-]|\b(?:for|of|in|on|with|and|using|via|based|towards|into)\b",
        lower,
    ):
        title_nouns = {
            "framework", "evaluation", "detection", "visualization", "models",
            "explanation", "learning", "embeddings", "representation", "seeking",
            "hallucination", "survey", "analysis", "understanding", "knowledge",
        }
        if not any(w.lower() in title_nouns for w in words):
            return True
    return False


def _extract_title(first_page_text: str) -> Optional[str]:
    """
    Approximate the paper title from the first page, skipping conference
    proceedings headers and joining multi-line titles.
    """
    lines = [_clean_line(line) for line in first_page_text.splitlines()]
    lines = [line for line in lines if line]

    title_lines: List[str] = []
    for line in lines[:25]:
        if not title_lines:
            if len(line) < 8 or _is_header_noise_line(line):
                continue
            # Strip leading page number before title (e.g. "11 Attention is not...")
            clean_first = re.sub(r"^\d{1,3}\s+(?=[A-Z])", "", line)
            title_lines.append(clean_first)
        else:
            if len(title_lines) >= 4:
                break
            if _is_header_noise_line(line) or _looks_like_author_start(line):
                break
            title_lines.append(line)

    if title_lines:
        return " ".join(title_lines)

    return None


def _extract_authors(
    first_page_text: str,
    title: Optional[str]
) -> List[str]:
    """
    Approximate author names from the beginning of the first page.

    Skips proceedings headers and multi-line title lines, strips footnote
    markers and emails, and filters out non-author tokens.
    """
    lines = [_clean_line(line) for line in first_page_text.splitlines()]
    lines = [line for line in lines if line]

    if not lines:
        return []

    start_index = 0
    if title:
        # Find the last line that belongs to the extracted title
        accumulated = ""
        for i, line in enumerate(lines[:25]):
            if _is_header_noise_line(line):
                continue
            clean_l = re.sub(r"^\d{1,3}\s+(?=[A-Z])", "", line) if not accumulated else line
            accumulated = (accumulated + " " + clean_l).strip() if accumulated else clean_l
            if title == accumulated or (accumulated in title and len(accumulated) > 5):
                start_index = i + 1
                if accumulated == title:
                    break

    candidate_lines = []

    # Scan lines between title and Abstract for author names
    for line in lines[start_index:start_index + 18]:
        lower = line.lower()

        if "abstract" in lower and len(line) < 30 or lower.startswith("abstract"):
            break

        if "prompt :" in lower or "prompt:" in lower or re.match(r"^(?:fig\.|figure\s+\d|1\s+introduction)", lower):
            break

        if "@" in line or "equal contribution" in lower:
            continue

        if any(marker in lower for marker in _AFFILIATION_MARKERS):
            continue

        # Skip pure affiliation/location lines
        if re.search(r"\b(?:university|institute|department|college|school|tech|apple|google|meta|amazon|microsoft|bristol|tucson|usa|uk)\b", lower) and not re.search(r"[A-Za-z]+[1-9*†‡⇤]", line):
            continue

        candidate_lines.append(line)

    # Join lines with comma so vertical author lists ("Peter Hase1,2\nMona Diab1") split cleanly
    author_text = ", ".join(candidate_lines)

    if not author_text:
        return []

    # Strip email addresses and footnote/affiliation digits & symbols
    author_text = re.sub(r"\S+@\S+", " ", author_text)
    author_text = re.sub(r"[*†‡⇤∗]", " ", author_text)
    author_text = re.sub(r"(?<=[A-Za-z])\d+(?:,\d+)*", " ", author_text)

    # Remove obvious affiliation fragments after institutional keywords.
    author_text = re.split(
        r"\b(?:University|Institute|Department|School|Center|Centre|Laboratory|Georgia Tech|Meta AI|Amazon Science|Apple)\b",
        author_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    # Split common author separators.
    raw_authors = re.split(
        r"\s*(?:,|;|\band\b|&)\s*",
        author_text
    )

    authors = []

    for author in raw_authors:
        author = re.sub(r"\s+", " ", author).strip(" ,.;:0123456789")

        if len(author) < 3:
            continue

        tokens = [t.lower() for t in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'’-]+", author)]
        if not tokens or all(t in _NON_AUTHOR_TOKENS for t in tokens):
            continue

        if re.search(r"[A-Za-z]", author):
            authors.append(author)

    return authors


def _extract_years(first_pages_text: str) -> List[int]:
    """Return all plausible publication years found in the first pages."""
    years = re.findall(
        r"\b(?:19\d{2}|20\d{2})\b",
        first_pages_text
    )

    unique_years = []

    for year_text in years:
        year = int(year_text)

        if year not in unique_years:
            unique_years.append(year)

    return unique_years


def _extract_primary_year(
    filename: str,
    first_page_text: str,
    arxiv: Optional[str],
    acl_id: Optional[str],
    fallback_years: List[int],
) -> Optional[int]:
    """Determine the primary publication year from header/identifier metadata."""
    # 1. ACL ID year (e.g. 2023.acl-demo.50 -> 2023, D19-1002 -> 2019)
    if acl_id:
        m4 = re.match(r"^(19\d{2}|20\d{2})\.", acl_id)
        if m4:
            return int(m4.group(1))
        m2 = re.match(r"^[DWCNPS](\d{2})-", acl_id)
        if m2:
            yy = int(m2.group(1))
            return (1900 + yy) if yy >= 80 else (2000 + yy)

    # 2. Header lines before Abstract on page 1
    header_part = re.split(r"\babstract\b", first_page_text, maxsplit=1, flags=re.IGNORECASE)[0]
    header_years = re.findall(r"\b(19\d{2}|20\d{2})\b", header_part[:1200])
    if header_years:
        return int(header_years[0])

    # 3. arXiv ID prefix (e.g. 2407.10793 -> 2024, 2504.05697 -> 2025)
    if arxiv:
        m_arx = re.match(r"^(\d{2})\d{2}\.", arxiv)
        if m_arx:
            return 2000 + int(m_arx.group(1))

    return fallback_years[0] if fallback_years else None


def _extract_metadata_from_text(
    filename: str,
    first_page_text: str,
    first_pages_text: str,
) -> dict:
    """
    Extract approximate paper metadata.

    The raw first-pages text is retained because citation matching can
    use it as a robust fallback when structured metadata extraction is
    imperfect.
    """
    title = _extract_title(first_page_text)
    authors = _extract_authors(first_page_text, title)
    years = _extract_years(first_pages_text)

    author_surnames = []

    for author in authors:
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'’-]+", author)

        if words:
            surname = words[-1]

            if len(surname) >= 2 and surname.lower() not in _NON_AUTHOR_TOKENS:
                author_surnames.append(surname)

    # Extract DOI, arXiv, and ACL Anthology ID
    doi_match = re.search(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b", first_pages_text, re.I)
    doi = doi_match.group(1).rstrip('.') if doi_match else None

    arxiv_match = re.search(r"arxiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)", first_pages_text, re.I)
    if not arxiv_match:
        arxiv_match = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5}(?:v\d+)?)", first_pages_text, re.I)
    if not arxiv_match:
        # Also check uploaded filename (e.g. 2407.10793v1_85047d7c.pdf)
        arxiv_match = re.search(r"(?:^|[^0-9])(\d{4}\.\d{4,5}(?:v\d+)?)(?=[^0-9]|_|$)", filename)
    arxiv = arxiv_match.group(1) if arxiv_match else None

    acl_match = re.search(
        r"(?:^|[^A-Za-z0-9])((?:19|20)\d{2}\.[a-z0-9-]+\.\d+|[DWCNPS]\d{2}-\d{4})(?=[^A-Za-z0-9]|_|$)",
        filename + " " + first_pages_text,
        re.I,
    )
    acl_id = acl_match.group(1) if acl_match else None

    year = _extract_primary_year(
        filename=filename,
        first_page_text=first_page_text,
        arxiv=arxiv,
        acl_id=acl_id,
        fallback_years=years,
    )

    return {
        "filename": filename,
        "title": title,
        "authors": authors,
        "author_surnames": author_surnames,
        "year": year,
        "years": years,
        "doi": doi,
        "arxiv": arxiv,
        "acl_id": acl_id,
        "first_pages_text": first_pages_text[:6000],
    }


# -------------------------------------------------------------------
# PDF text extraction
# -------------------------------------------------------------------

def extract_text_from_pdf(
    pdf_path: str
) -> Tuple[List[dict], dict]:
    """
    Extract text page-by-page from one PDF.

    Returns:
        pages:
            [
                {
                    "paper": "...",
                    "page": 1,
                    "text": "..."
                }
            ]

        metadata:
            {
                "filename": "...",
                "title": "...",
                "authors": [...],
                "author_surnames": [...],
                "year": ...,
                "years": [...],
                "first_pages_text": "..."
            }
    """
    filename = os.path.basename(pdf_path)

    pages: List[dict] = []

    first_page_text = ""
    first_pages_text = ""

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to open PDF '{filename}': {exc}"
        ) from exc

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]

            try:
                text = page.get_text("text")
            except Exception:
                continue

            if not text:
                continue

            # Normalize PDF ligatures and soft hyphens before line-break repair.
            text = _normalize_pdf_text_artifacts(text)

            # Repair hyphenated line breaks (e.g. "develop- \n ment" -> "development")
            text = re.sub(r"([A-Za-z]+)[-\u2010\u2011]\s*\n\s*([A-Za-z]+)", r"\1\2", text)

            # Normalize horizontal whitespace.
            text = re.sub(r"[ \t]+", " ", text)

            # Keep useful paragraph breaks while removing excessive ones.
            text = re.sub(r"\n{3,}", "\n\n", text)

            text = text.strip()

            if page_num == 0:
                first_page_text = text

            if page_num < 2:
                first_pages_text += text + "\n"

            if len(text) < 20:
                continue

            pages.append(
                {
                    "paper": filename,
                    "page": page_num + 1,
                    "text": text,
                }
            )

    finally:
        doc.close()

    metadata = _extract_metadata_from_text(
        filename=filename,
        first_page_text=first_page_text,
        first_pages_text=first_pages_text,
    )

    return pages, metadata


def _file_sha256(path: str) -> str:
    """Compute SHA-256 content hash of a file to prevent duplicate PDF indexing."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_text_from_all_pdfs(
    uploads_dir: str,
    paper_filenames: Optional[List[str]] = None,
) -> Tuple[List[dict], Dict[str, dict]]:
    """
    Extract text from uploaded PDFs in the uploads directory.

    If `paper_filenames` is provided, only those files are processed.
    Identical PDFs (by SHA-256 hash) are indexed once to prevent duplicate
    chunks from inflating FAISS retrieval.

    Returns:
        all_pages:
            Flat list of page-level text dictionaries.

        metadata_dict:
            {
                "paper.pdf": {...metadata...}
            }
    """
    all_pages: List[dict] = []
    metadata_dict: Dict[str, dict] = {}

    if not os.path.isdir(uploads_dir):
        return all_pages, metadata_dict

    if paper_filenames is not None:
        target_files = [
            fn for fn in paper_filenames
            if isinstance(fn, str) and fn.lower().endswith(".pdf")
        ]
    else:
        target_files = sorted(
            fn for fn in os.listdir(uploads_dir)
            if fn.lower().endswith(".pdf")
        )

    seen_hashes = set()

    for filename in target_files:
        pdf_path = os.path.join(
            uploads_dir,
            filename
        )

        if not os.path.isfile(pdf_path):
            continue

        try:
            content_hash = _file_sha256(pdf_path)
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)

            pages, metadata = extract_text_from_pdf(pdf_path)

            all_pages.extend(pages)
            metadata_dict[filename] = metadata

        except RuntimeError as exc:
            # Skip unreadable PDFs without crashing the entire analysis.
            print(f"[PDF WARNING] {exc}")
            continue

    return all_pages, metadata_dict


# -------------------------------------------------------------------
# Text chunking
# -------------------------------------------------------------------

def chunk_text(
    pages: List[dict],
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 2,
) -> List[dict]:
    """
    Split page-level text into overlapping sentence-based chunks.

    By default:
        5 sentences per chunk
        2 sentence overlap

    Each chunk retains:
        chunk_id
        paper
        page
        text
    """
    if sentences_per_chunk < 1:
        sentences_per_chunk = 1

    if overlap_sentences < 0:
        overlap_sentences = 0

    # Prevent overlap from being equal to/larger than chunk size,
    # which would otherwise create an infinite loop.
    if overlap_sentences >= sentences_per_chunk:
        overlap_sentences = sentences_per_chunk - 1

    step = max(
        1,
        sentences_per_chunk - overlap_sentences
    )

    all_chunks: List[dict] = []
    chunk_counter: Dict[str, int] = {}

    for page_info in pages:
        paper = page_info.get("paper")
        page = page_info.get("page")
        text = page_info.get("text", "")

        if not paper or not text:
            continue

        sentences = _split_sentences(text)

        if not sentences:
            continue

        if paper not in chunk_counter:
            chunk_counter[paper] = 0

        start = 0

        while start < len(sentences):
            end = min(
                start + sentences_per_chunk,
                len(sentences)
            )

            chunk_sentences = sentences[start:end]

            chunk_text_str = " ".join(
                chunk_sentences
            ).strip()

            if len(chunk_text_str) > 30:
                chunk_counter[paper] += 1

                chunk_id = (
                    f"{paper}_p{page}_"
                    f"c{chunk_counter[paper]}"
                )

                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "paper": paper,
                        "page": page,
                        "text": chunk_text_str,
                    }
                )

            if end >= len(sentences):
                break

            start += step

    return all_chunks


# -------------------------------------------------------------------
# Optional local test
# -------------------------------------------------------------------

if __name__ == "__main__":
    sample = (
        "Natural language generation has advanced rapidly. "
        "Ji et al. (2023) discuss hallucination in NLG. "
        "Deep learning systems can generate information that is not "
        "supported by the source. "
        "This creates problems for factual reliability. "
        "Several mitigation methods have therefore been proposed."
    )

    print("Sentence splitter test:")

    for i, sentence in enumerate(
        _split_sentences(sample),
        start=1
    ):
        print(f"{i}. {sentence}")