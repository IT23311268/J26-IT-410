"""
Analysis Pipeline Orchestrator — PP1 Final Stage.

Pipeline:

Literature Review
    -> Claim Extraction
    -> Citation Extraction
    -> PDF Text Extraction & Metadata Parsing
    -> Sentence-based Text Chunking
    -> Embeddings + FAISS Evidence Retrieval
    -> Sentence-level NLI Verification
    -> Citation Verification
    -> Final Results

Important PP1 decisions:

1. The complete citation-stripped claim is verified directly.
2. Automatic claim decomposition is intentionally disabled.
3. Evidence retrieval is restricted to the cited paper when a
   matching paper is available.
4. Retrieval uses:
      - the original clean claim,
      - a quantifier/negation-neutralized query,
      - a short keyword-focused query,
      - a contradiction-focused query when the claim contains
        a restrictive quantifier or explicit polarity cue,
   so contradictory evidence is less likely to be missed.
5. A larger candidate pool is passed to the verifier for
   sentence-level reranking.
"""

import logging

def safe_print(*args, **kwargs):
    try:
        import sys
        if sys.stdout and sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
            msg = " ".join(str(a) for a in args)
            sys.stdout.buffer.write((msg + "\n").encode("utf-8", "replace"))
        else:
            # We must use builtins.print to avoid recursion if we overrode print
            import builtins
            builtins.print(*args, **kwargs)
    except Exception:
        pass

import os
import re
import time
import concurrent.futures
from typing import Dict, List, Optional

from services.claim_extractor import extract_claims
from services.pdf_processor import (
    extract_text_from_all_pdfs,
    chunk_text,
)
from services.embedding_service import FAISSIndex
from services.verifier import (
    evaluate_and_rerank_evidence,
    _strip_citation_from_claim,
)


logger = logging.getLogger(__name__)


# ================================================================
# RETRIEVAL SETTINGS
# ================================================================

# Broad dense-retrieval candidate pools.
PRIMARY_RETRIEVAL_TOP_K = 25
EXPANDED_RETRIEVAL_TOP_K = 25
KEYWORD_RETRIEVAL_TOP_K = 30
CONTRADICTION_RETRIEVAL_TOP_K = 35

# Maximum number of unique candidates sent to sentence-level verifier.
MAX_VERIFICATION_CANDIDATES = 100



# ================================================================
# CITATION -> PAPER MATCHING
# ================================================================

# Unicode-aware surname pattern.
#
# Supports:
# Ji
# Smith
# Costa-jussà
# García
# Müller
# François

UNICODE_SURNAME = (
    r"[^\W\d_]"
    r"(?:[^\W\d_]|['’\-])*"
)


def extract_literature_review_section(text: str) -> str:
    lines = text.split('\n')
    lr_started = False
    lr_lines = []
    
    lr_headings = [
        r"^\s*(?:\d+\.?\s*)?literature\s+review\s*$",
        r"^\s*(?:\d+\.?\s*)?related\s+work\s*$",
        r"^\s*(?:\d+\.?\s*)?background\s*$",
        r"^\s*(?:\d+\.?\s*)?background\s+and\s+related\s+work\s*$"
    ]
    
    end_headings = [
        r"^\s*(?:\d+\.?\s*)?methodology\s*$",
        r"^\s*(?:\d+\.?\s*)?materials\s+and\s+methods\s*$",
        r"^\s*(?:\d+\.?\s*)?experiment[s]?\s*$",
        r"^\s*(?:\d+\.?\s*)?experimental\s+setup\s*$",
        r"^\s*(?:\d+\.?\s*)?results\s*$",
        r"^\s*(?:\d+\.?\s*)?discussion\s*$",
        r"^\s*(?:\d+\.?\s*)?conclusion[s]?\s*$",
        r"^\s*(?:\d+\.?\s*)?proposed\s+method(?:ology)?\s*$",
        r"^\s*(?:\d+\.?\s*)?method\s*$",
        r"^\s*(?:\d+\.?\s*)?references\s*$",
        r"^\s*(?:\d+\.?\s*)?bibliography\s*$"
    ]
    
    for line in lines:
        if not lr_started:
            for pattern in lr_headings:
                if re.match(pattern, line, re.IGNORECASE):
                    lr_started = True
                    break
        else:
            is_end = False
            for pattern in end_headings:
                if re.match(pattern, line, re.IGNORECASE):
                    is_end = True
                    break
            if is_end:
                break
            lr_lines.append(line)
            
    if not lr_started:
        return text
    return '\n'.join(lr_lines)

def extract_bibliography_section(text: str) -> str:
    lines = text.split('\n')
    bib_started = False
    bib_lines = []
    
    bib_headings = [
        r"^\s*(?:\d+\.?\s*)?references\s*$",
        r"^\s*(?:\d+\.?\s*)?bibliography\s*$"
    ]
    
    for line in lines:
        if not bib_started:
            for pattern in bib_headings:
                if re.match(pattern, line, re.IGNORECASE):
                    bib_started = True
                    break
        else:
            bib_lines.append(line)
            
    if not bib_started:
        return ""
    return '\n'.join(bib_lines)

def parse_bibliography_entries(bib_text: str) -> List[Dict]:
    # Strip standalone page-number lines inserted when extracting multi-page PDFs
    bib_text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", bib_text or "")

    if re.search(r"^\s*\[\d+\]\s", bib_text, re.MULTILINE):
        entries = []
        matches = list(re.finditer(r"^\s*\[(\d+)\]\s", bib_text, re.MULTILINE))
        for i, match in enumerate(matches):
            ref_num = match.group(1)
            start_pos = match.end()
            end_pos = matches[i+1].start() if i + 1 < len(matches) else len(bib_text)
            ref_content = re.sub(r"\s+", " ", bib_text[start_pos:end_pos]).strip()
            if ref_content:
                entries.append({
                    "ref_num": ref_num,
                    "ref_text": ref_content
                })
        return entries
        
    if re.search(r"^\s*\d+\.\s", bib_text, re.MULTILINE):
        entries = []
        matches = list(re.finditer(r"^\s*(\d+)\.\s", bib_text, re.MULTILINE))
        for i, match in enumerate(matches):
            ref_num = match.group(1)
            start_pos = match.end()
            end_pos = matches[i+1].start() if i + 1 < len(matches) else len(bib_text)
            ref_content = re.sub(r"\s+", " ", bib_text[start_pos:end_pos]).strip()
            if ref_content:
                entries.append({
                    "ref_num": ref_num,
                    "ref_text": ref_content
                })
        return entries
        
    refs = re.split(r"\n\s*\n", bib_text)
    entries = []
    for r in refs:
        r = re.sub(r"\s+", " ", r).strip()
        if len(r) > 20:
            entries.append({
                "ref_num": None,
                "ref_text": r
            })
    return entries

def _expand_numeric_citation(citation_text: str) -> List[str]:
    """
    Extract all reference numbers from a citation marker.

    Handles:
        [5]       -> ['5']
        [5, 7]    -> ['5', '7']
        [5, 6, 9] -> ['5', '6', '9']
        [5-7]     -> ['5', '6', '7']
        [5–7]     -> ['5', '6', '7']  (en-dash)
    """
    # Find everything inside the outer brackets
    bracket_match = re.search(r"\[([^\]]+)\]", citation_text)
    if not bracket_match:
        return []
    inner = bracket_match.group(1)

    numbers: List[str] = []
    # Split by comma first
    parts = [p.strip() for p in inner.split(",")]
    for part in parts:
        # Range: e.g. "5-7" or "5–7"
        range_match = re.match(r"^(\d+)\s*[-\u2013]\s*(\d+)$", part)
        if range_match:
            lo = int(range_match.group(1))
            hi = int(range_match.group(2))
            numbers.extend(str(n) for n in range(lo, hi + 1))
        elif re.match(r"^\d+$", part):
            numbers.append(part)
    return numbers


def resolve_citation_to_reference(
    citation_text: str,
    refs: List[Dict],
) -> Optional[Dict]:
    """
    Resolve a citation marker to the primary bibliography entry.

    For numeric citations ([5], [5,7], [5-7]) the lookup is a direct
    dictionary lookup by reference number — no fuzzy matching.

    For author-year citations ((Smith et al., 2024)) fuzzy author/year
    matching is used as a fallback.

    Returns the *primary* (first) resolved entry, with an additional key
    ``all_resolved`` containing every resolved entry for multi-number
    citations.
    """
    if not citation_text:
        return None

    # Build a fast lookup dict keyed by ref_num string
    refs_by_num: Dict[str, Dict] = {
        r["ref_num"]: r
        for r in refs
        if r.get("ref_num") is not None
    }

    # ── Numeric citation path ──────────────────────────────────────
    numbers = _expand_numeric_citation(citation_text)
    if numbers:
        resolved_all = []
        for num in numbers:
            if num in refs_by_num:
                resolved_all.append(refs_by_num[num])
                logger.info(
                    "[REFERENCE RESOLUTION] citation='%s' number=%s "
                    "reference_found=YES text=%s",
                    citation_text, num,
                    refs_by_num[num]["ref_text"][:80],
                )
            else:
                logger.info(
                    "[REFERENCE RESOLUTION] citation='%s' number=%s "
                    "reference_found=NO  reason='number not in parsed map'",
                    citation_text, num,
                )
        if resolved_all:
            primary = dict(resolved_all[0])
            primary["all_resolved"] = resolved_all
            return primary
        # All numbers missing from map
        return None

    # ── Author-year citation fallback ─────────────────────────────
    author_match = re.search(UNICODE_SURNAME, citation_text, flags=re.UNICODE)
    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", citation_text)

    author = author_match.group().lower() if author_match else None
    year = year_match.group(1) if year_match else None

    if not author:
        logger.info(
            "[REFERENCE RESOLUTION] citation='%s' reference_found=NO "
            "reason='no numeric or author pattern found'",
            citation_text,
        )
        return None

    for r in refs:
        ref_text_lower = r["ref_text"].lower()
        if author in ref_text_lower:
            if year and year in ref_text_lower:
                logger.info(
                    "[REFERENCE RESOLUTION] citation='%s' "
                    "reference_found=YES via author-year",
                    citation_text,
                )
                result = dict(r)
                result["all_resolved"] = [r]
                return result
            elif not year:
                logger.info(
                    "[REFERENCE RESOLUTION] citation='%s' "
                    "reference_found=YES via author only",
                    citation_text,
                )
                result = dict(r)
                result["all_resolved"] = [r]
                return result

    logger.info(
        "[REFERENCE RESOLUTION] citation='%s' reference_found=NO "
        "reason='author %s not matched in any reference entry'",
        citation_text, author,
    )
    return None

_REF_TITLE_STOPWORDS = {
    "a", "an", "the", "of", "for", "in", "on", "and", "or", "to", "with",
    "by", "from", "as", "into", "via", "using", "based", "towards", "is",
    "are", "not", "how", "can", "all",
}

_REF_AUTHOR_STOPWORDS = {
    "and", "et", "al", "in", "proc", "proceedings", "ed", "eds", "vol",
    "pp", "no", "online", "available", "http", "https", "doi", "arxiv",
    "conference", "journal", "workshop", "meeting", "annual", "international",
    "association", "computational", "linguistics", "empirical", "methods",
}


def _normalize_match_text(text: str) -> str:
    """Lowercase alphanumeric normalization for title/author comparison."""
    if not text:
        return ""
    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _extract_ref_title(ref_text: str) -> str:
    """Extract the paper title from a bibliography entry."""
    if not ref_text:
        return ""
    clean = re.sub(r"https?://\S+", " ", ref_text)
    clean = re.sub(r"arxiv:\s*\S+", " ", clean, flags=re.I)
    clean = re.sub(r"doi:\s*\S+", " ", clean, flags=re.I)

    # Priority 1: Quoted title (standard, smart, or guillemet quotes)
    m_quote = re.search(
        r'["\u201c\u00ab\u2018]([^"\u201c\u201d\u00ab\u00bb\u2018\u2019]{4,}?)["\u201d\u00bb\u2019]',
        clean,
    )
    if m_quote:
        return re.sub(r"\s+", " ", m_quote.group(1)).strip(" .,;:")

    # Priority 2: "Author(s): Title. Venue/Year"
    m_colon = re.match(r"^\s*[^:]{3,120}?:\s+(.+)", clean)
    if m_colon:
        rest = m_colon.group(1)
        part = re.split(
            r"\.\s+(?:In\b|Proceedings\b|Proc\.|Journal\b|Vol\.|pp\.|\(\d{4}\)|\d{4}\b)",
            rest,
            maxsplit=1,
            flags=re.I,
        )[0]
        return part.strip(" .,;:")

    # Priority 3: "Author, A., and B. Author. Title. Venue/Year"
    m_dot = re.split(r"(?<=[a-z0-9])\.\s+", clean)
    if len(m_dot) >= 2:
        cand = re.sub(r",?\s*\(?\d{4}\)?\s*$", "", m_dot[1]).strip(" .,;:")
        if len(cand.split()) >= 2:
            return cand

    return clean[:120].strip()


def _extract_ref_surnames(ref_text: str) -> List[str]:
    """
    Extract author surnames (len >= 2, excluding initials like 'P.' or 'M. J. F.')
    from a bibliography entry.
    """
    if not ref_text:
        return []

    # Take the header segment before the quoted title or colon/year
    m_quote = re.search(r'["\u201c\u00ab\u2018]', ref_text)
    if m_quote:
        header = ref_text[:m_quote.start()]
    elif ":" in ref_text[:120] and not ref_text[:120].lower().startswith("http"):
        header = ref_text[:ref_text.index(":")]
    else:
        header = re.split(r"\(\d{4}\)|\.\s+(?=[A-Z])", ref_text[:180], maxsplit=1)[0]

    header = re.sub(r"\bet\s+al\.?", " ", header, flags=re.I)
    # Remove single-letter initials like "P.", "M. J. F.", "P.-Y.", "H.-W."
    header = re.sub(r"\b[A-Z]\.(?:[-\u2013][A-Z]\.)*", " ", header)
    header = re.sub(r"\b[A-Z]\b", " ", header)

    surnames: List[str] = []
    for seg in re.split(r"[,;&]|\band\b", header, flags=re.I):
        words = re.findall(UNICODE_SURNAME, seg, flags=re.UNICODE)
        words = [
            w.lower() for w in words
            if len(w) >= 2 and w.lower() not in _REF_AUTHOR_STOPWORDS
        ]
        if words:
            surname = words[-1]
            if surname not in surnames:
                surnames.append(surname)
    return surnames


def _extract_ref_acl_id(ref_text: str) -> Optional[str]:
    """Extract ACL Anthology / D-series paper identifier from URL or text."""
    m = re.search(
        r"(?:aclanthology\.org/|anthology/)?((?:19|20)\d{2}\.[a-z0-9-]+\.\d+|[DWCNPS]\d{2}-\d{4})",
        ref_text,
        re.I,
    )
    return m.group(1).lower() if m else None


def _match_reference_to_paper(ref: Dict, metadata_dict: Dict[str, dict]) -> Optional[str]:
    ref_text = ref["ref_text"]

    doi_match = re.search(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b", ref_text, re.I)
    doi = doi_match.group(1).rstrip('.').lower() if doi_match else None

    arxiv_match = re.search(r"arxiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)", ref_text, re.I)
    if not arxiv_match:
        arxiv_match = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5}(?:v\d+)?)", ref_text, re.I)
    arxiv = arxiv_match.group(1).lower() if arxiv_match else None
    arxiv_base = re.sub(r"v\d+$", "", arxiv) if arxiv else None

    acl_id = _extract_ref_acl_id(ref_text)

    # Priority 1: Exact DOI match
    if doi:
        for filename, metadata in metadata_dict.items():
            meta_doi = (metadata.get("doi") or "").lower()
            if meta_doi and meta_doi == doi:
                logger.info(f"Matched reference to paper (Priority 1 - DOI): {filename}")
                return filename

    # Priority 2: Exact arXiv ID match (comparing base ID without vN suffix)
    if arxiv_base:
        for filename, metadata in metadata_dict.items():
            meta_arx = (metadata.get("arxiv") or "").lower()
            meta_arx_base = re.sub(r"v\d+$", "", meta_arx) if meta_arx else ""
            if meta_arx_base and meta_arx_base == arxiv_base:
                logger.info(f"Matched reference to paper (Priority 2 - arXiv): {filename}")
                return filename

    # Priority 3: Exact ACL Anthology / URL paper ID match
    if acl_id:
        for filename, metadata in metadata_dict.items():
            meta_acl = (metadata.get("acl_id") or "").lower()
            if (meta_acl and meta_acl == acl_id) or (acl_id in filename.lower()):
                logger.info(f"Matched reference to paper (Priority 3 - ACL ID): {filename}")
                return filename

    # Priority 4: Multi-signal Title + Author Surnames + Primary Year scoring
    ref_title = _extract_ref_title(ref_text)
    ref_title_norm = _normalize_match_text(ref_title)
    ref_title_tokens = {
        t for t in ref_title_norm.split()
        if len(t) >= 2 and t not in _REF_TITLE_STOPWORDS
    }

    ref_surnames = _extract_ref_surnames(ref_text)
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", ref_text)
    ref_year = int(years[-1]) if years else None

    best_filename: Optional[str] = None
    best_score = 0.0

    for filename, metadata in metadata_dict.items():
        meta_title_norm = _normalize_match_text(metadata.get("title") or "")
        meta_title_tokens = {
            t for t in meta_title_norm.split()
            if len(t) >= 2 and t not in _REF_TITLE_STOPWORDS
        }
        first_pages_norm = _normalize_match_text(metadata.get("first_pages_text") or "")

        # Title similarity
        title_score = 0.0
        if ref_title_tokens and meta_title_tokens:
            inter = ref_title_tokens & meta_title_tokens
            union = ref_title_tokens | meta_title_tokens
            jaccard = len(inter) / len(union)
            recall = len(inter) / len(ref_title_tokens)
            title_score = max(jaccard, 0.5 * jaccard + 0.5 * recall)
            if ref_title_norm and meta_title_norm and (
                ref_title_norm in meta_title_norm or meta_title_norm in ref_title_norm
            ):
                title_score = max(title_score, 0.90)
        if title_score < 0.75 and ref_title_norm and len(ref_title_tokens) >= 3:
            if f" {ref_title_norm} " in f" {first_pages_norm} ":
                title_score = max(title_score, 0.85)

        # Exact surname matching (len >= 2 only, no 1-char initial substring traps)
        meta_surnames = {
            s.lower() for s in metadata.get("author_surnames", [])
            if len(s) >= 2
        }
        header_tokens = set(first_pages_norm[:1800].split())
        author_hits = 0
        for s in ref_surnames:
            if s in meta_surnames or s in header_tokens:
                author_hits += 1
        author_score = (author_hits / len(ref_surnames)) if ref_surnames else 0.0

        # Primary publication year check
        meta_year = metadata.get("year")
        year_bonus = 0.0
        if ref_year is not None and meta_year is not None:
            if ref_year == meta_year:
                year_bonus = 0.15
            elif abs(ref_year - meta_year) == 1:
                year_bonus = 0.0
            else:
                year_bonus = -0.30

        # Combined confidence score
        combined = (0.60 * title_score) + (0.35 * author_score) + year_bonus

        # Gate against spurious weak matches
        has_strong_title = title_score >= 0.50
        has_strong_author_year = (
            author_hits >= 1
            and author_score >= 0.50
            and (year_bonus > 0 or title_score >= 0.25)
        )
        if not (has_strong_title or has_strong_author_year):
            continue

        if combined > best_score:
            best_score = combined
            best_filename = filename

    if best_filename and best_score >= 0.45:
        logger.info(
            "Matched reference to paper (Priority 4 - Metadata score=%.3f): %s",
            best_score,
            best_filename,
        )
        return best_filename

    logger.info("Matched reference to paper: None")
    return None




# ================================================================
# RETRIEVAL QUERY EXPANSION
# ================================================================

_QUERY_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "then",
    "that",
    "this",
    "these",
    "those",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "do",
    "does",
    "did",
    "can",
    "could",
    "may",
    "might",
    "will",
    "would",
    "shall",
    "should",
    "of",
    "to",
    "for",
    "from",
    "in",
    "on",
    "at",
    "by",
    "with",
    "as",
    "into",
    "through",
    "about",
    "over",
    "under",
    "between",
    "after",
    "before",
    "during",
    "without",
    "within",
    "it",
    "its",
    "their",
    "them",
    "they",
    "we",
    "our",
    "using",
    "used",
    "use",
    "only",
    "one",
    "single",
    "none",
    "no",
    "not",
    "never",
    "cannot",
    "can't",
    "unable",
}


def _build_keyword_query(
    clean_claim: str,
) -> Optional[str]:
    """
    Build a short topic-focused retrieval query.

    Example:

        "The proposed approach enables models for only one language."

    becomes approximately:

        "proposed approach enables models language"

    This query is used only for retrieval. The original claim is still
    used for NLI verification.
    """

    if not clean_claim:
        return None

    tokens = re.findall(
        r"[^\W\d_]+(?:[-’'][^\W\d_]+)*",
        clean_claim.lower(),
        flags=re.UNICODE,
    )

    content_tokens = []

    for token in tokens:
        if len(token) < 3:
            continue

        if token in _QUERY_STOPWORDS:
            continue

        if token not in content_tokens:
            content_tokens.append(token)

    # Prefer a short query so broad topical evidence is not pushed down
    # by restrictive wording from the original claim.
    keyword_tokens = content_tokens[:8]

    if len(keyword_tokens) < 2:
        return None

    return " ".join(keyword_tokens)



def _build_contradiction_query(
    clean_claim: str,
) -> Optional[str]:
    """
    Build a retrieval-only query that searches for an opposing
    quantifier/polarity while preserving the claim topic.

    Examples:

        "models for only one language"
            -> "models for many languages"

        "models for numerous languages"
            -> "models for only one language"

    IMPORTANT:
    This query is used only to retrieve candidate evidence.
    The original claim is still used for NLI verification.
    """

    if not clean_claim:
        return None

    query = re.sub(
        r"\s+",
        " ",
        clean_claim.strip(),
    )

    original = query

    # ------------------------------------------------------------
    # Restrictive singular -> plural/many
    # ------------------------------------------------------------

    if re.search(
        r"\bonly\s+(?:one|1)\b",
        query,
        flags=re.IGNORECASE,
    ):
        query = re.sub(
            r"\bonly\s+(?:one|1)\b",
            "many",
            query,
            count=1,
            flags=re.IGNORECASE,
        )

    elif re.search(
        r"\ba\s+single\b",
        query,
        flags=re.IGNORECASE,
    ):
        query = re.sub(
            r"\ba\s+single\b",
            "many",
            query,
            count=1,
            flags=re.IGNORECASE,
        )

    elif re.search(
        r"\bsingle\b",
        query,
        flags=re.IGNORECASE,
    ):
        query = re.sub(
            r"\bsingle\b",
            "multiple",
            query,
            count=1,
            flags=re.IGNORECASE,
        )

    # ------------------------------------------------------------
    # Positive multi-quantity -> restrictive singular
    # ------------------------------------------------------------

    elif re.search(
        r"\b(?:many|multiple|numerous|several|"
        r"hundreds|thousands|dozens)\b",
        query,
        flags=re.IGNORECASE,
    ):
        query = re.sub(
            r"\b(?:many|multiple|numerous|several|"
            r"hundreds|thousands|dozens)\b",
            "only one",
            query,
            count=1,
            flags=re.IGNORECASE,
        )

    # ------------------------------------------------------------
    # None/no -> some/many
    # ------------------------------------------------------------

    elif re.search(
        r"\b(?:none|no)\b",
        query,
        flags=re.IGNORECASE,
    ):
        query = re.sub(
            r"\b(?:none|no)\b",
            "many",
            query,
            count=1,
            flags=re.IGNORECASE,
        )

    # ------------------------------------------------------------
    # Explicit negation -> positive form for retrieval.
    # This does not decide contradiction; verifier.py still does.
    # ------------------------------------------------------------

    elif re.search(
        r"\b(?:not|never|cannot|can't|unable)\b",
        query,
        flags=re.IGNORECASE,
    ):
        query = re.sub(
            r"\b(?:not|never|cannot|can't|unable)\b",
            "",
            query,
            count=1,
            flags=re.IGNORECASE,
        )

    else:
        return None

    query = re.sub(
        r"\s+",
        " ",
        query,
    ).strip()

    query = re.sub(
        r"\s+([.,;:!?])",
        r"\1",
        query,
    )

    if (
        not query
        or query.lower() == original.lower()
        or len(query.split()) < 3
    ):
        return None

    return query


def _build_retrieval_queries(
    clean_claim: str,
) -> List[str]:
    """
    Build multiple retrieval queries for evidence search.

    Searches:
    1. Original claim
    2. Quantifier/negation-neutralized claim
    3. Keyword-focused topic query
    4. Contradiction-focused query when applicable

    Query expansion affects retrieval only.
    The original complete claim is still used for NLI verification.
    """

    if not clean_claim:
        return []

    original = re.sub(
        r"\s+",
        " ",
        clean_claim.strip(),
    )

    queries = [original]

    # ------------------------------------------------------------
    # Query 2 — neutralize restrictive quantities / negation
    # ------------------------------------------------------------

    expanded = original

    expanded = re.sub(
        r"\bonly\s+(?:one|1)\b",
        "",
        expanded,
        flags=re.IGNORECASE,
    )

    expanded = re.sub(
        r"\ba\s+single\b",
        "",
        expanded,
        flags=re.IGNORECASE,
    )

    expanded = re.sub(
        r"\bsingle\b",
        "",
        expanded,
        flags=re.IGNORECASE,
    )

    expanded = re.sub(
        r"\b(?:none|numerous|many|multiple|"
        r"several|hundreds|thousands|dozens)\b",
        "",
        expanded,
        flags=re.IGNORECASE,
    )

    expanded = re.sub(
        r"\b(?:not|never|cannot|can't|unable)\b",
        "",
        expanded,
        flags=re.IGNORECASE,
    )

    expanded = re.sub(
        r"\s+",
        " ",
        expanded,
    ).strip()

    expanded = re.sub(
        r"\s+([.,;:!?])",
        r"\1",
        expanded,
    )

    if (
        expanded
        and expanded.lower() != original.lower()
        and len(expanded.split()) >= 3
    ):
        queries.append(expanded)

    # ------------------------------------------------------------
    # Query 3 — short keyword/topic query
    # ------------------------------------------------------------

    keyword_query = _build_keyword_query(
        original
    )

    if keyword_query:
        existing_lower = {
            query.lower()
            for query in queries
        }

        if keyword_query.lower() not in existing_lower:
            queries.append(keyword_query)

    # ------------------------------------------------------------
    # Query 4 — contradiction-focused retrieval
    # ------------------------------------------------------------

    contradiction_query = _build_contradiction_query(
        original
    )

    if contradiction_query:
        existing_lower = {
            query.lower()
            for query in queries
        }

        if (
            contradiction_query.lower()
            not in existing_lower
        ):
            queries.append(
                contradiction_query
            )

    return queries


# ================================================================
# EVIDENCE DEDUPLICATION
# ================================================================

def _deduplicate_evidence(
    evidence_chunks: List[dict],
) -> List[dict]:
    """
    Remove duplicate evidence chunks while retaining order.
    """

    unique_evidence = []
    seen_ids = set()

    for evidence in evidence_chunks:
        chunk_id = evidence.get(
            "chunk_id"
        )

        if chunk_id:
            if chunk_id in seen_ids:
                continue

            seen_ids.add(
                chunk_id
            )

        else:
            fallback_key = (
                evidence.get("paper"),
                evidence.get("page"),
                evidence.get(
                    "chunk_text",
                    evidence.get(
                        "text",
                        "",
                    ),
                ),
            )

            if fallback_key in seen_ids:
                continue

            seen_ids.add(
                fallback_key
            )

        unique_evidence.append(
            evidence
        )

    return unique_evidence


def _retrieve_evidence(
    faiss_index: FAISSIndex,
    verification_claim: str,
    target_paper: Optional[str],
) -> List[dict]:
    """
    Retrieve a broad but controlled evidence candidate set.

    Search order:
    1. Original query
    2. Expanded/neutralized query
    3. Keyword-focused query
    4. Contradiction-focused query when applicable

    All searches remain restricted to the matched cited paper when
    target_paper is available.
    """

    queries = _build_retrieval_queries(
        verification_claim
    )

    all_candidates: List[dict] = []

    for query_index, query in enumerate(
        queries,
        start=1,
    ):

        # Identify query type by comparing against generated forms.
        original_query = queries[0]

        expanded_query = None
        keyword_query = _build_keyword_query(
            verification_claim
        )
        contradiction_query = _build_contradiction_query(
            verification_claim
        )

        if query == original_query:
            retrieval_top_k = (
                PRIMARY_RETRIEVAL_TOP_K
            )
            query_type = "original"

        elif (
            contradiction_query
            and query.lower()
            == contradiction_query.lower()
        ):
            retrieval_top_k = (
                CONTRADICTION_RETRIEVAL_TOP_K
            )
            query_type = "contradiction"

        elif (
            keyword_query
            and query.lower()
            == keyword_query.lower()
        ):
            retrieval_top_k = (
                KEYWORD_RETRIEVAL_TOP_K
            )
            query_type = "keyword"

        else:
            retrieval_top_k = (
                EXPANDED_RETRIEVAL_TOP_K
            )
            query_type = "expanded"

        logger.info(
            "Evidence retrieval query %d/%d "
            "(%s): %s",
            query_index,
            len(queries),
            query_type,
            query,
        )

        search_results = faiss_index.search(
            query_text=query,
            top_k=retrieval_top_k,
            paper_filter=target_paper,
        )

        logger.info(
            "Query %d (%s) returned %d chunks.",
            query_index,
            query_type,
            len(search_results),
        )

        # --------------------------------------------------------
        # RETRIEVAL DEBUG
        #
        # Temporary diagnostic output:
        # shows exactly which pages/chunks each retrieval query
        # returns, including contradiction-focused retrieval,
        # so we can confirm whether relevant evidence reaches
        # the verifier.
        # --------------------------------------------------------

        safe_print(
            f"\n[RETRIEVAL DEBUG] "
            f"Query {query_index}/{len(queries)} "
            f"({query_type}): {query}"
        )

        for rank, item in enumerate(
            search_results,
            start=1,
        ):
            item_text = str(
                item.get("text")
                or item.get("chunk_text")
                or ""
            ).replace("\n", " ")

            similarity = float(
                item.get(
                    "similarity_score",
                    0.0,
                )
            )
            
            try:
                safe_text = item_text[:180].encode('ascii', 'ignore').decode('ascii')
                safe_print(
                    f"  #{rank:02d} | "
                    f"page={item.get('page', '?')} | "
                    f"score={similarity:.4f} | "
                    f"text={safe_text}"
                )
            except Exception:
                pass

        all_candidates.extend(
            search_results
        )

    deduplicated = _deduplicate_evidence(
        all_candidates
    )

    # Keep a broader set for sentence-level reranking.
    deduplicated = deduplicated[
        :MAX_VERIFICATION_CANDIDATES
    ]

    logger.info(
        "Evidence retrieval produced %d "
        "unique verification candidates.",
        len(deduplicated),
    )

    return deduplicated


# ================================================================
# SUMMARY COUNTERS
# ================================================================

def _compute_summary(
    claims: List[dict],
) -> dict:
    """Build dashboard summary counts for Layer 1 and Layer 2."""

    summary = {
        "total_cited_claims":
            len(claims),

        "valid_citation_links":
            0,

        "citation_links_not_found":
            0,

        "supported":
            0,

        "partially_supported":
            0,

        "contradicted":
            0,

        "insufficient_evidence":
            0,

        "not_available":
            0,
    }

    for claim in claims:
        link_status = claim.get("citation_link_status", "LINK_NOT_FOUND")
        content_status = claim.get("content_verification_status", "NOT_AVAILABLE")

        if link_status == "LINK_VALID":
            summary["valid_citation_links"] += 1
        else:
            summary["citation_links_not_found"] += 1

        if content_status == "SUPPORTED":
            summary["supported"] += 1
        elif content_status == "PARTIALLY_SUPPORTED":
            summary["partially_supported"] += 1
        elif content_status == "CONTRADICTED":
            summary["contradicted"] += 1
        elif content_status == "INSUFFICIENT_EVIDENCE":
            summary["insufficient_evidence"] += 1
        elif content_status == "NOT_AVAILABLE":
            summary["not_available"] += 1

    return summary


# ================================================================
# INTERNAL CLAIM NORMALIZATION & COREFERENCE RESOLUTION
# ================================================================

_VOCAB_WORDS: Optional[set] = None
_BOUND_SUFFIXES = {
    "able", "ible", "ably", "ibly", "ation", "tion", "sion", "ment",
    "ness", "ity", "ities", "istic", "ical", "ize", "ise", "ization",
    "lated", "ministic", "bility",
}
_PRE_LINKING_WORDS = {
    "be", "is", "are", "was", "were", "am", "been", "being",
    "seem", "seems", "seemed", "feel", "feels", "felt", "look",
    "looks", "remain", "remains", "become", "becomes", "not", "to",
}


def _get_vocab_words() -> set:
    """Lazily collect whole-word tokens from cached local tokenizers."""
    global _VOCAB_WORDS
    if _VOCAB_WORDS is not None:
        return _VOCAB_WORDS
    words = set()
    try:
        from services.embedding_service import _get_model
        emb_model = _get_model()
        tok = getattr(emb_model, "tokenizer", None)
        if tok is not None:
            for k in tok.get_vocab().keys():
                if k.isalpha() and not k.startswith("##"):
                    words.add(k.lower())
    except Exception:
        pass
    try:
        from services.verifier import _get_nli_model
        _, nli_tok = _get_nli_model()
        if nli_tok is not None:
            for k in nli_tok.get_vocab().keys():
                if k.startswith("\u2581"):
                    w = k[1:]
                    if w.isalpha():
                        words.add(w.lower())
    except Exception:
        pass
    _VOCAB_WORDS = words
    return words


def _is_known_word(word: str, vocab: set) -> bool:
    wl = word.lower()
    if wl in vocab:
        return True
    if wl.endswith("s") and len(wl) > 3 and wl[:-1] in vocab:
        return True
    if wl.endswith("es") and len(wl) > 4 and wl[:-2] in vocab:
        return True
    return False


def _segment_concatenated_token(token: str, vocab: set) -> str:
    """
    Split abnormally long concatenated lowercase tokens (len >= 20)
    caused by missing PDF whitespace (e.g. 'techniquesanalyzemodelrationales')
    using cached tokenizer vocabulary.
    """
    if len(token) < 20 or not token.isalpha() or not token.islower() or not vocab:
        return token
    if _is_known_word(token, vocab):
        return token

    n = len(token)
    dp = [None] * (n + 1)
    dp[0] = (0.0, [])
    for i in range(n):
        if dp[i] is None:
            continue
        for j in range(i + 2, min(n, i + 25) + 1):
            sub = token[i:j]
            if _is_known_word(sub, vocab):
                score = dp[i][0] + (len(sub) ** 1.4) - (3.5 if len(sub) <= 2 else 1.5)
                if dp[j] is None or score > dp[j][0]:
                    dp[j] = (score, dp[i][1] + [sub])

    if dp[n] is not None and len(dp[n][1]) > 1:
        return " ".join(dp[n][1])
    return token


def _repair_claim_formatting(raw_text: str) -> str:
    """
    Normalize PDF/copy-paste formatting artifacts internally without altering
    negations, numbers, citations, or factual meaning:
    - Hyphenated line breaks ('develop-\\nment' -> 'development')
    - Unhyphenated line-break word splits ('deter\\nministic', 're\\nlated', 'explain\\nable')
    - Missing whitespace around acronyms/long runs ('AItechniquesanalyzemodelrationales')
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\u00ad", "")
    # Repair hyphenated line breaks
    text = re.sub(r"([A-Za-z]+)[-\u2010\u2011]\s*\n\s*([A-Za-z]+)", r"\1\2", text)

    vocab = _get_vocab_words()

    # Repair words broken across a single newline without a hyphen
    def _join_newline_split(m):
        prefix_ctx = m.group(1) or ""
        w1 = m.group(2)
        w2 = m.group(3)
        joined = w1 + w2
        if vocab:
            w2_known = w2.lower() in vocab
            joined_known = _is_known_word(joined, vocab)
            if not w2_known and joined_known:
                return prefix_ctx + joined
            if w2.lower() in _BOUND_SUFFIXES and (
                joined_known or prefix_ctx.strip().lower() not in _PRE_LINKING_WORDS
            ):
                return prefix_ctx + joined
        else:
            if w2.lower() in _BOUND_SUFFIXES and prefix_ctx.strip().lower() not in _PRE_LINKING_WORDS:
                return prefix_ctx + joined
        return m.group(0)

    text = re.sub(
        r"(\b[A-Za-z]+\s+)?\b([a-z]{2,})\s*\n\s*([a-z]{2,})\b",
        _join_newline_split,
        text,
    )

    # Collapse newlines and extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Split acronym-to-lowercase joins (e.g. "AItechniques..." -> "AI techniques...")
    # Do not split short TitleCase/camelCase framework names like GraphEval or SelfCheckGPT.
    text = re.sub(r"\b([A-Z]{2,})([a-z]{3,})", r"\1 \2", text)

    # Segment abnormally long concatenated lowercase tokens (len >= 20)
    if vocab:
        text = re.sub(
            r"\b[a-z]{20,}\b",
            lambda m: _segment_concatenated_token(m.group(0), vocab),
            text,
        )

    return re.sub(r"\s+", " ", text).strip()


_ANAPHORIC_SUBJECT_PATTERNS = [
    (re.compile(r"^(?:These|Such)\s+(?:methods|approaches|techniques|systems|frameworks|models|tools)\b", re.I), "subject"),
    (re.compile(r"^(?:This|The)\s+(?:method|approach|technique|system|framework|model|tool|work)\b", re.I), "subject"),
    (re.compile(r"^They\b"), "subject"),
    (re.compile(r"^It\b"), "subject"),
    (re.compile(r"^Its\b"), "possessive"),
    (re.compile(r"^Their\b"), "possessive"),
]

_MAIN_VERB_BOUNDARY = re.compile(
    r"\s+(?:represents?|is|are|was|were|converts?|translates?|uses?|utilizes?|"
    r"introduces?|presents?|proposes?|provides?|enables?|offers?|shows?|"
    r"demonstrates?|aims?|focuses?|evaluates?|operates?|combines?|integrates?|"
    r"builds?|creates?|handles?|supports?|addresses?|allows?|reduces?|improves?|"
    r"relies?|rely|have|has|can|may|might|will)\b",
    re.I,
)


def _extract_antecedent_np(prev_sentence: str) -> Optional[str]:
    """Extract the leading salient noun phrase from the preceding sentence."""
    if not prev_sentence:
        return None
    clean_prev = _strip_citation_from_claim(
        _repair_claim_formatting(prev_sentence), None
    )
    # Trim any leading section title if glued (e.g. "Literature Review ...")
    m = _MAIN_VERB_BOUNDARY.search(clean_prev)
    if not m:
        return None
    subj = clean_prev[:m.start()].strip(" ,.;:")
    if not subj or len(subj.split()) > 8 or len(subj) < 2:
        return None
    # Skip if the previous sentence itself starts with an unresolved pronoun
    if re.match(r"^(?:It|Its|They|Their|This|These|Such)\b", subj, re.I):
        return None
    return subj


def _resolve_coreference_and_attribution(
    clean_claim: str,
    context_prev_sentence: Optional[str],
) -> str:
    """
    Resolve leading anaphoric references (e.g. 'It', 'These methods') using
    the immediately preceding sentence in the same paragraph, and remove
    self-referential author-attribution phrases ('work by Hase et al.')
    that do not appear literally inside the cited paper itself.
    """
    resolved = clean_claim.strip()

    # Strip self-referential author-attribution phrases such as
    # "Belief graph work by Hase et al. shows ..." -> "Belief graph work shows ..."
    resolved = re.sub(
        rf"\s+by\s+{UNICODE_SURNAME}(?:\s+et\s+al\.?|\s+(?:and|&)\s+{UNICODE_SURNAME})?(?=\s)",
        "",
        resolved,
        flags=re.UNICODE,
    )
    resolved = re.sub(r"\s+", " ", resolved).strip()

    if context_prev_sentence:
        antecedent = _extract_antecedent_np(context_prev_sentence)
        if antecedent:
            for pat, kind in _ANAPHORIC_SUBJECT_PATTERNS:
                if pat.search(resolved):
                    if kind == "possessive":
                        repl = f"{antecedent}'s"
                    else:
                        repl = antecedent
                    resolved = pat.sub(repl, resolved, count=1)
                    break

    return resolved


def _extract_bibliography_from_uploaded_papers(
    pages: List[dict],
    lr_text: str,
    claims: List[dict],
) -> List[Dict]:
    """
    Fallback when the input text contains citations (e.g. [5]) but no
    References section: locate the uploaded main paper whose body overlaps
    with the literature review and parse its References section.
    """
    if not pages or not claims:
        return []

    by_paper: Dict[str, List[dict]] = {}
    for p in pages:
        by_paper.setdefault(p["paper"], []).append(p)

    lr_norm = _normalize_match_text(lr_text)
    lr_words = lr_norm.split()
    if len(lr_words) < 6:
        return []
    lr_ngrams = {
        " ".join(lr_words[i:i + 4])
        for i in range(len(lr_words) - 3)
    }

    best_entries: List[Dict] = []
    best_score = 0.0

    for paper_name, paper_pages in by_paper.items():
        paper_pages_sorted = sorted(paper_pages, key=lambda x: x["page"])
        full_text = "\n".join(p["text"] for p in paper_pages_sorted)
        bib_sec = extract_bibliography_section(full_text)
        if not bib_sec:
            continue
        entries = parse_bibliography_entries(bib_sec)
        if not entries:
            continue

        # Measure how well this PDF's body text matches the input literature review
        body_text = full_text[: max(0, len(full_text) - len(bib_sec))]
        body_norm = _normalize_match_text(body_text)
        hits = sum(1 for ng in lr_ngrams if ng in body_norm)
        overlap = hits / len(lr_ngrams) if lr_ngrams else 0.0

        # Also count how many claim citation numbers resolve in this bibliography
        resolved_count = sum(
            1 for c in claims
            if resolve_citation_to_reference(c.get("citation_text"), entries) is not None
        )
        if overlap >= 0.20 and resolved_count > 0:
            score = overlap + (0.05 * resolved_count)
            if score > best_score:
                best_score = score
                best_entries = entries
                logger.info(
                    "Extracted fallback bibliography (%d entries, overlap=%.2f) from main paper '%s'.",
                    len(entries),
                    overlap,
                    paper_name,
                )

    return best_entries


# ================================================================
# MAIN ANALYSIS PIPELINE
# ================================================================

# ----------------------------------------------------------------
# Per-claim worker (called concurrently via ThreadPoolExecutor)
# ----------------------------------------------------------------

def _process_single_claim(
    claim: dict,
    bibliography_entries: List[Dict],
    metadata_dict: Dict,
    faiss_index,
    top_k: int,
) -> dict:
    """
    Process a single claim through the full verification pipeline.

    This function is safe to call from multiple threads sharing the
    same loaded NLI model — PyTorch inference under torch.no_grad()
    is thread-safe for read-only model weights.
    """
    claim_id = claim.get("claim_id")
    claim_text = claim.get("claim_text", "")
    raw_claim_text = claim.get("raw_claim_text") or claim_text
    context_prev_sentence = claim.get("context_prev_sentence")
    citation_text = claim.get("citation_text")

    # 5A — Match citation to reference paper(s)
    resolved_ref = resolve_citation_to_reference(citation_text, bibliography_entries)
    reference_entry_found = resolved_ref is not None
    target_papers: List[str] = []
    if resolved_ref:
        all_resolved = resolved_ref.get("all_resolved") or [resolved_ref]
        for ref_item in all_resolved:
            matched_fn = _match_reference_to_paper(ref_item, metadata_dict)
            if matched_fn and matched_fn not in target_papers:
                target_papers.append(matched_fn)
    target_paper = target_papers[0] if target_papers else None

    safe_print(
        f"\n[REFERENCE RESOLUTION]"
        f"\n  claim_id         : {claim_id}"
        f"\n  citation_marker  : {citation_text}"
        f"\n  parsed_numbers   : {_expand_numeric_citation(citation_text or '')}"
        f"\n  reference_found  : {'YES' if reference_entry_found else 'NO'}"
    )
    if resolved_ref:
        safe_print(
            f"  resolved_ref_num : {resolved_ref.get('ref_num')}"
            f"\n  resolved_text    : {resolved_ref.get('ref_text', '')[:100]}"
            f"\n  cited_paper_matched : {'YES — ' + ', '.join(target_papers) if target_papers else 'NO (PDF not uploaded)'}"
        )
    else:
        safe_print(
            f"  reason           : citation marker not in parsed bibliography"
        )

    # 5B — Normalize formatting, strip citation, and resolve context internally
    repaired_claim = _repair_claim_formatting(raw_claim_text)
    clean_claim = (
        _strip_citation_from_claim(repaired_claim, citation_text)
    ).strip()
    verification_claim = _resolve_coreference_and_attribution(
        clean_claim,
        context_prev_sentence,
    )

    safe_print(
        "\n[VERIFY] " "========================================"
    )
    safe_print(f"[VERIFY] Claim ID: {claim_id}")
    safe_print(f"[VERIFY] Original claim: {claim_text}")
    safe_print(f"[VERIFY] Citation: {citation_text}")
    safe_print(f"[VERIFY] Matched paper: {target_paper}")
    safe_print(f"[VERIFY] NLI verification claim: {verification_claim}")

    # 5C — Show retrieval queries
    retrieval_queries = _build_retrieval_queries(verification_claim)
    safe_print("[VERIFY] Retrieval queries:")
    for qi, q in enumerate(retrieval_queries, start=1):
        safe_print(f"    Q{qi}: {q}")
    safe_print("[VERIFY] " "========================================")

    # 5D — Retrieve candidate evidence strictly from matched paper(s)
    if target_papers:
        if len(target_papers) == 1:
            raw_evidence = _retrieve_evidence(
                faiss_index=faiss_index,
                verification_claim=verification_claim,
                target_paper=target_papers[0],
            )
        else:
            merged_raw = []
            for tp in target_papers:
                merged_raw.extend(
                    _retrieve_evidence(
                        faiss_index=faiss_index,
                        verification_claim=verification_claim,
                        target_paper=tp,
                    )
                )
            raw_evidence = _deduplicate_evidence(merged_raw)[:MAX_VERIFICATION_CANDIDATES]
    else:
        raw_evidence = []
        logger.info("Skipping retrieval: no matched target paper.")

    logger.info(
        "Retrieved %d unique candidate chunks for claim %s.",
        len(raw_evidence),
        claim_id,
    )

    # 5E — Sentence-level NLI reranking
    (
        verification_result,
        selected_evidence,
    ) = evaluate_and_rerank_evidence(
        subclaim_text=verification_claim,
        raw_evidence=raw_evidence,
        target_paper=target_paper,
        top_k=max(top_k, 3),
    )

    hallucination_status = verification_result.get(
        "hallucination_status", "INSUFFICIENT_EVIDENCE"
    )
    hallucination_confidence = verification_result.get(
        "hallucination_confidence", 0.0
    )
    hallucination_reason = verification_result.get(
        "hallucination_reason",
        "Unable to determine claim verification status.",
    )

    safe_print(
        f"[VERIFY RESULT] {claim_id} -> "
        f"{hallucination_status} ({hallucination_confidence:.4f})"
    )

    # 5F — Deduplicate selected evidence
    unique_evidence = _deduplicate_evidence(selected_evidence)

    # 5G — Citation link / content status
    citation_link_status = "LINK_VALID" if reference_entry_found else "LINK_NOT_FOUND"
    content_verification_status = (
        hallucination_status if target_paper else "NOT_AVAILABLE"
    )

    # 5H — Build final claim result
    return {
        "claim_id": claim_id,
        "claim_text": claim_text,
        "citation_text": citation_text,
        "resolved_reference": resolved_ref.get("ref_text") if resolved_ref else None,
        "resolved_reference_number": resolved_ref.get("ref_num") if resolved_ref else None,
        "reference_entry_found": reference_entry_found,
        "cited_paper_matched": target_paper is not None,
        "citation_link_status": citation_link_status,
        "content_verification_status": content_verification_status,
        "hallucination_confidence": hallucination_confidence,
        "hallucination_reason": (
            hallucination_reason if target_paper
            else "The actual cited reference paper was not uploaded."
        ),
        "evidence": unique_evidence[:max(top_k, 3)],
    }


# ================================================================
# MODULE-LEVEL CACHE FOR FAISS INDEX & EXTRACTED PDF CHUNKS
# ================================================================


_pdf_cache: dict = {
    "fingerprint": None,
    "pages": None,
    "metadata_dict": None,
    "chunks": None,
    "faiss_index": None,
}


def _get_uploads_fingerprint(
    uploads_dir: str,
    paper_filenames: Optional[List[str]] = None,
):
    """
    Compute a fingerprint for the selected uploaded PDFs based on
    file names, sizes, and modification timestamps.
    """
    try:
        if not os.path.exists(uploads_dir):
            return None
        if paper_filenames is not None:
            pdf_files = sorted(
                f
                for f in set(paper_filenames)
                if isinstance(f, str)
                and f.lower().endswith(".pdf")
                and not f.startswith(".")
                and os.path.isfile(os.path.join(uploads_dir, f))
            )
        else:
            pdf_files = sorted(
                f
                for f in os.listdir(uploads_dir)
                if f.lower().endswith(".pdf")
                and not f.startswith(".")
                and os.path.isfile(os.path.join(uploads_dir, f))
            )
        return (
            "DEDUP_V2",
            tuple(
                (
                    f,
                    os.path.getsize(os.path.join(uploads_dir, f)),
                    os.path.getmtime(os.path.join(uploads_dir, f)),
                )
                for f in pdf_files
            ),
        )
    except Exception:
        return None


def _load_disk_cache(uploads_dir: str, fingerprint):
    """Try loading cached FAISS index and chunks from disk."""
    try:
        import pickle
        import faiss

        cache_dir = os.path.join(uploads_dir, ".faiss_cache")
        fp_path = os.path.join(cache_dir, "fingerprint.pkl")
        index_path = os.path.join(cache_dir, "index.faiss")
        data_path = os.path.join(cache_dir, "data.pkl")

        if (
            not os.path.exists(fp_path)
            or not os.path.exists(index_path)
            or not os.path.exists(data_path)
        ):
            return False

        with open(fp_path, "rb") as f:
            cached_fp = pickle.load(f)

        if cached_fp != fingerprint:
            return False

        faiss_raw_index = faiss.read_index(index_path)
        with open(data_path, "rb") as f:
            data = pickle.load(f)

        faiss_index = FAISSIndex()
        faiss_index.index = faiss_raw_index
        faiss_index.chunks = data["chunks"]

        _pdf_cache["fingerprint"] = fingerprint
        _pdf_cache["pages"] = data["pages"]
        _pdf_cache["metadata_dict"] = data["metadata_dict"]
        _pdf_cache["chunks"] = data["chunks"]
        _pdf_cache["faiss_index"] = faiss_index
        logger.info("Loaded cached FAISS index from disk (%s).", cache_dir)
        return True
    except Exception as exc:
        logger.warning("Failed to load disk cache: %s", exc)
        return False


def _save_disk_cache(uploads_dir: str, fingerprint, pages, metadata_dict, chunks, faiss_index):
    """Save FAISS index and chunks to disk for instant restart persistence."""
    try:
        import pickle
        import faiss

        cache_dir = os.path.join(uploads_dir, ".faiss_cache")
        os.makedirs(cache_dir, exist_ok=True)

        faiss.write_index(faiss_index.index, os.path.join(cache_dir, "index.faiss"))
        with open(os.path.join(cache_dir, "fingerprint.pkl"), "wb") as f:
            pickle.dump(fingerprint, f)
        with open(os.path.join(cache_dir, "data.pkl"), "wb") as f:
            pickle.dump(
                {
                    "pages": pages,
                    "metadata_dict": metadata_dict,
                    "chunks": chunks,
                },
                f,
            )
        logger.info("Saved FAISS index cache to disk (%s).", cache_dir)
    except Exception as exc:
        logger.warning("Failed to save disk cache: %s", exc)


def run_analysis_pipeline(
    literature_review: str,
    uploads_dir: str,
    top_k: int = 3,
    paper_filenames: Optional[List[str]] = None,
) -> dict:
    """
    Run the complete PP1 verification pipeline.
    """

    start_time = time.time()

    # ============================================================
    # STEP 1 — Extract claims
    # ============================================================

    lr_text = extract_literature_review_section(literature_review)
    bib_text = extract_bibliography_section(literature_review)
    bibliography_entries = parse_bibliography_entries(bib_text)
    
    logger.info(f"Extracted {len(bibliography_entries)} bibliography entries from main paper text.")

    claims = extract_claims(
        lr_text
    )

    if not claims:
        empty_summary = {
            "total_cited_claims": 0,
            "valid_citation_links": 0,
            "citation_links_not_found": 0,
            "supported": 0,
            "partially_supported": 0,
            "contradicted": 0,
            "insufficient_evidence": 0,
            "not_available": 0,
        }

        return {
            "status":
                "completed",

            "total_claims":
                0,

            "total_chunks_indexed":
                0,

            "total_papers_processed":
                0,

            "processing_time_seconds":
                round(
                    time.time()
                    - start_time,
                    2,
                ),

            "summary":
                empty_summary,

            "claims":
                [],
        }

    # ============================================================
    # STEP 2, 3, 4 — Extract PDF text, Chunking, and FAISS Index
    # (Cached: reuses existing index if selected PDFs have not changed)
    # ============================================================

    uploads_fp = _get_uploads_fingerprint(uploads_dir, paper_filenames=paper_filenames)

    # 1. Check in-memory cache
    cache_hit = (
        uploads_fp is not None
        and _pdf_cache.get("fingerprint") == uploads_fp
        and _pdf_cache.get("faiss_index") is not None
        and _pdf_cache.get("pages")
    )

    # 2. Check disk cache if in-memory missed
    if not cache_hit and uploads_fp is not None:
        cache_hit = _load_disk_cache(uploads_dir, uploads_fp)

    if cache_hit:
        pages = _pdf_cache["pages"]
        metadata_dict = _pdf_cache["metadata_dict"]
        chunks = _pdf_cache["chunks"]
        faiss_index = _pdf_cache["faiss_index"]
        total_indexed = faiss_index.index.ntotal if faiss_index.index else len(chunks)
        logger.info(
            "Reusing cached FAISS index (%d chunks from %d papers).",
            total_indexed,
            len(metadata_dict),
        )
    else:
        pages, metadata_dict = (
            extract_text_from_all_pdfs(
                uploads_dir,
                paper_filenames=paper_filenames,
            )
        )

        if not pages:
            no_pdf_results = []

            for claim in claims:
                citation_text = claim.get(
                    "citation_text"
                )

                resolved_ref = resolve_citation_to_reference(citation_text, bibliography_entries)
                reference_entry_found = resolved_ref is not None

                no_pdf_results.append(
                    {
                        "claim_id":
                            claim["claim_id"],

                        "claim_text":
                            claim["claim_text"],

                        "citation_text":
                            citation_text,

                        "resolved_reference":
                            resolved_ref.get("ref_text") if resolved_ref else None,

                        "resolved_reference_number":
                            resolved_ref.get("ref_num") if resolved_ref else None,

                        "reference_entry_found":
                            reference_entry_found,

                        "cited_paper_matched":
                            False,

                        "citation_link_status":
                            "LINK_VALID" if reference_entry_found else "LINK_NOT_FOUND",

                        "content_verification_status":
                            "NOT_AVAILABLE",

                        "hallucination_confidence":
                            0.0,

                        "hallucination_reason":
                            "No readable text could be extracted from the uploaded PDFs.",

                        "evidence":
                            [],
                    }
                )

            return {
                "status":
                    "completed",

                "total_claims":
                    len(no_pdf_results),

                "total_chunks_indexed":
                    0,

                "total_papers_processed":
                    0,

                "processing_time_seconds":
                    round(
                        time.time()
                        - start_time,
                        2,
                    ),

                "summary":
                    _compute_summary(
                        no_pdf_results
                    ),

                "claims":
                    no_pdf_results,
            }

        chunks = chunk_text(
            pages,
            sentences_per_chunk=4,
            overlap_sentences=1,
        )

        faiss_index = FAISSIndex()
        total_indexed = faiss_index.build(chunks)

        # Store in module-level cache for instant reuse
        _pdf_cache["fingerprint"] = uploads_fp
        _pdf_cache["pages"] = pages
        _pdf_cache["metadata_dict"] = metadata_dict
        _pdf_cache["chunks"] = chunks
        _pdf_cache["faiss_index"] = faiss_index

        # Also persist to disk cache
        if uploads_fp is not None:
            _save_disk_cache(
                uploads_dir,
                uploads_fp,
                pages,
                metadata_dict,
                chunks,
                faiss_index,
            )

        logger.info(
            "FAISS index built and cached with %d chunks.",
            total_indexed,
        )

    # Fallback: if input text omitted the References section, extract it from
    # the uploaded main paper whose body matches the literature review.
    if not bibliography_entries and pages:
        bibliography_entries = _extract_bibliography_from_uploaded_papers(
            pages=pages,
            lr_text=lr_text,
            claims=claims,
        )

    # Pre-warm shared vocabulary / NLI model before parallel workers start
    _get_vocab_words()

    # ============================================================
    # STEP 5 — Verify every complete claim (parallel)
    # ============================================================

    # Use up to 4 parallel workers.  More workers help when multiple
    # claims map to different target papers, since FAISS search and
    # lexical pre-processing are CPU-bound but independent per claim.
    # NLI inference (torch.no_grad()) is thread-safe for a shared,
    # eval()-mode model — multiple threads can call forward() safely
    # because no weights are updated.
    MAX_WORKERS = min(4, len(claims))

    futures_map = {}  # future -> original claim index

    results_by_index = {}

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:
        for idx, claim in enumerate(claims):
            future = executor.submit(
                _process_single_claim,
                claim,
                bibliography_entries,
                metadata_dict,
                faiss_index,
                top_k,
            )
            futures_map[future] = idx

        for future in concurrent.futures.as_completed(futures_map):
            idx = futures_map[future]
            try:
                result = future.result()
            except Exception as exc:
                logger.exception(
                    "Claim processing failed for index %d: %s",
                    idx,
                    exc,
                )
                # Produce a safe fallback result so one failed claim
                # does not abort the whole pipeline.
                claim = claims[idx]
                result = {
                    "claim_id": claim.get("claim_id"),
                    "claim_text": claim.get("claim_text", ""),
                    "citation_text": claim.get("citation_text"),
                    "resolved_reference": None,
                    "resolved_reference_number": None,
                    "reference_entry_found": False,
                    "cited_paper_matched": False,
                    "citation_link_status": "LINK_NOT_FOUND",
                    "content_verification_status": "NOT_AVAILABLE",
                    "hallucination_confidence": 0.0,
                    "hallucination_reason": f"Claim processing error: {exc}",
                    "evidence": [],
                }
            results_by_index[idx] = result

    # Restore original claim order.
    results = [
        results_by_index[i]
        for i in range(len(claims))
        if i in results_by_index
    ]

    # ============================================================
    # STEP 6 — Final response
    # ============================================================

    elapsed = round(
        time.time()
        - start_time,
        2,
    )

    final_response = {
        "status":
            "completed",

        "total_claims":
            len(results),

        "total_chunks_indexed":
            total_indexed,

        "total_papers_processed":
            len(
                metadata_dict
            ),

        "processing_time_seconds":
            elapsed,

        "summary":
            _compute_summary(
                results
            ),

        "claims":
            results,
    }

    logger.info(
        "Analysis completed: "
        "%d claims, %d papers, %d chunks, %.2fs",
        len(results),
        len(metadata_dict),
        total_indexed,
        elapsed,
    )

    return final_response
