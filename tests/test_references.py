"""Tests for ingestion/references.py — splitting a reference list.

The hard case is not "find the numbers". It is "find the numbers that are
actually the list", with citations, page furniture and a spilled heading in
the way. Most of what follows is that.
"""

from __future__ import annotations

import pytest

from ingestion.references import (
    MIN_REFERENCE_CHARS,
    join_reference_chunks,
    split_references,
)

NUMBERED = """\
[1] K. Lee, M.-W. Chang, and K. Toutanova, "Latent retrieval for weakly
supervised open domain question answering," in ACL, 2019, pp. 6086-6096.
[2] V. Karpukhin, B. Oguz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen, and
W. Yih, "Dense passage retrieval for open-domain question answering," in
EMNLP, 2020.
[3] P. Lewis, E. Perez, A. Piktus, et al., "Retrieval-augmented generation
for knowledge-intensive NLP tasks," in NeurIPS, 2020.
"""

AUTHOR_YEAR = """\
Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D.,
and Yih, W. (2020). Dense passage retrieval for open-domain question
answering. EMNLP 2020.
Lewis, P., Perez, E., Piktus, A., Petroni, F., and Karpukhin, V. (2020).
Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS.
"""


def test_a_numbered_list_gives_one_string_per_entry():
    entries = split_references(NUMBERED)
    assert len(entries) == 3
    assert entries[0].startswith("K. Lee")
    assert entries[1].startswith("V. Karpukhin")
    assert entries[2].startswith("P. Lewis")


def test_the_marker_is_not_part_of_the_entry():
    for entry in split_references(NUMBERED):
        assert not entry.startswith("[")


def test_an_entry_broken_across_lines_comes_back_whole():
    """Entry 2 runs over three lines in the PDF. It is one reference."""
    entries = split_references(NUMBERED)
    assert "EMNLP, 2020." in entries[1]
    assert "W. Yih" in entries[1]
    assert "\n" not in entries[1]


def test_a_citation_inside_an_entry_does_not_split_it():
    """'[1]' quoted inside entry 2 does not continue the 1, 2, 3 sequence.

    This is the case that makes a naive split-on-every-marker useless: it
    would report four references where there are two.
    """
    text = (
        "[1] A. Author, \"A first paper,\" in ACL, 2019.\n"
        "[2] B. Writer, \"A second paper, building on the method of\n"
        "[1] and extending it to longer documents,\" in EMNLP, 2020.\n"
    )
    entries = split_references(text)
    assert len(entries) == 2
    assert "extending it to longer documents" in entries[1]


def test_numbers_that_are_not_a_list_are_left_alone():
    """Page furniture that happens to start with a number is not a list."""
    text = (
        "3. Results were mixed across the four datasets we tried.\n"
        "17. The remaining gap is discussed in the next section.\n"
    )
    assert split_references(text) == []


def test_the_dot_style_marker_works_too():
    text = (
        "1. A. Author, \"A first paper,\" in ACL, 2019.\n"
        "2. B. Writer, \"A second paper,\" in EMNLP, 2020.\n"
        "3. C. Third, \"A third paper,\" in NAACL, 2021.\n"
    )
    entries = split_references(text)
    assert len(entries) == 3
    assert entries[0].startswith("A. Author")


def test_a_leading_heading_is_dropped():
    for heading in ("References", "REFERENCES", "Bibliography", "7. References"):
        entries = split_references(heading + "\n" + NUMBERED)
        assert len(entries) == 3
        assert "eferences" not in entries[0]


def test_a_word_hyphenated_across_a_line_break_is_rejoined():
    text = (
        "[1] P. Lewis et al., \"Retrieval-\n"
        "Augmented generation for knowledge-intensive tasks,\" NeurIPS, 2020.\n"
        "[2] V. Karpukhin et al., \"Dense passage retrieval,\" EMNLP, 2020.\n"
    )
    entries = split_references(text)
    assert "RetrievalAugmented" in entries[0] or "Retrieval-Augmented" in entries[0]
    assert "Retrieval-\n" not in entries[0]


def test_author_year_style_splits_without_markers():
    entries = split_references(AUTHOR_YEAR)
    assert len(entries) == 2
    assert entries[0].startswith("Karpukhin")
    assert entries[1].startswith("Lewis")


def test_blank_separated_entries_are_split_on_the_blank_lines():
    text = "Karpukhin, V. (2020). Dense passage retrieval. EMNLP.\n\n" \
           "Lewis, P. (2020). Retrieval-augmented generation. NeurIPS.\n\n" \
           "Lee, K. (2019). Latent retrieval for weak supervision. ACL.\n"
    assert len(split_references(text)) == 3


def test_a_list_that_restarts_keeps_the_first_run():
    """An appendix with its own numbering must not replace the main list."""
    text = NUMBERED + "[1] Z. Appendix, \"A later note,\" in a workshop, 2021.\n"
    entries = split_references(text)
    assert len(entries) == 3
    assert entries[0].startswith("K. Lee")


def test_short_fragments_are_not_references():
    text = "[1] ibid.\n[2] V. Karpukhin et al., \"Dense passage retrieval,\" EMNLP, 2020.\n"
    entries = split_references(text)
    assert len(entries) == 1
    assert all(len(e) >= MIN_REFERENCE_CHARS for e in entries)


@pytest.mark.parametrize("text", ["", "   ", "\n\n", None])
def test_nothing_in_gives_nothing_out(text):
    """Member 2 gets an empty list, never an exception."""
    assert split_references(text) == []


def test_chunks_are_joined_on_line_breaks_not_spaces():
    """The marker test reads line starts, so the joint must be a newline."""
    joined = join_reference_chunks(["[1] A. Author, ACL, 2019.", "[2] B. Writer, EMNLP, 2020."])
    assert joined.count("\n") == 1
    assert len(split_references(joined)) == 2


def test_empty_chunks_are_dropped_before_joining():
    joined = join_reference_chunks(["[1] A. Author, ACL 2019.", "", "   "])
    assert joined == "[1] A. Author, ACL 2019."


def test_an_entry_split_across_two_chunks_is_put_back_together():
    """Chunking cuts where the size ran out, which is usually mid-entry."""
    chunks = [
        "[1] K. Lee and K. Toutanova, \"Latent retrieval for weakly",
        "supervised open domain question answering,\" ACL, 2019.\n"
        "[2] V. Karpukhin et al., \"Dense passage retrieval,\" EMNLP, 2020.",
    ]
    entries = split_references(join_reference_chunks(chunks))
    assert len(entries) == 2
    assert "open domain question answering" in entries[0]


def test_one_entry_carrying_three_years_means_the_split_failed():
    """A single 'reference' with three years is three references stuck together.

    Reporting it as one would hand Member 2 a string no lookup can resolve,
    which his service would score as fake. Empty is the honest answer.
    """
    text = (
        "Karpukhin V. Dense passage retrieval. EMNLP 2020. "
        "Lewis P. Retrieval-augmented generation. NeurIPS 2020. "
        "Lee K. Latent retrieval. ACL 2019."
    )
    assert split_references(text) == []
