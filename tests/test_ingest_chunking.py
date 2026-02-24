from scripts.ingest_sample_docs import chunk_text_by_section, split_sections


def test_split_sections_by_heading_and_colon():
    text = """
Claims Process Guide
Step 1: Submit incident details.
Step 2: Upload documents.

Required Documents:
- ID card
- Photos
"""
    sections = split_sections(text)
    assert len(sections) >= 1
    assert any("Required Documents" in s[0] for s in sections)


def test_chunk_text_by_section_keeps_semantic_grouping():
    text = """
Step 1: Submit incident details, policy ID, and contact information.
Step 2: Upload required documents such as photos and report.
Step 3: Wait for adjuster review.
"""
    chunks = chunk_text_by_section(text, target_size=90)
    assert len(chunks) >= 2
    assert all("text" in c and "section_title" in c for c in chunks)

