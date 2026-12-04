from pathosearch.generation import describe, evidence, prompt_for


def test_evidence_skips_empty_captions():
    rows = [{'id': 'a', 'caption': ''}, {'id': 'b', 'caption': 'Glandular tissue', 'source': 'ARCH'}]
    assert len(evidence(rows)) == 1


def test_extract_description(monkeypatch):
    monkeypatch.delenv('PATHO_GENERATION_MODEL', raising=False)
    from pathosearch.generation import generator
    generator.cache_clear()
    result = describe('glands', [{'id': 'b', 'caption': 'Glandular tissue', 'source': 'ARCH'}])
    assert result['method'] == 'extractive'
    assert result['references'][0]['id'] == 'b'


def test_prompt_has_citations():
    value = prompt_for('query', [{'id': 'b', 'caption': 'Tissue', 'source': 'ARCH'}])
    assert '[1]' in value
