from pathosearch.retrieval import fuse, assess


def test_fusion_prefers_shared_result():
    images = [{'id': 'a', 'score': 0.9}, {'id': 'b', 'score': 0.8}]
    texts = [{'id': 'a', 'score': 0.7}, {'id': 'c', 'score': 0.6}]
    assert fuse(images, texts)[0]['id'] == 'a'


def test_assessment_empty():
    assert assess([])['accepted'] is False


def test_assessment_threshold():
    assert assess([{'score': 0.8}], min_score=0.5)['accepted'] is True
