import live_check


def test_public_corpus_is_available_without_private_docs():
    assert live_check._repo_root() is not None
    t = live_check.corpus(200)
    assert len(t) == 200 and t.strip()
    assert "PD-SPLIT-DESIGN" not in t
