"""Items leave the photo index without the others being read again. Uses the real index with a
stand-in for the AI model. Skipped where faiss is not installed.
Run: python -m pytest test_photo_index.py"""
import sys
import types

import pytest

faiss = pytest.importorskip("faiss")
np = pytest.importorskip("numpy")


@pytest.fixture
def matcher(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "torch.nn", types.ModuleType("torch.nn"))
    monkeypatch.setitem(sys.modules, "torch.nn.functional", types.ModuleType("torch.nn.functional"))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(SiglipProcessor=None, SiglipModel=None))
    monkeypatch.delitem(sys.modules, "matcher_siglip", raising=False)
    import matcher_siglip

    class Matcher(matcher_siglip.LostAndFoundMatcher):
        def __init__(self):
            import threading
            self.lock = threading.RLock()
            self.index, self.metadata, self.color_hists = matcher_siglip.new_index(), [], {}
            self.weights = dict(matcher_siglip.DEFAULT_HYBRID_WEIGHTS)
            self.read = []

        def get_text_embedding_multi(self, text):
            self.read.append(text)
            emb = np.zeros((1, 768), dtype="float32")
            emb[0, sum(map(ord, text)) % 768] = 1
            return emb

    yield Matcher()
    sys.modules.pop("matcher_siglip", None)


def add(matcher, *words):
    for word in words:
        matcher.add_found_item(None, "Library", "x", word)
        matcher.metadata[-1]["status"] = "held"
    return [i["filename"] for i in matcher.metadata]


def found(matcher, word):
    best = matcher.hybrid_search(text_query=word)
    return best[0]["description"] if best else None


def test_removing_one_reads_nothing_and_keeps_the_others_right(matcher):
    names = add(matcher, "red bottle", "blue bag", "green book")
    matcher.read.clear()
    matcher.remove_items([names[0]])
    assert matcher.read == [] and matcher.index.ntotal == 2 and matcher.matches_items()
    assert [found(matcher, w) for w in ("red bottle", "blue bag", "green book")] == [None, "blue bag", "green book"]


def test_only_what_is_missing_is_read(matcher, tmp_path):
    names = add(matcher, "red bottle", "blue bag")
    matcher.metadata.append({"filename": "no_image_9.png", "description": "green book", "category": "", "status": "held"})
    matcher.read.clear()
    assert not matcher.matches_items()
    matcher.rebuild_index(str(tmp_path))
    assert matcher.read == ["green book"] and matcher.matches_items()

    matcher.metadata[0]["description"] = "yellow lamp"
    matcher.remove_vectors([names[0]])
    matcher.read.clear()
    matcher.rebuild_index(str(tmp_path))
    assert matcher.read == ["yellow lamp"] and found(matcher, "yellow lamp") == "yellow lamp"


def test_it_is_the_same_after_a_restart_and_an_old_file_is_replaced(matcher, tmp_path):
    names = add(matcher, "red bottle", "blue bag")
    matcher.remove_items([names[0]])
    matcher.save(str(tmp_path))
    again = type(matcher)()
    again.metadata = list(matcher.metadata)
    again.load(str(tmp_path))
    assert again.matches_items() and found(again, "blue bag") == "blue bag"
    again.index.reset()  # clearing all data
    again.metadata = []
    assert again.matches_items()
    add(again, "green book")
    assert found(again, "green book") == "green book"

    old = faiss.IndexFlatIP(768)
    old.add(np.ones((1, 768), dtype="float32"))
    faiss.write_index(old, str(tmp_path / "found_items.index"))
    again = type(matcher)()
    again.metadata = list(matcher.metadata)
    again.load(str(tmp_path))
    assert not again.matches_items()
    again.rebuild_index(str(tmp_path))
    assert again.matches_items() and found(again, "blue bag") == "blue bag"
