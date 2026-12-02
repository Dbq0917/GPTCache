import os
import pickle

from gptcache.manager.data_manager import MapDataManager

data_map_path = "data_map.txt"


def test_map():
    for path in (data_map_path, data_map_path + ".log"):
        if os.path.isfile(path):
            os.remove(path)

    data_manager = MapDataManager(data_map_path, 3)
    a = "a"
    for i in range(4):
        data_manager.save(chr(ord(a) + i), str(i), chr(ord(a) + i))
    assert len(data_manager.search("a")) == 0
    question, answer, emb, _ = data_manager.search("b")[0]
    assert question == "b", question
    assert answer == "1", answer
    assert emb == "b", emb
    data_manager.close()
    for path in (data_map_path, data_map_path + ".log"):
        if os.path.isfile(path):
            os.remove(path)


def test_append_does_not_rewrite_snapshot(tmp_path):
    path = tmp_path / "data_map.txt"
    data_manager = MapDataManager(str(path), 10)
    data_manager.save("first", "answer-1", "first")
    data_manager.snapshot()
    snapshot_before = path.read_bytes()

    data_manager.save("second", "answer-2", "second")
    assert path.read_bytes() == snapshot_before
    assert os.path.getsize(data_manager.journal_path) > 0

    data_manager.close()
    reloaded = MapDataManager(str(path), 10)
    assert reloaded.search("first")[0][1] == "answer-1"
    assert reloaded.search("second")[0][1] == "answer-2"
    reloaded.close()


def test_recover_from_incomplete_journal_tail(tmp_path):
    path = tmp_path / "data_map.txt"
    data_manager = MapDataManager(str(path), 10)
    data_manager.save("first", "answer-1", "first")
    data_manager.snapshot()
    data_manager.save("second", "answer-2", "second")
    data_manager.close()

    with open(data_manager.journal_path, "r+b") as f:
        f.seek(-3, os.SEEK_END)
        f.truncate()

    recovered = MapDataManager(str(path), 10)
    assert recovered.search("first")[0][1] == "answer-1"
    assert len(recovered.search("second")) == 0

    recovered.save("third", "answer-3", "third")
    recovered.close()
    reloaded = MapDataManager(str(path), 10)
    assert reloaded.search("first")[0][1] == "answer-1"
    assert reloaded.search("third")[0][1] == "answer-3"
    reloaded.close()


def test_load_legacy_snapshot_directly(tmp_path):
    path = tmp_path / "data_map.txt"
    legacy_data = {
        "legacy": ("legacy", "legacy-answer", "legacy", set()),
    }
    with open(path, "wb") as f:
        pickle.dump(legacy_data, f)

    data_manager = MapDataManager(str(path), 10)
    assert data_manager.search("legacy")[0][1] == "legacy-answer"

    data_manager.save("new", "new-answer", "new")
    data_manager.close()
    reloaded = MapDataManager(str(path), 10)
    assert reloaded.search("legacy")[0][1] == "legacy-answer"
    assert reloaded.search("new")[0][1] == "new-answer"
    reloaded.close()
