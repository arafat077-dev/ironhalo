from ironhalo.memory import TrackMemory
from ironhalo.types import Detection


def det(tid, role, box=(100, 100, 300, 300)):
    return Detection(tid, "excavator" if role == "machine" else "person", role, 0.9, box)


def test_missed_machine_is_held_then_released():
    mem = TrackMemory(person_s=1.0, machine_s=5.0)
    mem.update([det(1, "machine")], 0.0)
    held = mem.update([], 3.0)                       # missed for 3 s: still there
    assert len(held) == 1 and held[0].held and held[0].track_id == 1
    assert mem.update([], 6.0) == []                 # missed for 6 s: it really left


def test_person_held_shorter_than_machine():
    mem = TrackMemory(person_s=1.0, machine_s=5.0)
    mem.update([det(1, "machine"), det(2, "person", (10, 10, 40, 100))], 0.0)
    out = mem.update([], 2.0)
    assert [d.track_id for d in out] == [1]


def test_new_id_for_same_object_replaces_held_box():
    mem = TrackMemory()
    mem.update([det(1, "machine")], 0.0)
    out = mem.update([det(7, "machine", (110, 100, 310, 300))], 1.0)
    assert [d.track_id for d in out] == [7] and not out[0].held


def test_seen_objects_are_not_marked_held():
    mem = TrackMemory()
    out = mem.update([det(1, "machine")], 0.0)
    assert not out[0].held
