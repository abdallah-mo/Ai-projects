import pytest

from ..geometry import Box
from ..loader import load_dataset
from .examples import K2, OTHER, A, K, gt


def test_T49_valid_join(load):
    data = load((K, K2), change_rows=lambda rows: rows.reverse())
    assert data.frames == {K, K2}
    assert data.image_paths[K2] == "images/detrac_1_S1/img00002.jpg"
    assert data.targets == (gt(), gt(key=K2))


def test_T50_duplicate_manifest(load):
    with pytest.raises(ValueError, match="duplicate manifest key"):
        load(change_rows=lambda rows: rows.append(rows[0]))


def test_T51_duplicate_xml(load):
    with pytest.raises(ValueError, match="duplicate XML frame 1"):
        load(change_xml=lambda root: root.append(root.find("frame")))


def test_T52_missing_manifest(load):
    with pytest.raises(ValueError, match="missing manifest frame 2"):
        load((K, K2), change_rows=lambda rows: rows.pop())


def test_T53_missing_xml_frame(load):
    with pytest.raises(ValueError, match="missing XML frame 2"):
        load((K, K2), change_xml=lambda root: root.remove(root.findall("frame")[1]))


def test_T54_same_number_two_sequences(load):
    data = load((K, OTHER))
    assert data.frames == {K, OTHER}
    assert len(data.image_paths) == 2


def test_T55_dimensions(load):
    for change in ({"width": 959}, {"height": 539}):
        with pytest.raises(ValueError, match="960x540"):
            load(change_rows=lambda rows: rows[0].update(change))


def test_T56_filename(load):
    with pytest.raises(ValueError, match="filename"):
        load((K2,), change_rows=lambda rows: rows[0].update(filename="img00001.jpg"))


def test_T57_object_count(load):
    with pytest.raises(ValueError, match="object counts"):
        load(
            objects=[(1, "car", (0, 0, 10, 10)), (2, "bus", (20, 0, 10, 10))],
            change_rows=lambda rows: rows[0].update(xml_objects=3),
        )


def test_T58_class_count(load):
    with pytest.raises(ValueError, match="class counts differ"):
        load(
            objects=[(1, "car", (0, 0, 10, 10)), (2, "bus", (20, 0, 10, 10))],
            change_rows=lambda rows: rows[0].update(xml_car=2, xml_bus=0),
        )


def test_T59_duplicate_id(load):
    with pytest.raises(ValueError, match="duplicate target ID"):
        load(objects=[(1, "car", (0, 0, 10, 10)), (1, "bus", (20, 0, 10, 10))])


def test_T60_missing_sequence(sample, tmp_path):
    path, _ = sample()
    with pytest.raises(FileNotFoundError, match="S1.xml"):
        load_dataset(path, tmp_path / "absent")


def test_T61_sequence_regions(load):
    data = load((K, K2, ("S1", 3)), regions=[(0, 0, 10, 10), (20, 10, 5, 5)])
    assert len(data.frames) == 3
    assert data.regions == {"S1": (A, Box(20, 10, 25, 15))}
    assert all(len(data.clipped_regions[s]) == 2 for s, _ in data.frames)


def test_T62_out_of_bounds_counts(load):
    data = load(
        objects=[(1, "car", (950, 530, 11, 10)), (2, "car", (0, 0, 10, 10))],
        regions=[(950, 530, 10.5, 10)],
    )
    assert data.clipped_target_count == data.clipped_region_count == 1
    assert data.regions["S1"][0].x2 == 960.5
    assert data.clipped_regions["S1"][0].x2 == data.targets[0].box.x2 == 960


def test_T63_unsupported_class(load):
    with pytest.raises(ValueError, match="unsupported XML class"):
        load(objects=[(1, "truck", (0, 0, 10, 10))])


def test_T64_empty_frame(load):
    data = load(objects=[])
    assert data.frames == {K}
    assert data.targets == ()


def test_T65_density(load):
    with pytest.raises(ValueError, match="density mismatch"):
        load(change_xml=lambda root: root.find("frame").set("density", "2"))


def test_T74_checksums(sample):
    path, xml_dir = sample()
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
        load_dataset(path, xml_dir, manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="XML SHA-256 mismatch"):
        load_dataset(
            *sample(change_rows=lambda rows: rows[0].update(xml_sha256="0" * 64))
        )


def test_T75_manifest_validation(load):
    with pytest.raises(ValueError, match="manifest columns"):
        load(omit_column="xml_sha256")
    for change, message in (
        ({"sequence": ""}, "invalid sequence"),
        ({"frame_num": 0}, "invalid frame number"),
        ({"xml_bus": -1}, "object counts"),
        ({"relative_path": "../escape.jpg"}, "relative path"),
    ):
        with pytest.raises(ValueError, match=message):
            load(change_rows=lambda rows: rows[0].update(change))
    with pytest.raises(ValueError, match="duplicate image path"):
        load(
            (K, K2),
            change_rows=lambda rows: rows[1].update(
                relative_path=rows[0]["relative_path"]
            ),
        )
