import pytest

from calorie_data import FEATURES, load_data


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "exercise.csv").write_text(
        "User_ID,"
        + ",".join(FEATURES)
        + "\n1,male,25,170,70,10,100,38\n2,Female,28,160,60,15,110,39\n"
    )
    (tmp_path / "calories.csv").write_text("User_ID,Calories\n2,57\n1,40\n")
    return tmp_path


def test_configured_directory(folder, monkeypatch):
    monkeypatch.setenv("CALORIES_DATA_DIR", str(folder))
    frame = load_data()
    assert list(frame) == [*FEATURES, "Calories"]
    assert dict(zip(frame.Gender, frame.Calories)) == {0: 40, 1: 57}


def test_missing_file(folder):
    (folder / "calories.csv").unlink()
    with pytest.raises(FileNotFoundError, match="calories.csv.*CALORIES_DATA_DIR"):
        load_data(folder)


@pytest.mark.parametrize("rows", ["1,40", "1,40\n1,57", "1,40\n2,inf", "1,40\n2,abc"])
def test_invalid_targets(folder, rows):
    (folder / "calories.csv").write_text("User_ID,Calories\n" + rows + "\n")
    with pytest.raises(ValueError):
        load_data(folder)


def test_invalid_schema(folder):
    (folder / "exercise.csv").write_text("User_ID,Age\n1,24\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_data(folder)
