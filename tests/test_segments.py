import pandas as pd
import pytest

from flowml.segments import DataError, validate_segments, wide_to_long


def make_wide():
    """Two made-up participants in the same layout as IntervalOnsets.xlsx."""
    return pd.DataFrame({
        "Subject": [1, 2],
        "Gamers": ["Gamer", "NonGamer"],
        "BorStart": [0, 0], "BorStop": [4, 4],
        "FlStart": [10, 4], "FlStop": [14, 8],      # subject 2: flow starts right when boredom ends
        "FrsStart": [18, 15], "FrsStop": [22, 19],
    })


def test_three_rows_per_subject():
    seg = wide_to_long(make_wide(), exclude_subjects=[])
    assert len(seg) == 6
    assert seg.groupby("subject").size().tolist() == [3, 3]


def test_excluded_subject_is_removed():
    seg = wide_to_long(make_wide(), exclude_subjects=[2])
    assert set(seg["subject"]) == {1}


def test_valid_table_passes():
    seg = wide_to_long(make_wide(), exclude_subjects=[])
    validate_segments(seg, session_minutes=25, segment_minutes=4)   # no error = pass


def test_wrong_duration_is_rejected():
    wide = make_wide()
    wide.loc[0, "FlStop"] = 15                                       # 5 min instead of 4
    seg = wide_to_long(wide, exclude_subjects=[])
    with pytest.raises(DataError, match="must last"):
        validate_segments(seg, session_minutes=25, segment_minutes=4)


def test_overlap_is_rejected():
    wide = make_wide()
    wide.loc[0, ["FlStart", "FlStop"]] = [2, 6]                      # starts inside boredom (0-4)
    seg = wide_to_long(wide, exclude_subjects=[])
    with pytest.raises(DataError, match="overlap"):
        validate_segments(seg, session_minutes=25, segment_minutes=4)


def test_segment_after_session_end_is_rejected():
    wide = make_wide()
    wide.loc[0, ["FrsStart", "FrsStop"]] = [23, 27]                  # session is only 25 min
    seg = wide_to_long(wide, exclude_subjects=[])
    with pytest.raises(DataError, match="outside"):
        validate_segments(seg, session_minutes=25, segment_minutes=4)