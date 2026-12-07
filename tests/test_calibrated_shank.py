"""A multi-shank probe's calibration reads its lowest tip, which turns with spin."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from aind_rutter.config.models_plan import ProbeDeclModel
from aind_rutter.domain.pose import (
    lowest_shank_index,
    offsets_from_lowest_tip,
    position_shank_number,
)
from aind_rutter.domain.probe_kinds import shank_tips_local
from aind_rutter.domain.rig import probe_rotation
from aind_rutter.domain.transforms import AffineTransform
from aind_rutter.plan_io.insertion_tracks import Track, track_lines
from aind_rutter.plan_io.locate_implant import (
    HoleReading,
    at_row_centres,
    place_readings,
)

QUAD = "quadbase-dovetail"
CAL = AffineTransform(
    rotation=Rotation.from_euler("xyz", [20.0, -15.0, 40.0], degrees=True).as_matrix(),
    translation=np.array([1.0, -2.0, 0.5]),
)


def test_the_lowest_shank_is_the_other_end_of_the_row_half_a_turn_on() -> None:
    tips = shank_tips_local(QUAD)
    ends = set()
    for spin in (164.0, -16.0):
        R = probe_rotation(10.0, 25.0, spin)
        i = lowest_shank_index(R, tips)
        assert (R @ tips[i])[2] == pytest.approx(min((R @ tips.T)[2]))
        ends.add(i)
    assert ends == {0, 3}


def test_a_named_shank_holds_whatever_is_lowest() -> None:
    R = probe_rotation(10.0, 25.0, 164.0)
    tips = shank_tips_local(QUAD)
    assert position_shank_number(None, R, tips) == lowest_shank_index(R, tips) + 1
    assert position_shank_number(2, R, tips) == 2


@pytest.mark.parametrize("spin", [164.0, -16.0])
def test_a_track_reads_its_lowest_tip_and_lays_the_row_above_it(spin: float) -> None:
    track = Track("m", "s", "cal", "50197", 1, (5000.0, 4000.0, 6000.0), QUAD, spin)
    lines = track_lines(track, {"50197": CAL})
    (read,) = place_readings(
        [HoleReading("50197", 0, (5.0, 4.0, 6.0), "pointing")], {"50197": CAL}, {}
    )
    points = np.array([p for p, _ in lines])
    assert any(np.allclose(p, read.tip) for p in points)
    assert points[:, 2].min() == pytest.approx(read.tip[2])


def test_a_quadbase_reading_moves_to_its_row_centre_and_a_single_shank_stays() -> None:
    bank = {"q": CAL, "s": CAL}
    readings = [
        HoleReading(code, 1, (5.0, 4.0, 6.0), "pointing") for code in ("q", "s")
    ]
    quad, single = place_readings(readings, bank, {})
    moved_quad, moved_single = at_row_centres(
        [quad, single], bank, {"q": (QUAD, 164.0), "s": ("2.1", 0.0)}
    )
    np.testing.assert_allclose(moved_single.tip, single.tip)
    shift = moved_quad.tip - quad.tip
    assert np.linalg.norm(shift) == pytest.approx(1.5 * 0.25)
    assert shift @ quad.direction == pytest.approx(0.0, abs=0.02)
    R = probe_rotation(0.0, 0.0, 164.0)
    np.testing.assert_allclose(
        offsets_from_lowest_tip(R, shank_tips_local(QUAD)).mean(axis=0) @ R[:, 2],
        0.0,
        atol=1e-12,
    )


def test_a_config_reads_the_lowest_shank_unless_it_names_one() -> None:
    def decl(**kw: object) -> ProbeDeclModel:
        return ProbeDeclModel(kind=QUAD, target={"kind": "catalog", "key": "t"}, **kw)

    assert decl().position_bearing_shank == "lowest"
    assert decl(position_bearing_shank=3).position_bearing_shank == 3
    with pytest.raises(ValidationError):
        decl(position_bearing_shank=0)
