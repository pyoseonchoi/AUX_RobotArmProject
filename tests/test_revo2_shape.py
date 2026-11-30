"""Grasped-shape estimate from grip logs (revo2_shape.py); no hand, no network."""

import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import revo2_shape as rs


MODEL = rs.HandModel()


def axis_angle_deg(a, b):
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b))))))


def close_onto(shape, x, thumb_aux=400):
    """Six positions where each finger, closing from 0, first touches the shape (simulated grip)."""
    positions, contacts = [0, thumb_aux, 0, 0, 0, 0], {}
    for i, finger in ((2, "index"), (3, "middle"), (4, "ring"), (5, "pinky"), (0, "thumb")):
        for p in range(0, 1001, 4):
            trial = list(positions)
            trial[i] = p
            world = MODEL.world_points(MODEL.link_poses(trial))
            if shape.signed_distance(x, np.vstack([world[l] for l in rs.CONTACT_LINKS[finger]])).min() <= 0:
                positions[i] = p
                contacts[finger] = ("목표 700 전에 멈춤", False)
                break
    return positions, contacts


def write_log(path, positions, contacts, free=()):
    header = (["t_s", "phase"] + ["pos_" + n for n in rs.FINGERS] + ["current_" + n for n in rs.FINGERS]
              + ["state_" + n for n in rs.FINGERS] + ["force_" + n for n in ("thumb", "index", "middle", "ring",
                                                                              "pinky")] + ["event"])
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        blank = [""] * 23
        writer.writerow(["0.0", "start"] + blank + ["fingers=[...]"])
        for finger, (reason, _) in contacts.items():
            writer.writerow(["1.0", "contact"] + blank + ["{} {} at {}".format(
                finger, reason, positions[rs.FINGERS.index(finger)])])
        for finger in free:
            writer.writerow(["1.0", "no_contact"] + blank + ["{} reached 700".format(finger)])
        for t in (2.0, 2.1, 2.2):
            writer.writerow([str(t), "hold"] + list(positions) + [0] * 6 + ["Idle"] * 6 + [0] * 5 + [""])


class HandModelTests(unittest.TestCase):
    def test_normalized_positions_map_to_the_urdf_joint_ranges(self):
        angles = MODEL.angles([1000, 500, 1000, 0, 0, 0])
        self.assertAlmostEqual(angles["right_index_proximal_joint"], 1.41)
        self.assertAlmostEqual(angles["right_index_distal_joint"], 1.41 * 1.131)  # mimic, under its 1.693 limit
        self.assertAlmostEqual(angles["right_thumb_proximal_joint"], 1.0472, places=4)   # 60 degrees
        self.assertAlmostEqual(angles["right_thumb_metacarpal_joint"], 1.55334 / 2, places=5)
        self.assertEqual(angles["right_middle_proximal_joint"], 0.0)

    def test_finger_curls_toward_the_palm(self):
        straight = MODEL.link_poses([0] * 6)["right_index_touch_link"][:3, 3]
        curled = MODEL.link_poses([0, 0, 1000, 0, 0, 0])["right_index_touch_link"][:3, 3]
        np.testing.assert_allclose(straight, [21.1, 32.1, 133.1], atol=0.2)  # About 13 cm above the wrist.
        self.assertLess(curled[2], straight[2] - 60)

    def test_every_sampled_link_has_a_pose(self):
        poses = MODEL.link_poses([0] * 6)
        self.assertEqual(set(MODEL.points) - set(poses), set())
        self.assertEqual(sum(len(p) for p in MODEL.points.values()), 5550)


class EstimateTests(unittest.TestCase):
    def test_a_known_cylinder_is_recovered(self):
        poses = MODEL.link_poses([0, 400, 0, 0, 0, 0])
        mcp = [MODEL.joint_origin("right_{}_proximal_joint".format(f), poses) for f in ("index", "pinky")]
        u = (mcp[0] - mcp[1]) / np.linalg.norm(mcp[0] - mcp[1])
        truth = rs.Cylinder(np.array([7.8 + 31.0, 0.0, 90.0]))
        theta, phi = rs.angles_of(u)
        positions, contacts = close_onto(truth, np.array([theta, phi, 0, 0, 30.0]))
        self.assertEqual(set(contacts), {"index", "middle", "ring", "pinky", "thumb"})
        _, fits = rs.estimate(MODEL, positions, contacts, "cylinder")
        fit = fits[0]
        self.assertTrue(fit["fits"])
        low, high = fit["radius_range_mm"]
        self.assertLessEqual(low, 30.0)
        self.assertAlmostEqual(high, 30.0, delta=3.0)  # Largest fitting radius = the real one, within 3 mm.
        self.assertLess(axis_angle_deg(fit["shape"]["axis"], u), 10)
        self.assertLess(fit["rms_mm"], 1.0)

    def test_fewer_than_two_contacts_is_refused(self):
        with self.assertRaisesRegex(rs.ShapeError, "1개뿐"):
            rs.estimate(MODEL, [0, 400, 300, 700, 700, 700], {"index": ("전류 420", False)})


class LogAndOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def test_held_posture_contacts_and_free_fingers_are_read(self):
        log = self.dir / "grip_20261130_120000.csv"
        write_log(log, [620, 398, 393, 334, 261, 140],
                  {"pinky": ("전류 428", False), "index": ("촉각 수직힘 +72", True)}, free=("middle",))
        positions, contacts, free = rs.read_grip(log)
        self.assertEqual(positions, [620, 398, 393, 334, 261, 140])
        self.assertEqual(contacts, {"pinky": ("전류 428", False), "index": ("촉각 수직힘 +72", True)})
        self.assertEqual(free, ["middle"])

    def test_latest_log_is_used_and_a_page_is_written(self):
        write_log(self.dir / "grip_20261130_100000.csv", [0] * 6, {})
        write_log(self.dir / "grip_20261130_110000.csv", [620, 398, 393, 334, 261, 140],
                  {f: ("목표 700 전에 멈춤", False) for f in ("thumb", "index", "middle", "ring", "pinky")})
        out = io.StringIO()
        with patch.object(rs, "DATA_DIR", self.dir), contextlib.redirect_stdout(out):
            rs.main(["--no-open", "--model", "cylinder"])
        self.assertIn("grip_20261130_110000.csv", out.getvalue())
        self.assertIn("원기둥: 지름", out.getvalue())
        page = (self.dir / "shape_20261130_110000.html").read_text(encoding="utf-8")
        self.assertNotIn("__DATA__", page)
        self.assertIn("raw.githubusercontent.com/BrainCoTech/revo2_description/" + MODEL.commit, page)
        numbers = json.loads((self.dir / "shape_20261130_110000.json").read_text(encoding="utf-8"))
        self.assertEqual(numbers["fits"][0]["model"], "cylinder")

    def test_no_log_explains_what_to_run(self):
        err = io.StringIO()
        with patch.object(rs, "DATA_DIR", self.dir), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as stop:
            rs.main(["--no-open"])
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("revo2_grip.py", err.getvalue())


if __name__ == "__main__":
    unittest.main()
