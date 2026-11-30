"""Rebuild right_hand_points.json from the official Revo2 right-hand collision meshes.

revo2_shape.py needs each link's surface, but not the 7 MB of STL files, so this keeps an
area-weighted random sample of points per link (fixed seed, millimetres, link frame).

    python assets/revo2_description/make_points.py <folder with right_*_link.STL>

The meshes come from https://github.com/BrainCoTech/revo2_description at commit
92cc697c7fa691db59404ce52344f3969a5ef7a6, meshes/revo2_right_hand/ (Apache-2.0, see LICENSE).
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

COMMIT = "92cc697c7fa691db59404ce52344f3969a5ef7a6"
# Collision mesh of every link in revo2_right_hand.urdf, and how many points to keep.
LINKS = {"right_base_link": 1500, "right_thumb_metacarpal_link": 250, "right_thumb_proximal_link": 400,
         "right_thumb_distal_link": 250, "right_thumb_touch_link": 150}
for finger in ("index", "middle", "ring", "pinky"):
    LINKS.update({"right_{}_proximal_link".format(finger): 300, "right_{}_distal_link".format(finger): 300,
                  "right_{}_touch_link".format(finger): 150})


def triangles(path):
    data = path.read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    if 84 + 50 * count != len(data):
        raise ValueError("{} is not a binary STL".format(path))
    record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    return np.frombuffer(data[84:], dtype=record)["v"].astype(float)


def sample(tri, count, rng):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    pick = rng.choice(len(tri), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])


def main():
    folder = Path(sys.argv[1])
    rng = np.random.default_rng(0)
    points = {}
    for link, count in LINKS.items():
        mm = sample(triangles(folder / (link + ".STL")), count, rng) * 1000.0
        points[link] = np.round(mm, 1).tolist()
    out = Path(__file__).with_name("right_hand_points.json")
    meta = {"source": "https://github.com/BrainCoTech/revo2_description", "commit": COMMIT,
            "meshes": "meshes/revo2_right_hand/<link>.STL (collision meshes)",
            "method": "area-weighted random surface sample, numpy default_rng(0)", "unit": "mm, link frame"}
    out.write_text(json.dumps({"meta": meta, "points": points}, separators=(",", ":")), encoding="utf-8")
    print(out, sum(len(p) for p in points.values()), "points")


if __name__ == "__main__":
    main()
