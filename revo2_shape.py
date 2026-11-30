"""Revo2 잡은 물체 모양 추정: grip 기록에서 손가락이 멈춘 자세로 물체를 원기둥 또는 구로 추정하고 3D로 보여 줍니다.

손에 명령을 보내지 않습니다(손이 연결되어 있지 않아도 됨). revo2_grip.py가 남긴 data/revo2/grip_*.csv를 읽습니다.

예)
  revo2_shape.py                          # 가장 최근 grip 기록
  revo2_shape.py --log data/revo2/grip_20261130_220836.csv
  revo2_shape.py --model cylinder         # 원기둥만 (기본 auto: 원기둥과 구 중 더 잘 맞는 쪽)
  revo2_shape.py --no-open                # 브라우저를 열지 않고 파일만 만듦

결과: data/revo2/shape_<grip 시각>.html (3D 보기)과 .json (숫자).

방법
  1) 손의 3D 자세: BrainCo 공식 URDF(assets/revo2_description)의 관절 구조에, grip 유지 구간의 위치값
     (0~1000)을 관절 각도로 바꿔 넣습니다. 0~1000이 관절 범위(손가락 0~81도, 엄지 굽힘 0~60도,
     엄지 회전 0~89도)에 비례한다고 가정합니다. 이 범위는 손 펌웨어가 돌려준 최대 위치와 같습니다.
  2) 손의 겉면: 공식 메시에서 뽑은 점 5550개(right_hand_points.json).
  3) 맞추기: 접촉한 손가락의 겉면에는 물체 표면이 닿고(거리 0), 손의 어느 점도 물체 안으로
     들어가지 않는 원기둥과 구를 찾습니다. 손끝 촉각으로 접촉을 알았으면 손끝 패드 점만 씁니다.
  손가락 4~5개의 접촉만으로 추정하므로 지름은 대략값이고, 원기둥의 길이(높이)는 알 수 없습니다.
"""

import argparse
import csv
import json
import math
import re
import webbrowser
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ASSET_DIR = ROOT / "assets" / "revo2_description"
URDF_PATH = ASSET_DIR / "revo2_right_hand.urdf"
POINTS_PATH = ASSET_DIR / "right_hand_points.json"
DATA_DIR = ROOT / "data" / "revo2"
MESH_URL = "https://raw.githubusercontent.com/BrainCoTech/revo2_description/{}/meshes/revo2_right_hand/{}"

FINGERS = ("thumb", "thumb_aux", "index", "middle", "ring", "pinky")
FINGER_KO = {"thumb": "엄지", "thumb_aux": "엄지 회전", "index": "검지", "middle": "중지", "ring": "약지",
             "pinky": "소지"}
# Normalized position (0..1000) of each axis drives this URDF joint over [0, upper limit].
ACTUATED = {"thumb": "right_thumb_proximal_joint", "thumb_aux": "right_thumb_metacarpal_joint",
            "index": "right_index_proximal_joint", "middle": "right_middle_proximal_joint",
            "ring": "right_ring_proximal_joint", "pinky": "right_pinky_proximal_joint"}
# Links whose surface can touch the object, per finger. The thumb rotation axis has no own links here.
CONTACT_LINKS = {f: ["right_{}_proximal_link".format(f), "right_{}_distal_link".format(f),
                     "right_{}_touch_link".format(f)] for f in ("thumb", "index", "middle", "ring", "pinky")}
TOUCH_LINK = {f: "right_{}_touch_link".format(f) for f in ("thumb", "index", "middle", "ring", "pinky")}

PENETRATION_WEIGHT = 4.0
RADIUS_RANGE_MM = (3.0, 60.0)  # Up to 120 mm across; a bigger "sphere" only means the contacts lie on a flat face.
LOW_CONFIDENCE_MM = 5.0
# A finger stopped by the object would push into it if closed BLOCK_STEP further, by BLOCK_DEPTH_MM.
BLOCK_STEP = 40
BLOCK_DEPTH_MM = 1.0
# Five contacts do not fix the size: on 2026-11-30 the three grips fitted equally well (RMS < 1 mm) from
# a 4 mm rod up to about 10-14 mm radius, and only beyond that did the thumb dig into the object.
# So the radius is scanned and reported as the range that still fits; the drawn shape is the largest,
# which was the true size in synthetic tests (anything larger penetrates a finger).
FEASIBLE_RMS_SLACK_MM = 0.5          # "still fits": RMS at most this much worse than the best fit,
FEASIBLE_PENETRATION_SLACK_MM = 0.5  # and the hand at most this much deeper inside the object.
RADIUS_STEP_MM = 1.0


class ShapeError(RuntimeError):
    """Shown to the user as is."""


# Hand model ------------------------------------------------------------------------------------

def rpy_matrix(roll, pitch, yaw):
    """URDF fixed-axis roll-pitch-yaw: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_rotation(axis, angle):
    x, y, z = axis / np.linalg.norm(axis)
    c, s, t = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def floats(text, default="0 0 0"):
    return [float(v) for v in (text or default).split()]


class HandModel:
    """Forward kinematics of the official right-hand URDF, in millimetres."""

    def __init__(self, urdf_path=URDF_PATH, points_path=POINTS_PATH):
        root = ET.parse(urdf_path).getroot()
        self.base = None
        self.joints = []
        children = set()
        for j in root.findall("joint"):
            origin = j.find("origin")
            limit, mimic, axis = j.find("limit"), j.find("mimic"), j.find("axis")
            joint = {
                "name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
                "child": j.find("child").get("link"),
                "xyz": np.array(floats(origin.get("xyz") if origin is not None else None)) * 1000.0,
                "rot": rpy_matrix(*floats(origin.get("rpy") if origin is not None else None)),
                "axis": np.array(floats(axis.get("xyz") if axis is not None else None, "1 0 0")),
                "lower": float(limit.get("lower", 0)) if limit is not None else 0.0,
                "upper": float(limit.get("upper", 0)) if limit is not None else 0.0,
                "mimic": (mimic.get("joint"), float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0)))
                if mimic is not None else None,
            }
            self.joints.append(joint)
            children.add(joint["child"])
        parents = {j["parent"] for j in self.joints}
        bases = parents - children
        if len(bases) != 1:
            raise ShapeError("URDF의 기준 링크를 하나로 정할 수 없습니다: {}".format(sorted(bases)))
        self.base = bases.pop()
        self.by_name = {j["name"]: j for j in self.joints}
        self.visuals = {}
        for link in root.findall("link"):
            meshes = [m.get("filename").rsplit("/", 1)[-1] for m in link.findall("visual/geometry/mesh")]
            if meshes:
                self.visuals[link.get("name")] = meshes
        data = json.loads(Path(points_path).read_text(encoding="utf-8"))
        self.commit = data["meta"]["commit"]
        self.points = {k: np.array(v, dtype=float) for k, v in data["points"].items()}

    def angles(self, positions):
        """URDF joint angles (rad) for six normalized positions (thumb, thumb_aux, index..pinky)."""
        out = {}
        for name, value in zip(FINGERS, positions):
            joint = self.by_name[ACTUATED[name]]
            out[joint["name"]] = min(max(value, 0.0), 1000.0) / 1000.0 * joint["upper"]
        for joint in self.joints:
            if joint["mimic"] is not None:
                source, multiplier, offset = joint["mimic"]
                out[joint["name"]] = min(max(multiplier * out[source] + offset, joint["lower"]), joint["upper"])
        return out

    def link_poses(self, positions):
        """{link: 4x4 pose in the base frame}, translation in mm."""
        angles = self.angles(positions)
        poses = {self.base: np.eye(4)}
        pending = list(self.joints)
        while pending:
            progressed = False
            for joint in list(pending):
                if joint["parent"] not in poses:
                    continue
                local = np.eye(4)
                local[:3, :3] = joint["rot"]
                local[:3, 3] = joint["xyz"]
                if joint["type"] in ("revolute", "continuous"):
                    move = np.eye(4)
                    move[:3, :3] = axis_rotation(joint["axis"], angles.get(joint["name"], 0.0))
                    local = local @ move
                poses[joint["child"]] = poses[joint["parent"]] @ local
                pending.remove(joint)
                progressed = True
            if not progressed:
                raise ShapeError("URDF 관절 연결이 끊겨 있습니다.")
        return poses

    def world_points(self, poses):
        return {link: pts @ poses[link][:3, :3].T + poses[link][:3, 3]
                for link, pts in self.points.items() if link in poses}

    def joint_origin(self, joint_name, poses):
        joint = self.by_name[joint_name]
        return (poses[joint["parent"]] @ np.append(joint["xyz"], 1.0))[:3]


# Grip log ---------------------------------------------------------------------------------------

EVENT = re.compile(r"^(\w+) (.*) at (-?\d+)$")


def latest_grip_log(folder=None):
    logs = sorted((folder or DATA_DIR).glob("grip_*.csv"))
    if not logs:
        raise ShapeError("grip 기록이 없습니다. 먼저 revo2_grip.py를 실행하세요 ({}).".format(folder or DATA_DIR))
    return logs[-1]


def read_grip(path):
    """Held posture (six positions), contacts {finger: (reason, by_touch)} and fingers that did not touch."""
    with Path(path).open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    contacts, free = {}, []
    for row in rows:
        match = EVENT.match(row.get("event") or "")
        if row["phase"] == "contact" and match:
            contacts[match.group(1)] = (match.group(2), match.group(2).startswith("촉각"))
        elif row["phase"] == "no_contact":
            free.append((row["event"] or "").split(" ", 1)[0])
    sampled = [r for r in rows if r.get("pos_index")]
    held = [r for r in sampled if r["phase"] == "hold"] or [
        r for r in sampled if r["phase"] in ("close", "thumb")][-3:]
    if not held:
        raise ShapeError("{}에 손가락 위치 기록이 없습니다.".format(Path(path).name))
    positions = [float(np.median([float(r["pos_" + n]) for r in held])) for n in FINGERS]
    return positions, contacts, free


# Shape fitting ----------------------------------------------------------------------------------

def perpendicular_basis(u):
    helper = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def direction(theta, phi):
    return np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])


def angles_of(u):
    u = u / np.linalg.norm(u)
    return math.acos(max(-1.0, min(1.0, u[2]))), math.atan2(u[1], u[0])


class Cylinder:
    name, label, size = "cylinder", "원기둥", 5

    def __init__(self, origin):
        self.origin = origin  # Fixed reference point; the axis passes origin + a*e1 + b*e2.

    def unpack(self, x):
        u = direction(x[0], x[1])
        e1, e2 = perpendicular_basis(u)
        return u, self.origin + x[2] * e1 + x[3] * e2, x[4]

    def signed_distance(self, x, points):
        u, c, r = self.unpack(x)
        d = points - c
        return np.linalg.norm(d - np.outer(d @ u, u), axis=1) - r

    def describe(self, x, contact_points):
        u, c, r = self.unpack(x)
        s = (contact_points - c) @ u
        center = c + u * (s.min() + s.max()) / 2.0
        return {"type": "cylinder", "center": center.tolist(), "axis": u.tolist(), "radius": r,
                "length": float(s.max() - s.min()) + 20.0}


class Sphere:
    name, label, size = "sphere", "구", 4

    @staticmethod
    def signed_distance(x, points):
        return np.linalg.norm(points - x[:3], axis=1) - x[3]

    @staticmethod
    def describe(x, contact_points):
        return {"type": "sphere", "center": list(map(float, x[:3])), "radius": float(x[3])}


def nelder_mead(f, x0, steps, iterations=1500, tolerance=1e-6):
    n = len(x0)
    simplex = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * steps[i] for i in range(n)]
    values = [f(x) for x in simplex]
    for _ in range(iterations):
        order = np.argsort(values)
        simplex, values = [simplex[i] for i in order], [values[i] for i in order]
        if abs(values[-1] - values[0]) < tolerance * (1 + abs(values[0])):
            break
        centroid = np.mean(simplex[:-1], axis=0)
        reflected = centroid + (centroid - simplex[-1])
        fr = f(reflected)
        if fr < values[0]:
            expanded = centroid + 2 * (centroid - simplex[-1])
            fe = f(expanded)
            simplex[-1], values[-1] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = reflected, fr
        else:
            contracted = centroid + 0.5 * (simplex[-1] - centroid)
            fc = f(contracted)
            if fc < values[-1]:
                simplex[-1], values[-1] = contracted, fc
            else:
                simplex = [simplex[0]] + [simplex[0] + 0.5 * (s - simplex[0]) for s in simplex[1:]]
                values = [values[0]] + [f(s) for s in simplex[1:]]
    best = int(np.argmin(values))
    return simplex[best], values[best]


class GraspProblem:
    def __init__(self, model, positions, contacts):
        self.model, self.positions, self.contacts = model, positions, contacts
        self.poses = model.link_poses(positions)
        world = model.world_points(self.poses)
        self.all_points = np.vstack(list(world.values()))
        self.contact_sets, self.block_sets = {}, {}
        for finger, (reason, by_touch) in contacts.items():
            if finger not in CONTACT_LINKS:
                continue
            links = [TOUCH_LINK[finger]] if by_touch else CONTACT_LINKS[finger]
            self.contact_sets[finger] = np.vstack([world[link] for link in links])
            further = list(positions)
            i = FINGERS.index(finger)
            further[i] = min(1000.0, positions[i] + BLOCK_STEP)
            moved = model.world_points(model.link_poses(further))
            self.block_sets[finger] = np.vstack([moved[link] for link in links])
        if len(self.contact_sets) < 2:
            raise ShapeError("접촉한 손가락이 {}개뿐이라 모양을 추정할 수 없습니다 (2개 이상 필요). "
                             "물체를 손바닥 쪽에 대고 revo2_grip.py를 다시 실행하세요.".format(len(self.contact_sets)))
        self.contact_points = np.vstack(list(self.contact_sets.values()))
        # Palm side of the hand: fingers flex about +y, so they curl toward +x of the base frame.
        mcp = [model.joint_origin("right_{}_proximal_joint".format(f), self.poses)
               for f in ("index", "middle", "ring", "pinky")]
        self.palm_line = mcp[0] - mcp[-1]
        self.palm_line /= np.linalg.norm(self.palm_line)

    def residuals(self, shape, x):
        return {f: float(np.min(shape.signed_distance(x, pts))) for f, pts in self.contact_sets.items()}

    def cost(self, shape, x):
        r = x[-1]
        if not RADIUS_RANGE_MM[0] <= r <= RADIUS_RANGE_MM[1]:
            return 1e9 + abs(r)
        touch = sum(v * v for v in self.residuals(shape, x).values())
        inside = np.minimum(shape.signed_distance(x, self.all_points), 0.0)
        blocked = sum(max(0.0, float(np.min(shape.signed_distance(x, pts))) + BLOCK_DEPTH_MM) ** 2
                      for pts in self.block_sets.values())
        return touch + PENETRATION_WEIGHT * float(inside @ inside) + blocked

    def starts(self, shape):
        centroid = self.contact_points.mean(axis=0)
        spread = float(np.mean([np.min(np.linalg.norm(p - centroid, axis=1)) for p in self.contact_sets.values()]))
        for radius in (0.6 * spread, spread, 1.4 * spread):
            radius = min(max(radius, 8.0), 80.0)
            if isinstance(shape, Sphere):
                for shift in (0.0, 10.0):
                    yield np.array([centroid[0] + shift, centroid[1], centroid[2], radius]), [8, 8, 8, 5]
            else:
                for tilt in (-0.35, 0.0, 0.35):
                    u = axis_rotation(np.array([1.0, 0, 0]), tilt) @ self.palm_line
                    theta, phi = angles_of(u)
                    yield np.array([theta, phi, 0.0, 0.0, radius]), [0.25, 0.25, 8, 8, 5]

    def quality(self, shape, x):
        residuals = self.residuals(shape, x)
        rms = float(math.sqrt(np.mean([v * v for v in residuals.values()])))
        penetration = float(max(0.0, -shape.signed_distance(x, self.all_points).min()))
        return residuals, rms, penetration

    def feasible(self, shape, x, best):
        """Fits about as well as ``best`` (rms, penetration) of the free fit."""
        _, rms, penetration = self.quality(shape, x)
        return (rms <= best[0] + FEASIBLE_RMS_SLACK_MM
                and penetration <= best[1] + FEASIBLE_PENETRATION_SLACK_MM)

    def with_radius(self, shape, x, radius, steps):
        """Best shape of this radius, starting from ``x`` (warm start along the scan)."""
        f = lambda v: self.cost(shape, np.append(v, radius))
        v, _ = nelder_mead(f, x[:-1], steps[:-1], iterations=600)
        return np.append(v, radius)

    def scan(self, shape, x, steps, direction, best):
        """Walk the radius up (+1) or down (-1) from ``x`` while the shape still fits; last fitting x."""
        last = x
        radius = x[-1]
        while True:
            radius += direction * RADIUS_STEP_MM
            if not RADIUS_RANGE_MM[0] <= radius <= RADIUS_RANGE_MM[1]:
                return last
            trial = self.with_radius(shape, last, radius, steps)
            if not self.feasible(shape, trial, best):
                return last
            last = trial

    def fit(self, shape):
        best = None
        for x0, steps in self.starts(shape):
            x, value = nelder_mead(lambda v: self.cost(shape, v), x0, steps)
            x, value = nelder_mead(lambda v: self.cost(shape, v), x, [s / 4 for s in steps])
            if best is None or value < best[1]:
                best = (x, value, steps)
        x, value, steps = best
        fine = [s / 4 for s in steps]
        _, best_rms, best_penetration = self.quality(shape, x)
        reference = (best_rms, best_penetration)
        largest, smallest = self.scan(shape, x, fine, +1, reference), self.scan(shape, x, fine, -1, reference)
        residuals, rms, penetration = self.quality(shape, largest)
        nearest = {f: pts[int(np.argmin(shape.signed_distance(largest, pts)))].tolist()
                   for f, pts in self.contact_sets.items()}
        fits = rms <= LOW_CONFIDENCE_MM and penetration <= LOW_CONFIDENCE_MM / 2
        return {"model": shape.name, "label": shape.label, "cost": float(value),
                "fits": bool(fits), "rms_mm": rms, "residual_mm": residuals,
                "max_penetration_mm": penetration,
                "radius_range_mm": [float(smallest[-1]), float(largest[-1])],
                "shape": shape.describe(largest, self.contact_points), "contact_points": nearest}


def estimate(model, positions, contacts, which="auto"):
    problem = GraspProblem(model, positions, contacts)
    shapes = {"cylinder": Cylinder(problem.contact_points.mean(axis=0)), "sphere": Sphere()}
    names = ["cylinder", "sphere"] if which == "auto" else [which]
    fits = [problem.fit(shapes[n]) for n in names]
    fits.sort(key=lambda r: (not r["fits"], r["cost"]))
    return problem, fits


# Report and 3D view -----------------------------------------------------------------------------

def summary_lines(fit):
    shape = fit["shape"]
    low, high = (2 * r for r in fit["radius_range_mm"])
    if not fit["fits"]:
        lines = ["{}: 잘 맞지 않음 (가장 가까운 것은 지름 {:.0f}mm)".format(fit["label"], 2 * shape["radius"])]
    elif high - low < 2:
        lines = ["{}: 지름 약 {:.0f}mm".format(fit["label"], high)]
    else:
        lines = ["{}: 지름 최대 약 {:.0f}mm (이 자세와 맞는 지름 {:.0f}~{:.0f}mm, 그림은 가장 큰 것)".format(
            fit["label"], high, low, high)]
    if fit["fits"] and fit["radius_range_mm"][1] >= RADIUS_RANGE_MM[1] - RADIUS_STEP_MM:
        lines.append("상한 {:.0f}mm까지 커져도 맞습니다: 접촉점들이 거의 평평한 면 위에 있다는 뜻입니다.".format(
            2 * RADIUS_RANGE_MM[1]))
    if shape["type"] == "cylinder":
        lines.append("원기둥의 길이(높이)는 알 수 없습니다. 그림은 손가락이 닿은 폭만큼 그립니다.")
    lines.append("접촉 오차 RMS {:.1f}mm, 손이 물체 안으로 들어간 최대 깊이 {:.1f}mm".format(
        fit["rms_mm"], fit["max_penetration_mm"]))
    lines.append("손가락별 표면까지 거리: " + ", ".join(
        "{} {:+.1f}".format(FINGER_KO[f], v) for f, v in fit["residual_mm"].items()) + " (mm, 0이면 딱 닿음)")
    if fit["rms_mm"] > LOW_CONFIDENCE_MM:
        lines.append("주의: 오차가 {:g}mm를 넘어 이 모양으로는 잘 설명되지 않습니다.".format(LOW_CONFIDENCE_MM))
    return lines


def view_data(model, problem, fits, log_path, contacts, free):
    links = []
    for link, meshes in model.visuals.items():
        if link not in problem.poses:
            continue
        pose = problem.poses[link]
        world = model.world_points({link: pose}).get(link)
        links.append({"name": link, "matrix": pose.T.reshape(-1).tolist(),  # column-major for three.js
                      "meshes": [MESH_URL.format(model.commit, m) for m in meshes],
                      "points": np.round(world, 1).tolist() if world is not None else []})
    return {"log": Path(log_path).name, "positions": problem.positions, "fits": fits,
            "contacts": {f: {"reason": r, "by_touch": t} for f, (r, t) in contacts.items()},
            "free": free, "finger_ko": FINGER_KO, "links": links,
            "summary": {f["model"]: summary_lines(f) for f in fits}}


def write_outputs(data, stem):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    json_path = DATA_DIR / (stem + ".json")
    html_path = DATA_DIR / (stem + ".html")
    numbers = {k: v for k, v in data.items() if k != "links"}
    json_path.write_text(json.dumps(numbers, ensure_ascii=False, indent=1), encoding="utf-8")
    html_path.write_text(VIEWER.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    return html_path, json_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, help="grip 기록 CSV (기본: data/revo2의 가장 최근 grip_*.csv)")
    parser.add_argument("--model", choices=("auto", "cylinder", "sphere"), default="auto",
                        help="추정할 모양 (기본 auto: 원기둥과 구를 모두 맞춰 오차가 작은 쪽)")
    parser.add_argument("--no-open", dest="open", action="store_false", help="브라우저를 열지 않음")
    args = parser.parse_args(argv)
    try:
        log_path = args.log or latest_grip_log()
        positions, contacts, free = read_grip(log_path)
        print("기록:", log_path)
        print("유지 자세 (엄지 굽힘, 엄지 회전, 검지, 중지, 약지, 소지):", [round(p) for p in positions])
        print("접촉:", ", ".join("{}({})".format(FINGER_KO.get(f, f), r) for f, (r, _) in contacts.items()) or "없음")
        if free:
            print("접촉 없음:", ", ".join(FINGER_KO.get(f, f) for f in free))
        model = HandModel()
        problem, fits = estimate(model, positions, contacts, args.model)
    except (ShapeError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, "{}\n".format(exc))
    for rank, fit in enumerate(fits):
        print("\n[{}] ".format("추정" if rank == 0 else "다른 후보") + "\n  ".join(summary_lines(fit)))
    stem = "shape_" + Path(log_path).stem.replace("grip_", "")
    html_path, json_path = write_outputs(view_data(model, problem, fits, log_path, contacts, free), stem)
    print("\n3D 보기:", html_path)
    print("숫자:", json_path)
    if args.open:
        webbrowser.open(html_path.as_uri())


VIEWER = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Revo2 잡은 물체</title>
<style>
  :root { --bg:#f6f6f4; --panel:#ffffffee; --text:#1d1d1b; --muted:#6b6b66; --line:#d9d9d4; --accent:#d9480f; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#151515; --panel:#202020ee; --text:#ececea; --muted:#a3a39e; --line:#3a3a38; --accent:#ff8a4c; }
  }
  html, body { margin:0; height:100%; background:var(--bg); color:var(--text);
               font:14px/1.5 system-ui, "Malgun Gothic", sans-serif; }
  #view { position:fixed; inset:0; }
  #panel { position:fixed; top:12px; left:12px; max-width:min(420px, calc(100vw - 24px)); background:var(--panel);
           border:1px solid var(--line); border-radius:10px; padding:12px 14px; box-sizing:border-box; }
  h1 { font-size:15px; margin:0 0 4px; }
  .muted { color:var(--muted); font-size:12px; }
  .tabs { display:flex; gap:6px; margin:10px 0 6px; flex-wrap:wrap; }
  button { font:inherit; padding:4px 10px; border-radius:6px; border:1px solid var(--line); background:transparent;
           color:var(--text); cursor:pointer; }
  button.on { border-color:var(--accent); color:var(--accent); }
  ul { margin:6px 0 0; padding-left:18px; }
  #status { margin-top:8px; }
  label { margin-right:10px; font-size:13px; }
</style>
</head>
<body>
<div id="view"></div>
<div id="panel">
  <h1>잡은 물체 모양 추정</h1>
  <div class="muted" id="source"></div>
  <div class="tabs" id="tabs"></div>
  <ul id="summary"></ul>
  <div style="margin-top:8px">
    <label><input type="checkbox" id="showHand" checked> 손</label>
    <label><input type="checkbox" id="showObject" checked> 물체</label>
  </div>
  <div class="muted" id="status">손 모델을 불러오는 중…</div>
  <div class="muted">드래그: 회전 · 휠: 확대 · 오른쪽 드래그: 이동. 손 메시: BrainCo revo2_description (Apache-2.0).</div>
</div>
<script type="importmap">
{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
            "three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}
</script>
<script type="module">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";

const DATA = __DATA__;
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
document.getElementById("view").appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(css("--bg"));
const camera = new THREE.PerspectiveCamera(40, 1, 1, 5000);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, dark ? 0x222222 : 0x888888, 1.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(200, 150, 300);
scene.add(sun);

const handGroup = new THREE.Group(), objectGroup = new THREE.Group();
scene.add(handGroup, objectGroup);
const handMaterial = new THREE.MeshStandardMaterial({ color: dark ? 0x9a9a96 : 0xb8b8b2, roughness: 0.6, metalness: 0.1 });

const loader = new STLLoader();
let loaded = 0, failed = 0, total = 0;
const status = document.getElementById("status");
for (const link of DATA.links) {
  const matrix = new THREE.Matrix4().fromArray(link.matrix);
  for (const url of link.meshes) {
    total += 1;
    loader.load(url, (geometry) => {
      geometry.scale(1000, 1000, 1000);
      geometry.computeVertexNormals();
      const mesh = new THREE.Mesh(geometry, handMaterial);
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(matrix);
      handGroup.add(mesh);
      loaded += 1; report();
    }, undefined, () => { failed += 1; report(); });
  }
}
function report() {
  if (loaded + failed < total) { status.textContent = `손 모델 ${loaded}/${total}`; return; }
  if (failed === 0) { status.textContent = ""; return; }
  status.textContent = `손 메시 ${failed}개를 불러오지 못해(인터넷 필요) 점으로 표시합니다.`;
  const pts = DATA.links.flatMap((l) => l.points);
  const geo = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(pts.flat(), 3));
  handGroup.add(new THREE.Points(geo, new THREE.PointsMaterial({ size: 1.6, color: dark ? 0xbbbbbb : 0x555555 })));
}

const accent = new THREE.Color(css("--accent"));
function showFit(fit) {
  objectGroup.clear();
  const s = fit.shape;
  let geometry;
  if (s.type === "cylinder") geometry = new THREE.CylinderGeometry(s.radius, s.radius, s.length, 64, 1, false);
  else geometry = new THREE.SphereGeometry(s.radius, 48, 32);
  const body = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    color: accent, transparent: true, opacity: 0.35, roughness: 0.4, depthWrite: false }));
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 20),
    new THREE.LineBasicMaterial({ color: accent, transparent: true, opacity: 0.6 }));
  const holder = new THREE.Group();
  holder.add(body, edges);
  holder.position.fromArray(s.center);
  if (s.type === "cylinder") holder.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...s.axis));
  objectGroup.add(holder);
  for (const [finger, p] of Object.entries(fit.contact_points)) {
    const dot = new THREE.Mesh(new THREE.SphereGeometry(2.2, 16, 12), new THREE.MeshBasicMaterial({ color: 0xe03131 }));
    dot.position.fromArray(p);
    objectGroup.add(dot);
  }
  document.getElementById("summary").innerHTML = DATA.summary[fit.model].map((t) => `<li>${t}</li>`).join("");
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.model === fit.model));
}

const tabs = document.getElementById("tabs");
DATA.fits.forEach((fit, i) => {
  const b = document.createElement("button");
  b.dataset.model = fit.model;
  b.textContent = `${fit.label}${i === 0 ? " (추정)" : ""} · RMS ${fit.rms_mm.toFixed(1)}mm`;
  b.onclick = () => showFit(fit);
  tabs.appendChild(b);
});
const contacts = Object.entries(DATA.contacts).map(([f, c]) => `${DATA.finger_ko[f] || f}: ${c.reason}`).join(", ");
document.getElementById("source").textContent =
  `${DATA.log} · 위치 [${DATA.positions.map(Math.round).join(", ")}] · 접촉 ${contacts}` +
  (DATA.free.length ? ` · 접촉 없음 ${DATA.free.map((f) => DATA.finger_ko[f] || f).join(", ")}` : "");
showFit(DATA.fits[0]);
document.getElementById("showHand").onchange = (e) => { handGroup.visible = e.target.checked; };
document.getElementById("showObject").onchange = (e) => { objectGroup.visible = e.target.checked; };

const target = new THREE.Vector3(...DATA.fits[0].shape.center);
controls.target.copy(target);
camera.position.copy(target).add(new THREE.Vector3(260, -160, 120));
function resize() {
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
