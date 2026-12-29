#!/usr/bin/env python
"""로드맵 2~4단계 개념 영상. Isaac Sim 6.2, 물리 파지 없이 스크립트로 움직이는 키네마틱 애니메이션.

실행(Isaac 파이썬):
  OMNI_KIT_ACCEPT_EULA=YES ~/isaacsim62_env/bin/python roadmap.py 3            -> out/stage3.mp4, out/stage3.png
  OMNI_KIT_ACCEPT_EULA=YES ~/isaacsim62_env/bin/python roadmap.py 3 --preview  -> out/preview3_*.png (몇 장면만)
3 = SO-101 집게+흡착 겸용, 2 = 3륜 이동 베이스 위 SO-101, 4 = 이동 로봇 위 UR10e(창고 통로).

로봇은 매 프레임 관절값과 받침 위치를 직접 넣는다(중력 끔, 장면 물체는 충돌 없음).
집은 물건은 매 프레임 집게(또는 흡착컵) 위치를 따라 옮긴다. 녹화는 run_plugbot_isaac.py의 VideoOut과 같은 구조이고,
이 Isaac 환경에 imageio-ffmpeg가 없어서 시스템 ffmpeg로 바로 넘긴다.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KPS = HERE / "vendor/kps"  # SO-101 USD와 MuJoCo 기구학(kin.py). 원본: ~/나여/experiments/kps_teach_task
sys.path.insert(0, str(KPS))
ap = argparse.ArgumentParser()
ap.add_argument("stage", type=int, choices=[2, 3, 4])
ap.add_argument("--preview", action="store_true", help="영상 대신 몇 장면만 png로 저장")
args = ap.parse_args()
FPS, W, H = 30, 1280, 720
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": W, "height": H})

import mujoco  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from isaacsim.robot_motion.motion_generation import interface_config_loader  # noqa: E402
from isaacsim.robot_motion.motion_generation.lula import LulaKinematicsSolver  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

from hud import hud  # noqa: E402
from kin import ARM, Kin  # noqa: E402

world = World(physics_dt=1.0 / 60, rendering_dt=1.0 / FPS, stage_units_in_meters=1.0)
world.get_physics_context().set_gravity(0.0)
stage = get_current_stage()
UP = np.array([0.0, 0.0, 1.0])


# ---------- 도형 ----------
def gm(M):
    return Gf.Matrix4d(np.asarray(M, float).T.tolist())  # USD는 행벡터 규약


def TR(p=(0, 0, 0), R=None, yaw=None):
    M = np.eye(4)
    if yaw is not None:
        R = Rotation.from_euler("z", yaw).as_matrix()
    if R is not None:
        M[:3, :3] = R
    M[:3, 3] = p
    return M


def group(path, M=np.eye(4)):
    op = UsdGeom.Xform.Define(stage, path).AddTransformOp()
    op.Set(gm(M))
    return op


def box(path, size, pos, rgb):
    g = UsdGeom.Cube.Define(stage, path)
    g.CreateSizeAttr(1.0)
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    g.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    g.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    return g


def cyl(path, r, h, pos, rgb, axis="Z", kind=UsdGeom.Cylinder):
    g = kind.Define(stage, path)
    g.CreateRadiusAttr(float(r))
    g.CreateHeightAttr(float(h))
    g.CreateAxisAttr(axis)
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    g.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    return g


def basket(path, size, h, rgb, t=0.005):
    """바닥 + 벽 4개. 원점 = 바닥 아랫면 가운데."""
    lx, ly = size
    box(path + "/Bottom", (lx, ly, t), (0, 0, t / 2), rgb)
    for i, (sx, sy, px, py) in enumerate([(lx, t, 0, ly / 2 - t / 2), (lx, t, 0, -ly / 2 + t / 2),
                                         (t, ly, lx / 2 - t / 2, 0), (t, ly, -lx / 2 + t / 2, 0)]):
        box(f"{path}/Wall{i}", (sx, sy, h), (px, py, h / 2), rgb)


def lights(dome=350, sun=1300):
    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(dome)
    s = UsdLux.DistantLight.Define(stage, "/World/Sun")
    s.CreateIntensityAttr(sun)
    s.CreateAngleAttr(1.5)
    s.AddRotateXYZOp().Set(Gf.Vec3f(40, 15, 30))


def look_at(pos, target):
    f = np.subtract(target, pos) / np.linalg.norm(np.subtract(target, pos))
    x = np.cross(f, UP)
    x /= np.linalg.norm(x)
    q = Rotation.from_matrix(np.column_stack([x, np.cross(x, f), -f])).as_quat()
    return Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def make_camera(focal):
    c = UsdGeom.Camera.Define(stage, "/World/Cam")
    c.CreateHorizontalApertureAttr(20.955)
    c.CreateVerticalApertureAttr(20.955 * H / W)
    c.CreateFocalLengthAttr(float(focal))
    c.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    c.AddTranslateOp()
    c.AddOrientOp()
    return Camera(prim_path="/World/Cam", resolution=(W, H))


def move_camera(eye, look):
    p = stage.GetPrimAtPath("/World/Cam")
    p.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, eye)))
    p.GetAttribute("xformOp:orient").Set(look_at(eye, look))


# ---------- SO-101 ----------
SO101_USD = str(KPS / "assets/so101/usd/so101_valve/so101_valve.usda")
JAW = np.array([0.0, 0.0, -0.0975])  # 집게 좌표계의 도구점: 닫힌 두 턱 사이(kin.TOOL)
FIXED_JAW_X = -0.00735  # 고정 턱 안쪽 면(kin.py)
CUP = np.array([-0.058, 0.0, -0.052])  # 흡착컵 입구: 고정 턱 바깥(-x)에 붙인 컵의 끝
OPEN, CLOSED = 0.45, -0.17  # 집게 관절(rad). 열림 턱 간격 약 50 mm(kps config)


def grip_for(width):
    return CLOSED + (OPEN - CLOSED) * width / 0.05  # 턱 간격을 관절각에 선형으로 맞춘 가정


def R_down(x_dir):
    """턱이 아래를 보고 턱이 벌어지는 방향이 x_dir(수평)인 집게 자세."""
    x = np.array([x_dir[0], x_dir[1], 0.0]) / np.hypot(x_dir[0], x_dir[1])
    return np.column_stack([x, np.cross(UP, x), UP])


def R_cup(radial):
    """턱은 바깥(radial)으로 눕히고 흡착컵(집게 -x)이 아래를 보는 자세. roll을 90도 돌린 것."""
    z = -np.array([radial[0], radial[1], 0.0]) / np.hypot(radial[0], radial[1])
    x = UP
    return np.column_stack([x, np.cross(z, x), z])


class SO101:
    def __init__(self, name):
        path = f"/World/{name}"
        prim = add_reference_to_stage(SO101_USD, path)
        prim.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
        under = [p for p in stage.Traverse() if p.GetPath().pathString.startswith(path + "/")]
        for p in under:
            if p.GetName() == "root_joint":
                p.SetActive(False)  # 받침을 세계에 고정하지 않는다: 매 프레임 받침 위치를 직접 넣는다
        root = next(p.GetPath().pathString for p in under if p.HasAPI(UsdPhysics.ArticulationRootAPI))
        self.grip_link = next(p.GetPath().pathString for p in under if p.GetName() == "gripper_link")
        self.art = world.scene.add(SingleArticulation(prim_path=root, name=name))
        self.k = Kin()
        self.q = np.array([0.0, -1.0, 1.0, 1.2, 0.0])
        self.k.fk(np.zeros(5))
        self.pan_xy = self.k.d.xanchor[self.k.m.joint("shoulder_pan").id][:2].copy()

    def ready(self):
        self.idx = np.array([self.art.get_dof_index(j) for j in ARM + ["gripper"]])

    def fk(self, q, off):
        self.k.fk(q)
        R = self.k.d.xmat[self.k.body].reshape(3, 3).copy()
        return self.k.d.xpos[self.k.body] + R @ off, R

    def ik(self, pos, Rt, off, w_rot=0.2, lam=0.01):
        """kin.Kin.ik를 임의 자세와 임의 도구점으로 넓힌 감쇠 최소제곱 IK. 받침 좌표계."""
        q, m = self.q.copy(), self.k.m
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(120):
            p, R = self.fk(q, off)
            e_p, e_o = pos - p, 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))
            if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(e_o) < 5e-3:
                break
            mujoco.mj_jac(m, self.k.d, jp, jr, p, self.k.body)
            J = np.vstack([jp[:, self.k.dadr], w_rot * jr[:, self.k.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), np.concatenate([e_p, w_rot * e_o]))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.k.lo, self.k.hi)
        self.q = q
        return q, float(np.linalg.norm(pos - self.fk(q, off)[0]))

    def apply(self, T_base, q, grip):
        quat = Rotation.from_matrix(T_base[:3, :3]).as_quat()[[3, 0, 1, 2]]
        self.art.set_world_pose(position=T_base[:3, 3], orientation=quat)
        full = np.append(q, grip)
        self.art.set_joint_positions(full, joint_indices=self.idx)
        self.art.set_joint_velocities(np.zeros(6), joint_indices=self.idx)
        self.art.apply_action(ArticulationAction(joint_positions=full, joint_indices=self.idx))


def add_cup(link, tip, k=1.0):
    """링크에 링크 -x를 보는 흡착컵(받침대 + 원뿔 + 고무 테두리)을 단다. tip = 컵 입구(링크 좌표), k = 크기 배율."""
    base = link + "/SuctionCup"
    group(base, TR(np.asarray(tip) + (0.012 * k, 0, 0)) @ np.diag([k, k, k, 1]))  # 원점 = 컵 입구에서 12 mm 안쪽
    cyl(base + "/Stem", 0.006, 0.022, (0.016, 0, 0), (0.25, 0.25, 0.28), "X")
    cyl(base + "/Cone", 0.014, 0.012, (0.0, 0, 0), (0.15, 0.15, 0.17), "X", UsdGeom.Cone)
    return cyl(base + "/Lip", 0.0145, 0.003, (-0.006, 0, 0), (0.9, 0.2, 0.2), "X")  # 흡착 중이면 초록


# ---------- 애니메이션 ----------
class Show:
    """받침 위치·도구점 목표·집게·카메라를 구간마다 보간하며 한 장씩 그린다. 목표는 받침 좌표계."""

    def __init__(self, robot, title, order, mount=np.eye(4), base_op=None):
        self.robot, self.mount, self.base_op, self.title = robot, mount, base_op, title
        self.order = order  # hud.py 오더 카드. 단계 함수가 품목 상태와 도구를 바꾼다
        self.s = dict(base=np.zeros(3), pos=None, R=None, grip=OPEN, off=JAW, eye=None, look=None, sub="")
        self.objs, self.n, self.video, self.shots = {}, 0, None, []
        self.worst = 0.0
        self.hooks = []  # 매 프레임 부르는 함수(바퀴 회전 등)

    def obj(self, name, op, M):
        self.objs[name] = dict(op=op, M=M, parent=None, rel=None)

    def T_base(self):
        x, y, yaw = self.s["base"]
        return TR((x, y, 0), yaw=yaw)

    def T_tool(self):
        p, R = self.robot.fk(self.robot.q, self.s["off"])
        return self.T_base() @ self.mount @ TR(p, R)

    def to_base(self, p_world):
        """세계 좌표 점 → 로봇 받침 좌표(지금 받침 위치 기준)."""
        return (np.linalg.inv(self.T_base() @ self.mount) @ np.append(p_world, 1))[:3]

    def use(self, off):
        """도구점을 바꾼다(집게 ↔ 흡착컵). 지금 자세 그대로 새 도구점 위치에서 이어간다."""
        self.s["off"] = off
        self.s["pos"] = self.robot.fk(self.robot.q, off)[0]

    def attach(self, name):
        o = self.objs[name]
        o["parent"], o["rel"] = "tool", np.linalg.inv(self.T_tool()) @ o["M"]

    def release(self, name, on_base=False):
        o = self.objs[name]
        o["parent"], o["rel"] = ("base", np.linalg.inv(self.T_base()) @ o["M"]) if on_base else (None, None)

    def frame(self):
        s = self.s
        q, err = self.robot.ik(s["pos"], s["R"], s["off"])
        self.worst = max(self.worst, err)
        if err > 0.01 and self.n % 5 == 0:
            print(f"[IK] 프레임 {self.n} 오차 {err * 1000:.0f} mm 목표 {np.round(s['pos'], 3)} ({self.s['sub'][:20]})", flush=True)
        T_b = self.T_base()
        self.robot.apply(T_b @ self.mount, q, s["grip"])
        if self.base_op is not None:
            self.base_op.Set(gm(T_b))
        T_t = self.T_tool()
        for o in self.objs.values():
            if o["parent"]:
                o["M"] = (T_t if o["parent"] == "tool" else T_b) @ o["rel"]
                o["op"].Set(gm(o["M"]))
        for h in self.hooks:
            h(self)
        move_camera(s["eye"], s["look"])
        world.step(render=True)
        self.n += 1
        if self.n <= 4:  # RTX 렌더가 처음 몇 장은 비거나 늦다
            return
        im = cam.get_rgba()
        if im is None or im.size == 0:
            return
        im = self.caption(np.ascontiguousarray(im[..., :3]).astype(np.uint8))
        if args.preview:
            if self.n % 45 == 0:
                Image.fromarray(im).save(OUT / f"preview{args.stage}_{self.n:04d}.png")
            return
        if self.video is None:
            self.video = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                 "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                 str(OUT / f"stage{args.stage}.mp4")], stdin=subprocess.PIPE)
        self.video.stdin.write(im.tobytes())

    def caption(self, im):
        return hud(im, self.title, self.s["sub"], self.order)

    def mark(self, i, state, tool=None):
        """오더 카드의 i번째 품목 상태(0 대기, 1 진행 중, 2 완료)와 현재 도구 글자를 바꾼다."""
        self.order["items"][i][2] = state
        if tool:
            self.order["tool"] = tool

    def arc(self, p0, p1, u):
        """팔 회전축 둘레로 각도·반경·높이를 따로 보간한다. 직선으로 옮기면 받침 가까이(닿지 않는 곳)를 지나간다."""
        c = self.robot.pan_xy
        (r0, t0), (r1, t1) = [(np.hypot(*(p[:2] - c)), np.arctan2(*(p[:2] - c)[::-1])) for p in (p0, p1)]
        dt = (t1 - t0 + np.pi) % (2 * np.pi) - np.pi
        r, t = r0 + (r1 - r0) * u, t0 + dt * u
        return np.array([c[0] + r * np.cos(t), c[1] + r * np.sin(t), p0[2] + (p1[2] - p0[2]) * u])

    def go(self, dur, snap=False, **tgt):
        """dur초 동안 목표로 부드럽게 옮긴다. tgt: base=(x,y,yaw), pos, R, grip, eye, look, sub."""
        a = {k: (np.array(v, float) if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in self.s.items()}
        if "sub" in tgt:
            self.s["sub"] = tgt.pop("sub")
        b = dict(a, **{k: np.asarray(v, float) for k, v in tgt.items()})
        sl = Slerp([0, 1], Rotation.from_matrix([a["R"], b["R"]]))
        n = max(1, int(round(dur * FPS)))
        for k in range(1, n + 1):
            u = k / n
            u = u * u * (3 - 2 * u)
            for key in ("base", "grip", "eye", "look"):
                self.s[key] = a[key] + (b[key] - a[key]) * u
            self.s["pos"] = self.arc(a["pos"], b["pos"], u)
            self.s["R"] = sl(u).as_matrix()
            self.frame()
        im = cam.get_rgba() if snap else None  # 대표 장면 후보(첫 번째가 stageN.png)
        if im is not None and im.size:  # GPU 없이 IK만 점검할 때는 비어 있다
            self.shots.append(self.caption(np.ascontiguousarray(im[..., :3]).astype(np.uint8)))

    def drop(self, name, dz, dur=0.3):
        """받침에 놓아 둔 물건을 dz만큼 떨어뜨린다(진공을 끄면 봉투가 토트 바닥으로). 팔은 멈춰 있다."""
        o, n = self.objs[name], max(1, int(round(dur * FPS)))
        z0 = o["rel"][2, 3]
        for k in range(1, n + 1):
            o["rel"][2, 3] = z0 - dz * (k / n) ** 2
            self.frame()

    def finish(self):
        if self.video is not None:
            self.video.stdin.close()
            self.video.wait()
        for i, im in enumerate(self.shots):
            Image.fromarray(im).save(OUT / (f"preview{args.stage}_snap{i}.png" if args.preview or i else f"stage{args.stage}.png"))
        print(f"[끝] {self.n}장 ({self.n / FPS:.1f} s), IK 최대 위치 오차 {self.worst * 1000:.1f} mm", flush=True)


# ---------- 3단계: 집게 + 흡착 겸용 그리퍼 ----------
def stage3():
    lights()
    box("/World/Floor", (6, 6, 0.02), (0, 0, -0.76), (0.25, 0.26, 0.28))
    box("/World/Desk", (1.3, 1.0, 0.04), (0.2, 0.0, -0.02), (0.47, 0.50, 0.55))  # 윗면 z = 0
    robot = SO101("SO101")
    lip = add_cup(robot.grip_link, CUP)
    group("/World/Basket", TR((0.10, -0.21, 0)))
    basket("/World/Basket", (0.24, 0.15), 0.045, (0.80, 0.62, 0.36))
    # 상자(썬스틱 상자 같은): 집게로
    BOX = np.array([0.035, 0.07, 0.045])
    op = group("/World/Box")
    box("/World/Box/Body", BOX, (0, 0, 0), (0.18, 0.62, 0.86))
    box("/World/Box/Label", (0.036, 0.045, 0.026), (0, 0, 0.003), (0.98, 0.84, 0.25))
    # 납작한 봉지(젤리 봉지 같은): 집게로는 못 잡아서 흡착으로
    POUCH = np.array([0.13, 0.09, 0.012])
    pouch_pick, pouch_place = np.array([0.25, -0.03]), np.array([0.15, -0.21])
    th = lambda p: np.arctan2(p[1] - robot.pan_xy[1], p[0] - robot.pan_xy[0])  # noqa: E731
    yaw0 = -(th(pouch_place) - th(pouch_pick))  # 흡착 중에는 pan만큼 봉지가 돈다. 놓았을 때 바구니와 나란하게
    op_p = group("/World/Pouch")
    box("/World/Pouch/Bag", POUCH, (0, 0, 0), (0.95, 0.42, 0.33))
    box("/World/Pouch/Print", (0.07, 0.05, 0.0125), (0.01, 0, 0), (0.99, 0.9, 0.55))
    global cam
    cam = make_camera(17.0)
    world.reset()
    robot.ready()
    cam.initialize()

    show = Show(robot, "3단계  ·  집게 + 흡착 겸용 그리퍼 (SO-101 개조)",
                dict(title="오더 #1042", tool="집게", left=True, items=[["썬스틱 상자 ×1", "집게", 1], ["젤리 파우치 ×1", "흡착", 0]]))
    box_c = np.array([0.19, 0.10, BOX[2] / 2])
    show.obj("box", op, TR(box_c))
    show.obj("pouch", op_p, TR((*pouch_pick, POUCH[2] / 2), yaw=yaw0))
    op.Set(gm(show.objs["box"]["M"]))
    op_p.Set(gm(show.objs["pouch"]["M"]))
    shift = BOX[0] / 2 + FIXED_JAW_X  # 고정 턱이 상자 한쪽 면에 닿으면 도구점은 상자 가운데에서 이만큼 -x
    eye0, look0 = np.array([0.70, -0.55, 0.55]), np.array([0.11, -0.07, 0.14])  # 팔 꼭대기가 위쪽 자막 띠 아래로 오게
    HOME = np.array([0.15, 0.0, 0.075])  # 집게를 수직으로 세우면 높이 8 cm 근처까지만 닿는다(MuJoCo로 확인)
    show.s.update(pos=HOME, R=R_down((1, 0, 0)), eye=eye0, look=look0,
                  sub="단단한 상자 → 집게로 양옆을 잡는다")
    dx = np.array([shift, 0, 0])
    show.go(0.5)
    show.go(1.0, pos=box_c + (0, 0, 0.055) - dx)
    show.go(0.7, pos=box_c + (0, 0, 0.003) - dx)
    show.go(0.4, grip=grip_for(BOX[0] - 0.002))
    show.attach("box")
    show.go(0.6, pos=box_c + (0, 0, 0.056) - dx)
    drop = np.array([0.03, -0.21, BOX[2] / 2 + 0.006])
    show.go(1.0, pos=drop + (0, 0, 0.05) - dx)
    show.go(0.6, pos=drop + (0, 0, 0.004) - dx)
    show.go(0.3, grip=OPEN)
    show.release("box")
    show.mark(0, 2)
    show.mark(1, 1)
    show.go(0.5, pos=drop + (0, 0, 0.05) - dx, sub="납작하고 미끄러운 파우치 → 집게로는 안 잡힘. 손목을 돌려 흡착컵을 아래로")
    show.use(CUP)
    show.order["tool"] = "흡착컵"
    top = np.array([*pouch_pick, POUCH[2] + 0.001])
    show.go(1.3, pos=top + (0, 0, 0.05), R=R_cup(pouch_pick - robot.pan_xy))
    show.go(0.6, pos=top)
    lip.GetDisplayColorAttr().Set([Gf.Vec3f(0.2, 0.85, 0.3)])
    show.order["tool"] = "흡착컵 · 진공 ON"
    show.go(0.2, snap=True)
    show.attach("pouch")
    show.go(0.6, pos=top + (0, 0, 0.06), sub="진공 ON → 들어서 포장 바구니에 놓는다")
    place = np.array([*pouch_place, POUCH[2] + 0.007])
    show.go(1.1, pos=place + (0, 0, 0.06), R=R_cup(pouch_place - robot.pan_xy))
    show.go(0.6, pos=place)
    lip.GetDisplayColorAttr().Set([Gf.Vec3f(0.9, 0.2, 0.2)])
    show.release("pouch")
    show.mark(1, 2, "흡착컵")
    show.go(0.2)
    show.go(0.6, pos=place + (0, 0, 0.06), sub="오더 완료. 물건 표면을 보고 에이전트가 도구를 고른다")
    show.use(JAW)
    show.order["tool"] = "집게"
    show.go(1.3, pos=HOME, R=R_down((1, 0, 0)), eye=eye0 - (0.06, -0.06, 0.04))
    show.go(0.5)
    show.finish()


# ---------- 2단계: 3륜 옴니휠 이동 베이스(LeKiwi 비슷하게) 위의 SO-101 ----------
def lekiwi(path):
    """둥근 몸체 + 120도 간격 옴니휠 3개. 원점 = 바닥, 앞 = +x. (몸체 op, [(바퀴 op, 바퀴 위치, 각도)])"""
    op = group(path)
    cyl(path + "/Body", 0.17, 0.08, (0, 0, 0.073), (0.93, 0.93, 0.92))
    cyl(path + "/Deck", 0.21, 0.008, (0, 0, 0.119), (0.13, 0.13, 0.15))
    wheels = []
    for i, a in enumerate(np.deg2rad([60, 180, 300])):
        w, pos = f"{path}/Wheel{i}", np.array([0.18 * np.cos(a), 0.18 * np.sin(a), 0.05])
        wheels.append((group(w, TR(pos, yaw=a)), pos, a))
        cyl(w + "/Tire", 0.05, 0.035, (0, 0, 0), (0.08, 0.08, 0.09), "X")  # 바퀴 축 = 반지름 방향
        for k in range(6):  # 옴니휠 롤러처럼 보이는 테두리 마디(돌아가는 게 보이게)
            t = k * np.pi / 3
            box(f"{w}/Roller{k}", (0.038, 0.012, 0.012), (0, 0.047 * np.sin(t), 0.047 * np.cos(t)),
                (0.85, 0.75, 0.2) if k == 0 else (0.35, 0.35, 0.38))
    return op, wheels


def stage2():
    lights()
    box("/World/Floor", (8, 8, 0.02), (0, 0, -0.01), (0.36, 0.37, 0.40))
    for y in (-0.42, 0.42):  # 바닥 통로 선
        box(f"/World/Lane{int(y > 0)}", (3.0, 0.03, 0.002), (0.0, y, 0.001), (0.95, 0.78, 0.15))
    # 낮은 2단 선반 2개(윗판 높이 13 cm: 이동 베이스 위 팔이 위에서 집을 수 있는 높이)
    for j, yc in enumerate((-0.05, 0.62)):
        p = f"/World/Shelf{j}"
        group(p, TR((0.75, yc, 0)))
        for z in (0.03, 0.13):
            box(f"{p}/Board{int(z * 100)}", (0.26, 0.60, 0.012), (0, 0, z), (0.95, 0.95, 0.95))
        for sx in (-0.125, 0.125):
            for sy in (-0.29, 0.29):
                box(f"{p}/Post{sx > 0}{sy > 0}", (0.02, 0.02, 0.14), (sx, sy, 0.07), (0.9, 0.9, 0.9))
    deco = [((0.71, 0.17), (0.05, 0.08, 0.05), (0.95, 0.55, 0.15)), ((0.70, -0.24), (0.06, 0.06, 0.07), (0.3, 0.7, 0.4)),
            ((0.75, 0.50), (0.07, 0.10, 0.06), (0.85, 0.3, 0.35)), ((0.72, 0.75), (0.05, 0.05, 0.08), (0.6, 0.45, 0.8))]
    for i, ((x, y), sz, rgb) in enumerate(deco):
        box(f"/World/Item{i}", sz, (x, y, 0.136 + sz[2] / 2), rgb)
        box(f"/World/Low{i}", (sz[0], sz[1], 0.05), (x, y - 0.03, 0.036 + 0.025), [c * 0.8 for c in rgb])
    # 포장대
    box("/World/PackTable", (0.5, 0.35, 0.02), (0.15, -1.45, 0.30), (0.62, 0.48, 0.33))
    for dx in (-0.22, 0.22):
        box(f"/World/PackLeg{dx > 0}", (0.03, 0.3, 0.3), (0.15 + dx, -1.45, 0.15), (0.4, 0.4, 0.42))
    box("/World/Carton", (0.2, 0.15, 0.12), (0.15, -1.45, 0.37), (0.72, 0.55, 0.35))

    base_op, wheels = lekiwi("/World/LeKiwi")
    MOUNT = TR((0.07, -0.05, 0.123))
    group("/World/LeKiwi/Basket", TR((0.07, 0.10, 0.123)))
    basket("/World/LeKiwi/Basket", (0.11, 0.09), 0.04, (0.80, 0.62, 0.36))
    robot = SO101("SO101")
    BOX = np.array([0.035, 0.07, 0.045])
    op = group("/World/Box")
    box("/World/Box/Body", BOX, (0, 0, 0), (0.18, 0.62, 0.86))
    box("/World/Box/Label", (0.036, 0.045, 0.026), (0, 0, 0.003), (0.98, 0.84, 0.25))
    global cam
    cam = make_camera(18.0)
    world.reset()
    robot.ready()
    cam.initialize()

    show = Show(robot, "2단계  ·  바퀴 달린 SO-101: 로봇이 선반으로 간다", dict(title="오더 #1041", tool="집게", items=[["썬스틱 상자 ×1", "집게", 0]]),
                MOUNT, base_op)
    box_w = np.array([0.66, -0.05, 0.136 + BOX[2] / 2])  # 선반 앞쪽 끝에서 4 cm 안
    show.obj("box", op, TR(box_w, yaw=np.pi / 2))  # 좁은 면(3.5 cm)이 세계 y 방향
    op.Set(gm(show.objs["box"]["M"]))
    prev = {"T": None, "spin": np.zeros(3)}

    def spin_wheels(sh):
        """받침이 움직인 만큼 바퀴를 굴린다: 바퀴 접선 방향 속도 / 바퀴 반지름."""
        T = sh.T_base()
        if prev["T"] is not None:
            d = np.linalg.inv(prev["T"]) @ T  # 받침 좌표계에서 본 이번 프레임 이동
            v, w = d[:2, 3], np.arctan2(d[1, 0], d[0, 0])
            for i, (wop, pos, a) in enumerate(wheels):
                t = np.array([-np.sin(a), np.cos(a)])
                prev["spin"][i] += (v @ t + w * 0.18) / 0.05
                wop.Set(gm(TR(pos, yaw=a) @ TR(R=Rotation.from_euler("x", prev["spin"][i]).as_matrix())))
        prev["T"] = T
    show.hooks.append(spin_wheels)

    HOME = np.array([0.15, 0.0, 0.075])
    STOP = np.array([0.40, 0.0, 0.0])
    xg = np.array([0.0, 1.0, 0.0])  # 턱이 벌어지는 방향 = 상자의 좁은 면 방향(받침이 정면을 볼 때)
    shift = BOX[0] / 2 + FIXED_JAW_X
    show.s.update(base=np.array([-0.75, 0.80, -0.5]), pos=HOME, R=R_down((1, 0, 0)),
                  eye=np.array([1.55, -1.45, 1.05]), look=np.array([0.05, -0.05, 0.10]),
                  sub="오더 접수 → 옴니휠 베이스가 선반 A까지 스스로 이동")
    show.go(0.4)
    show.go(3.0, base=STOP, eye=(1.25, -1.05, 0.80), look=(0.42, -0.05, 0.12), snap=False)
    tgt = lambda p: show.to_base(p)  # noqa: E731  선반 위 점을 팔 좌표로(받침이 멈춘 뒤)
    show.mark(0, 1)
    show.go(0.7, pos=tgt(box_w + (0, 0, 0.035)) - xg * shift, R=R_down(xg), sub="1단계와 같은 집기 동작 그대로. 몸체만 바퀴 위로 올라갔다",
            eye=(1.00, -0.78, 0.62), look=(0.50, -0.02, 0.14))
    show.go(0.6, pos=tgt(box_w + (0, 0, 0.003)) - xg * shift)
    show.go(0.35, grip=grip_for(BOX[0] - 0.002))
    show.attach("box")
    show.go(0.5, pos=tgt(box_w + (0, 0, 0.035)) - xg * shift, snap=True)
    drop = np.array([0.07, 0.10, 0.005 + BOX[2] / 2 + 0.002])  # 받침 위 바구니(받침 좌표) -> 팔 좌표
    drop_r = (np.linalg.inv(MOUNT) @ np.append(drop, 1))[:3]
    show.go(1.1, pos=drop_r + (0, 0, 0.05) - xg * shift)
    show.go(0.5, pos=drop_r - xg * shift)
    show.go(0.3, grip=OPEN)
    show.release("box", on_base=True)
    show.mark(0, 2)
    show.go(0.6, pos=HOME, R=R_down((1, 0, 0)), sub="차체 바구니에 담고 포장대로 배송")
    show.go(3.0, base=(0.18, -0.98, -np.pi / 2), eye=(1.35, -1.55, 0.95), look=(0.18, -1.05, 0.18))
    show.go(0.4)
    show.finish()


# ---------- 4단계: 자율주행 로봇(AMR) 위 협동로봇, 창고 오더 피킹 ----------
UR_USD = HERE / "vendor/isaac/Robots/UniversalRobots/ur10e/ur10e.usd"  # 원본: ~/isaacsim_assets/Assets/Isaac/6.2
TCP = np.array([0.0, 0.0, 0.1337])  # tool0 → Robotiq 2F-85 grip_frame(USD에서 잰 값). 손가락은 tool0 x로 벌어진다
FINGERS = ["finger_joint", "right_outer_knuckle_joint", "right_inner_finger_joint",
           "right_inner_finger_knuckle_joint", "left_inner_finger_knuckle_joint", "left_inner_finger_joint"]
FSIGN = np.array([1, 1, 1, -1, -1, -1])  # USD의 PhysxMimicJoint gearing(-1,-1,+1,+1,+1)에서 나온 부호


def robotiq_for(width):
    return 0.8 * (1 - width / 0.085)  # shortcut: 손가락 간격을 관절각에 선형으로 맞춘 근사, 실제 파지력 계산이 필요하면 바꾼다


class UR10e:
    """SO101과 같은 꼴(q, pan_xy, ready, fk, ik, apply). IK는 Isaac Lula(run_scaleup.py와 같은 설정), 집게는 USD의 Robotiq_2f_85 변형."""

    def __init__(self, name):
        prim = add_reference_to_stage(str(UR_USD), f"/World/{name}")
        prim.GetVariantSets().GetVariantSet("Gripper").SetVariantSelection("Robotiq_2f_85")
        # root_joint(세계 고정)는 둔다: 고정 받침 관절도 set_world_pose로 순간이동되고, 끄면 PhysX가 손목을 뿌리로 잡는다
        self.art = world.scene.add(SingleArticulation(prim_path=f"/World/{name}/root_joint", name=name))
        self.lula = LulaKinematicsSolver(**interface_config_loader.load_supported_lula_kinematics_solver_config("UR10e"))
        self.q = np.array([0.0, -2.0, 2.0, -1.57, -1.57, 0.0])  # run_scaleup Q_HOME, IK 첫 시작점
        self.pan_xy = np.zeros(2)

    def ready(self):
        self.idx = [self.art.get_dof_index(j) for j in self.lula.get_joint_names() + FINGERS]

    def fk(self, q, off):
        p, R = self.lula.compute_forward_kinematics("tool0", q)
        return np.asarray(p) + np.asarray(R) @ off, np.asarray(R)

    def ik(self, pos, Rt, off, **_):
        quat = Rotation.from_matrix(Rt).as_quat()[[3, 0, 1, 2]]
        q, ok = self.lula.compute_inverse_kinematics("tool0", pos - Rt @ off, quat, warm_start=self.q)
        if ok:
            if np.abs(q - self.q).max() > 0.3:
                print(f"[IK] 관절이 한 프레임에 {np.abs(q - self.q).max():.2f} rad 튐 (관절 {np.argmax(np.abs(q - self.q))}, 목표 {np.round(pos, 2)}) {np.round(self.q, 2)} -> {np.round(q, 2)}", flush=True)
            self.q = np.asarray(q)
        return self.q, float(np.linalg.norm(pos - self.fk(self.q, off)[0]))

    def apply(self, T_base, q, grip):
        self.art.set_world_pose(position=T_base[:3, 3], orientation=Rotation.from_matrix(T_base[:3, :3]).as_quat()[[3, 0, 1, 2]])
        full = np.concatenate([q, grip * FSIGN])
        self.art.set_joint_positions(full, joint_indices=self.idx)
        self.art.set_joint_velocities(np.zeros(len(full)), joint_indices=self.idx)
        self.art.apply_action(ArticulationAction(joint_positions=full, joint_indices=self.idx))


def amr(path, rgb=(0.20, 0.22, 0.25)):
    """사각 자율주행 로봇. 원점 = 바닥 가운데, 앞 = +x, 윗면 z = 0.35."""
    op = group(path)
    box(path + "/Body", (0.90, 0.64, 0.28), (0, 0, 0.20), rgb)
    box(path + "/Top", (0.92, 0.66, 0.02), (0, 0, 0.34), (0.75, 0.77, 0.80))
    box(path + "/Bumper", (0.04, 0.60, 0.08), (0.46, 0, 0.12), (0.95, 0.75, 0.10))
    cyl(path + "/Lidar", 0.05, 0.05, (0.36, 0, 0.375), (0.1, 0.1, 0.12))
    for s in (-1, 1):
        box(f"{path}/Led{s > 0}", (0.70, 0.012, 0.025), (0, s * 0.321, 0.27), (0.2, 0.85, 1.0))
        for x in (-0.3, 0.3):
            cyl(f"{path}/Wheel{s > 0}{x > 0}", 0.07, 0.05, (x, s * 0.27, 0.07), (0.06, 0.06, 0.07), "Y")
    return op


LEVELS = (0.12, 0.72, 1.32, 1.92)  # 선반 판 윗면 높이


def rack(path, y_front, y_back, rng, skip):
    """4칸 x 4단 팔레트 랙(파란 기둥, 주황 보) + 무작위 골판지 상자. skip(x0, x1, 단) 자리는 비운다."""
    group(path)
    for i, x in enumerate(np.arange(-4, 4.01, 2.0)):
        for j, y in enumerate((y_front, y_back)):
            box(f"{path}/Up{i}{j}", (0.08, 0.08, 2.30), (x, y, 1.15), (0.15, 0.35, 0.70))
    sgn = np.sign(y_back - y_front)
    for k, L in enumerate(LEVELS):
        for b, xc in enumerate(np.arange(-3, 3.01, 2.0)):
            for j, y in enumerate((y_front, y_back)):
                box(f"{path}/Beam{k}{b}{j}", (1.92, 0.05, 0.10), (xc, y, L - 0.06), (0.95, 0.45, 0.10))
            box(f"{path}/Deck{k}{b}", (1.92, abs(y_back - y_front), 0.02), (xc, (y_front + y_back) / 2, L - 0.01), (0.55, 0.57, 0.60))
            x = xc - 0.92 + rng.uniform(0.02, 0.10)
            while True:
                w, d, h = rng.uniform(0.28, 0.50), rng.uniform(0.32, 0.48), rng.uniform(0.18, 0.42)
                if x + w > xc + 0.92:
                    break
                if not (k == skip[2] and x + w > skip[0] and x < skip[1]):
                    c = rng.uniform(-1, 1)
                    box(f"{path}/Carton{k}{b}_{int(x * 100) + 400}", (w, d, h), (x + w / 2, y_front + sgn * (d / 2 + 0.03), L + h / 2),
                        (0.64 + 0.06 * c, 0.48 + 0.05 * c, 0.31 + 0.04 * c))
                x += w + rng.uniform(0.04, 0.14)


CUP4 = np.array([0.0, -0.10, 0.055])  # tool0 → 흡착컵 입구. 그리퍼 몸체 옆면(tool0 -y)에 달려 -y를 본다
W3_IN_GRIP = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])  # Robotiq base_link 좌표 = 이것 @ tool0 좌표(USD에서 잰 wrist_3_link 축, Lula tool0과 같음)


def R_cupdn(d):
    """흡착컵(tool0 -y)이 아래를 보고 손가락(tool0 z)은 수평 d를 보는 손목 자세."""
    d = np.array([d[0], d[1], 0.0]) / np.hypot(d[0], d[1])
    return np.column_stack([np.cross(UP, d), UP, d])


def roll(R, a):
    """도구 축(tool0 z) 둘레로 a만큼 돌린 자세: 손목 마지막 관절만 돈다."""
    return R @ Rotation.from_euler("z", a).as_matrix()


def stage4():
    lights(dome=420, sun=1500)
    box("/World/Floor", (16, 12, 0.02), (0, 0, -0.01), (0.33, 0.34, 0.36))
    for y in (-0.85, 0.85):  # 통로 경계선
        box(f"/World/Lane{int(y > 0)}", (9.0, 0.05, 0.002), (0.0, y, 0.001), (0.95, 0.78, 0.15))
    rng = np.random.default_rng(4)
    rack("/World/RackB", 1.0, 1.6, rng, (0.25, 1.35, 1))  # 집는 쪽(+y). 오더 품목 두 칸 비움
    rack("/World/RackA", -1.0, -1.6, rng, (0, 0, -1))
    ITEM = np.array([0.065, 0.18, 0.12])  # 집을 상자: 폭 6.5 cm(Robotiq 2F-85 최대 8.5 cm 안), 깊이 18 cm
    L = LEVELS[1]
    for i, (x, rgb) in enumerate([(0.42, (0.35, 0.55, 0.80)), (0.78, (0.55, 0.60, 0.62))]):  # 옆 칸의 다른 품목
        box(f"/World/Sku{i}", ITEM, (x, 1.05 + ITEM[1] / 2, L + ITEM[2] / 2), rgb)
    item_w = np.array([0.60, 1.05 + ITEM[1] / 2, L + ITEM[2] / 2])
    op_item = group("/World/Item")
    box("/World/Item/Body", ITEM, (0, 0, 0), (0.70, 0.52, 0.32))
    box("/World/Item/Label", (0.05, 0.004, 0.05), (0, -ITEM[1] / 2 - 0.002, 0.01), (0.15, 0.80, 0.35))
    POUCH = np.array([0.22, 0.16, 0.025])  # 택배 비닐봉투: 납작하고 미끄러워 집게가 물 곳이 없다
    pouch_w = np.array([1.06, 1.06 + POUCH[1] / 2, L + POUCH[2] / 2])
    op_pouch = group("/World/Pouch")
    box("/World/Pouch/Bag", POUCH, (0, 0, 0), (0.80, 0.82, 0.86))
    box("/World/Pouch/Label", (0.10, 0.07, POUCH[2] + 0.001), (0.04, 0, 0), (0.98, 0.98, 0.96))  # 운송장
    for k in range(6):
        box(f"/World/Pouch/Bar{k}", (0.003 + 0.003 * (k % 2), 0.035, POUCH[2] + 0.002), (0.012 + 0.01 * k, 0.01, 0), (0.1, 0.1, 0.1))
    DARK, GREEN = Gf.Vec3f(0.12, 0.12, 0.13), Gf.Vec3f(0.15, 0.95, 0.35)
    pick_lights = [box(f"/World/PickLight{i}", (0.06, 0.02, 0.03), (x, 0.97, L - 0.06), (0.12, 0.12, 0.13))
                   for i, x in enumerate((item_w[0], pouch_w[0]))]  # 선반 표시등: 켜진 칸이 지금 집을 오더 품목

    base_op = amr("/World/AMR")
    cyl("/World/AMR/Pedestal", 0.11, 0.08, (0.15, 0, 0.39), (0.25, 0.25, 0.28))
    MOUNT = TR((0.15, 0.0, 0.43))
    TOTE = TR((-0.22, 0.0, 0.35))
    group("/World/AMR/Tote", TOTE)
    basket("/World/AMR/Tote", (0.40, 0.30), 0.18, (0.15, 0.35, 0.75), t=0.01)
    op2 = amr("/World/AMR2", (0.24, 0.26, 0.30))  # 뒤쪽 교차 통로를 지나가는 다른 AMR(로봇 여러 대가 같이 도는 창고)
    group("/World/AMR2/Tote", TR((0, 0, 0.35)))
    basket("/World/AMR2/Tote", (0.40, 0.30), 0.18, (0.15, 0.35, 0.75), t=0.01)
    box("/World/AMR2/Load", (0.30, 0.22, 0.15), (0, 0, 0.44), (0.66, 0.50, 0.32))
    robot = UR10e("UR10e")
    # 듀얼 그리퍼: Robotiq 몸체 옆면(손가락이 벌어지지 않는 쪽)에 브래킷 + 진공 호스 + 흡착컵
    gb = "/World/UR10e/ee_link/Robotiq_2F_85/base_link"  # 원점 = tool0, 축 = grip_frame
    tip = W3_IN_GRIP @ CUP4
    box(gb + "/CupPlate", (0.006, 0.05, 0.05), (-0.041, 0, tip[2]), (0.22, 0.22, 0.24))
    cyl(gb + "/CupHose", 0.004, 0.07, (-0.047, 0.018, tip[2] - 0.035), (0.15, 0.45, 0.85))
    lip = add_cup(gb, tip, k=1.5)
    global cam
    cam = make_camera(18.0)
    world.reset()
    robot.ready()
    cam.initialize()

    show = Show(robot, "4단계  ·  AMR 위 협동로봇 + 집게·흡착 듀얼 그리퍼",
                dict(title="오더 #1043", tool="집게", left=True, items=[["골판지 상자 ×1", "집게", 0], ["택배 비닐봉투 ×1", "흡착", 0]]),
                MOUNT, base_op)
    show.obj("item", op_item, TR(item_w))
    show.obj("pouch", op_pouch, TR(pouch_w))
    for o in show.objs.values():
        o["op"].Set(gm(o["M"]))
    show.hooks.append(lambda sh: op2.Set(gm(TR((4.8, -5.2 + 0.5 * sh.n / FPS, 0), yaw=np.pi / 2))))  # 10초쯤 통로 끝을 가로지름

    R_side = np.column_stack([(1, 0, 0), (0, 0, -1), (0, 1, 0)])  # 집게가 +y(선반 안)를 보고 손가락은 x로 벌어짐, 흡착컵은 위
    R_dn = np.column_stack([(1, 0, 0), (0, -1, 0), (0, 0, -1)])  # 집게가 아래를 봄
    assert np.allclose(roll(R_side, np.pi), R_cupdn((0, 1)))  # 손목을 180° 돌리면 흡착컵이 아래를 본다
    HOME = np.array([0.0, 0.40, 0.50])  # 팔꿈치 위 자세. 다른 곳이면 Lula가 다른 해 갈래로 넘어가 팔이 휙 돈다(렌더 없이 Lula로 48곳 점검)
    STOP = np.array([0.45, 0.35, 0.0])
    tgt = show.to_base
    in_tote = lambda p: (np.linalg.inv(MOUNT) @ TOTE @ np.append(p, 1))[:3]  # noqa: E731  토트 좌표 → 팔 좌표
    eye_tote, look_tote = (1.85, -0.55, 1.75), (0.35, 0.45, 0.60)

    show.s.update(base=np.array([-2.8, 0.35, 0.0]), pos=HOME, R=R_dn, grip=0.0, off=TCP,
                  eye=np.array([1.4, -0.70, 1.75]), look=np.array([-2.0, 0.55, 0.45]),
                  sub="오더 #1043 접수 (상자 1 + 비닐봉투 1) → AMR이 B열 통로로 자율주행")
    show.go(0.3)
    show.go(2.6, base=STOP, eye=(2.05, -0.60, 1.60), look=(0.45, 0.65, 0.70))
    # 품목 1: 단단한 상자 → 집게
    pick_lights[0].GetDisplayColorAttr().Set([GREEN])
    show.mark(0, 1)
    grasp = item_w + (0, -ITEM[1] / 2 + 0.04, 0)  # 앞면에서 4 cm 안을 옆에서 잡는다
    show.go(1.4, pos=tgt(grasp + (0, -0.14, 0)), R=R_side, sub="표시등이 켜진 칸의 골판지 상자: 단단하다 → 집게로 옆에서 잡는다")
    show.go(0.6, pos=tgt(grasp))
    show.go(0.4, grip=robotiq_for(ITEM[0] - 0.004))
    show.attach("item")
    pick_lights[0].GetDisplayColorAttr().Set([DARK])
    show.go(0.4, pos=tgt(grasp + (0, 0, 0.03)))
    show.go(0.6, pos=tgt(grasp + (0, -0.20, 0.03)))
    drop = in_tote((0.12, 0, 0.015 + 0.14))  # 상자를 토트 한쪽에 세운다(봉투 자리를 남김). 0.14 = 잡은 곳~상자 아랫면
    show.go(1.3, pos=drop + (0, 0, 0.18), R=R_dn, eye=eye_tote, look=look_tote, sub="토트 한쪽에 세워 넣는다")
    show.go(0.5, pos=drop)
    show.go(0.3, grip=0.0)
    show.release("item", on_base=True)
    show.mark(0, 2)
    # 품목 2: 납작한 비닐봉투 → 손목을 돌려 흡착컵
    show.mark(1, 1)
    pick_lights[1].GetDisplayColorAttr().Set([GREEN])
    show.go(1.4, pos=tgt(pouch_w + (0, -0.30, 0.12)), R=R_side, eye=(2.0, -0.35, 1.55), look=(0.85, 0.80, 0.75),
            sub="다음은 납작한 비닐봉투: 집게가 물 곳이 없다 → 손목을 180° 돌려 흡착컵으로")
    show.go(0.5, R=roll(R_side, np.pi / 2))
    show.go(0.5, R=roll(R_side, np.pi))
    show.use(CUP4)
    show.order["tool"] = "흡착컵"
    top = pouch_w + (0, 0, POUCH[2] / 2 + 0.001)
    show.go(0.9, pos=tgt(top + (0, 0, 0.08)))
    show.go(0.5, pos=tgt(top))
    lip.GetDisplayColorAttr().Set([Gf.Vec3f(0.2, 0.85, 0.3)])
    show.order["tool"] = "흡착컵 · 진공 ON"
    show.go(0.25, snap=True)
    show.attach("pouch")
    pick_lights[1].GetDisplayColorAttr().Set([DARK])
    show.go(0.5, pos=tgt(top + (0, 0, 0.08)), sub="진공 ON → 들어 올려 토트에 넣는다")
    show.go(0.6, pos=tgt(top + (0, -0.30, 0.08)))
    # 컵을 바닥까지 내리면 손목이 토트 벽(18 cm)에 걸린다: 바닥 14 cm 위에서 진공을 끄고 떨어뜨린다
    release = in_tote((-0.07, 0, 0.01 + 0.14))
    # 손가락이 +y인 채로 팔이 뒤로 돌면 도구 축이 손목 1번 축과 나란해져(특이점) 손목이 튄다: 팔이 뻗은 방향(-x)으로 돌린다
    R_tote = R_cupdn((-1, 0))
    show.go(1.4, pos=release + (0, 0, 0.10), R=R_tote, eye=eye_tote, look=look_tote)
    show.go(0.5, pos=release)
    lip.GetDisplayColorAttr().Set([Gf.Vec3f(0.9, 0.2, 0.2)])
    show.release("pouch", on_base=True)
    show.mark(1, 2, "흡착컵")
    show.drop("pouch", 0.14 - POUCH[2])
    show.go(0.4, pos=release + (0, 0, 0.10), sub="오더 완료 → 다음 오더로 출발")
    show.use(TCP)
    show.order["tool"] = "집게"
    show.go(1.2, pos=HOME)  # 컵 자세 그대로. 여기서 R_dn으로 돌리면 손목 2번이 0을 지나며 손목이 휙 돈다(Lula만 돌려 12방향 비교)
    show.go(2.3, base=(3.4, 0.35, 0.0), eye=(1.3, -0.75, 1.85), look=(3.3, 0.45, 0.50))
    show.go(0.2)
    show.finish()


{2: stage2, 3: stage3, 4: stage4}[args.stage]()
app.close()
