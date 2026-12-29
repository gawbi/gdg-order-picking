"""SO-101 기구학(MuJoCo는 계산에만 쓴다). PlugBot plugbot/control.py의 감쇠 최소제곱 IK를 집게용으로 고쳐 복사했다.

도구점 = 손목 회전축 위, 턱 끝 깊이(집게 좌표계 [0, 0, -0.0975]). 닫힌 두 턱의 가운데가 이 축이다.
자세 목표: 집게 z축 = 위(턱이 아래를 봄), 집게 x축(턱이 벌어지는 방향, 고정 턱이 -x) = 주어진 수평 방향.
자체 시험: python kin.py
"""

from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).resolve().parent / "assets/mujoco_so101/so101.xml"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TOOL = np.array([0.0, 0.0, -0.0975])
FIXED_JAW_X = -0.00735  # 고정 턱 안쪽 면(집게 좌표계 x, 끝 구 반지름 포함)


class Kin:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(XML))
        self.d = mujoco.MjData(self.m)
        self.body = self.m.body("gripper").id
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in ARM])
        self.dadr = np.array([self.m.joint(j).dofadr[0] for j in ARM])
        self.lo = np.array([self.m.joint(j).range[0] for j in ARM])
        self.hi = np.array([self.m.joint(j).range[1] for j in ARM])
        self.grip_range = self.m.joint("gripper").range.copy()

    def fk(self, q):
        """관절각 5개 → (도구점 위치, 집게 회전행렬 3x3)."""
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        R = self.d.xmat[self.body].reshape(3, 3).copy()
        return self.d.xpos[self.body] + R @ TOOL, R

    def ik(self, q0, pos, x_dir, iters=60, w_rot=0.05, lam=0.01):
        """도구점을 pos에, 턱을 아래로, 집게 x축을 수평 방향 x_dir로. (관절각, 위치 오차 m, 자세 오차 rad)."""
        x = np.array([x_dir[0], x_dir[1], 0.0])
        x /= np.linalg.norm(x)
        z = np.array([0.0, 0.0, 1.0])
        Rt = np.column_stack([x, np.cross(z, x), z])
        q = np.array(q0, dtype=float)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, R = self.fk(q)
            e_p = pos - p
            e_o = 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))
            mujoco.mj_jac(self.m, self.d, jp, jr, p, self.body)
            J = np.vstack([jp[:, self.dadr], w_rot * jr[:, self.dadr]])
            e = np.concatenate([e_p, w_rot * e_o])
            dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_o) < 2e-3:
                break
        p, R = self.fk(q)
        e_o = 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))
        return q, float(np.linalg.norm(pos - p)), float(np.linalg.norm(e_o))


def grasp_pose(center, lever_deg, grasp_radius, lever_width, z):
    """레버가 lever_deg 방향일 때, 고정 턱이 레버 앞면(시계 방향 쪽)에 붙는 집게 자세. (도구점 위치, 집게 x축 방향)."""
    a = np.deg2rad(lever_deg)
    u = np.array([np.cos(a), np.sin(a)])  # 축에서 레버 끝 쪽
    t = np.array([np.sin(a), -np.cos(a)])  # 시계 방향으로 도는 쪽
    # 레버 앞면이 고정 턱 안쪽 면에 닿으면 회전축은 레버 중심선보다 (-FIXED_JAW_X - 반폭)만큼 앞에 있다
    xy = np.asarray(center) + grasp_radius * u + (-FIXED_JAW_X - lever_width / 2) * t
    return np.array([xy[0], xy[1], z]), -t  # 고정 턱(-x)이 진행 방향에 오게


if __name__ == "__main__":  # 자체 시험: 핸들 위치 범위 전체에서 시범 경로가 관절 한계 안에서 풀리는지
    import yaml
    c = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())
    v, k = c["valve"], Kin()
    z = v["lever_top_z"] - v["lever_height"] + 0.002
    q_start, ep, eo = k.ik(np.array([0.0, 0.0, 0.0, 1.57, 0.0]), np.array(c["task"]["start_tool"]), [0, 1])
    assert ep < 1e-3, f"시작 자세 IK 실패 {ep}"
    worst = (0, 0, None)
    for dx in (-v["jitter"], 0, v["jitter"]):
        for dy in (-v["jitter"], 0, v["jitter"]):
            q = q_start
            for th in np.linspace(c["demo"]["pre_angle_deg"], v["turn_deg"], 14):
                for dz in (c["demo"]["hover_z"], 0.0) if th == c["demo"]["pre_angle_deg"] else (0.0,):
                    pos, xd = grasp_pose(np.add(v["center"], [dx, dy]), v["open_dir_deg"] - th, v["grasp_radius"],
                                         v["lever_width"], z + dz)
                    q, ep, eo = k.ik(q, pos, xd)
                    if ep > worst[0]:
                        worst = (ep, eo, (dx, dy, th, dz))
                    margin = np.minimum(q - k.lo, k.hi - q).min()
                    assert ep < 1.5e-3 and eo < 0.05, f"IK 실패 dx={dx} dy={dy} th={th:.0f} 위치 {ep*1000:.1f} mm 자세 {eo:.3f}"
                    assert margin > 0.02, f"관절 한계 dx={dx} dy={dy} th={th:.0f} q={np.round(q, 2)}"
    print(f"통과: 시작 자세 {np.round(q_start, 3).tolist()}, 최악 위치 오차 {worst[0]*1000:.2f} mm, 자세 오차 {worst[1]:.3f} rad {worst[2]}")
