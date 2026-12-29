#!/usr/bin/env python
"""SO-101 팔로워 수동 조작 도구. 값은 모터 원시 위치(0~4095).

  arm.py read                      현재 상태만 출력
  arm.py pan=+80 grip=2900 snap    관절 이동(+/-는 상대, 숫자만은 절대) 후 사진
  arm.py fwd=3 up=-2 pitch=-60     집게 끝을 앞으로 3cm, 아래로 2cm, 기울기 -60도로
  arm.py snap:/path/x.jpg          사진만
  arm.py off                       토크 끄기 (팔이 처지니 손으로 받칠 것)
"""
import math
import os
import sys
import time

import scservo_sdk as scs

PORT = os.environ.get("ARM_PORT", "/dev/ttyACM0")
# shortcut: 카메라 번호 고정, USB를 다시 꽂아 번호가 바뀌면 ARM_CAM으로 지정
CAM = os.environ.get("ARM_CAM", "/dev/video2")
JOINTS = {"pan": 1, "lift": 2, "elbow": 3, "wrist": 4, "roll": 5, "grip": 6}
MAX_STEP = 400  # 한 번에 허용하는 최대 이동폭(약 35도)
SPEED, ACC = 500, 20  # 느리게: 약 44도/초
TOL, TIMEOUT = 40, 4.0  # 모터 P 게인이 낮아 목표에 20~30 못 미쳐 멈추는 것은 정상
SQUEEZE = 150  # 물건을 문 뒤 목표를 이만큼 더 닫힌 쪽에 둬서 계속 조인다

A_MIN, A_MAX, A_TORQUE, A_ACC, A_GOAL, A_SPEED, A_POS, A_LOAD, A_TEMP = 9, 11, 40, 41, 42, 46, 56, 60, 63


def clamp_goal(cur, spec, lo, hi):
    """'+80'/'-80'은 현재 위치 기준, '2900'은 절대. 이동폭과 관절 범위로 자른다."""
    goal = cur + int(spec) if spec[0] in "+-" else int(spec)
    goal = max(cur - MAX_STEP, min(cur + MAX_STEP, goal))
    return max(lo + 15, min(hi - 15, goal))


# 팔을 옆에서 본 평면 계산. 치수와 영점은 so101_new_calib.urdf에서 가져왔다.
# 영점(2048)에서 위팔은 거의 수직(76도), 아래팔과 집게는 거의 수평이다.
L1, L2, L3 = 0.116, 0.135, 0.159  # 어깨~팔꿈치, 팔꿈치~손목, 손목~집게 끝 (m)
A0, B0, G0 = 76.0, 2.2, -2.9  # 영점에서 각 마디가 수평과 이루는 각(도)
Z0 = 0.1166  # 어깨 축 높이(m). 받침 바닥 기준
U = 4096 / 360  # 원시값/도


def fk(lift, elbow, wrist):
    """원시 관절값 -> 집게 끝의 (앞 m, 바닥에서 높이 m, 기울기 도). 기울기 -90이 수직 아래."""
    q2, q3, q4 = ((v - 2048) / U for v in (lift, elbow, wrist))
    a, b, g = A0 - q2, B0 - q2 - q3, G0 - q2 - q3 - q4
    ra, rb, rg = (math.radians(v) for v in (a, b, g))
    x = L1 * math.cos(ra) + L2 * math.cos(rb) + L3 * math.cos(rg)
    z = Z0 + L1 * math.sin(ra) + L2 * math.sin(rb) + L3 * math.sin(rg)
    return x, z, g


def ik(x, z, g):
    """집게 끝 위치와 기울기 -> 원시 관절값 (lift, elbow, wrist)."""
    rg = math.radians(g)
    wx, wz = x - L3 * math.cos(rg), z - Z0 - L3 * math.sin(rg)
    c = (wx * wx + wz * wz - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    assert abs(c) <= 1, "팔이 닿지 않는 위치"
    e = math.degrees(math.acos(c))
    a = math.degrees(math.atan2(wz, wx) + math.atan2(L2 * math.sin(math.radians(e)), L1 + L2 * math.cos(math.radians(e))))
    q2 = A0 - a
    q3 = B0 - q2 - (a - e)
    q4 = G0 - q2 - q3 - g
    return [round(2048 + q * U) for q in (q2, q3, q4)]


assert ik(*fk(1262, 2906, 2684)) == [1262, 2906, 2684]
assert abs(fk(867, 3148, 2684)[1] - 0.019) < 0.01  # 쉬는 자세에서 집게 끝은 바닥 2cm 위 (URDF 계산값)
assert clamp_goal(2000, "+9999", 0, 4095) == 2400
assert clamp_goal(2000, "100", 500, 4095) == 1600
assert clamp_goal(800, "-300", 777, 3178) == 792


def main(argv):
    port, ph = scs.PortHandler(PORT), scs.PacketHandler(0)
    assert port.openPort() and port.setBaudRate(1_000_000), f"{PORT} 열기 실패"
    def rd(fn, i, a):
        # 통신이 가끔 깨져 엉뚱한 값이 읽히므로, 성공 응답이 올 때까지 다시 읽는다
        for _ in range(5):
            val, res, err = fn(port, i, a)
            if res == scs.COMM_SUCCESS:
                return val
        raise RuntimeError(f"모터 {i} 주소 {a} 읽기 실패")

    rd2 = lambda i, a: rd(ph.read2ByteTxRx, i, a)
    rd1 = lambda i, a: rd(ph.read1ByteTxRx, i, a)

    moves = dict(t.split("=", 1) for t in argv if "=" in t)
    cart = {k: float(moves.pop(k)) for k in ("fwd", "up", "x", "z", "pitch") if k in moves}
    assert set(moves) <= set(JOINTS), f"모르는 관절: {set(moves) - set(JOINTS)}"
    if cart:
        # fwd/up은 현재 위치 기준 cm, x/z는 절대 위치 cm(어깨 축에서 앞, 바닥에서 높이), pitch는 절대 각도(도)
        x, z, g = fk(*(rd2(JOINTS[n], A_POS) for n in ("lift", "elbow", "wrist")))
        tx = cart["x"] / 100 if "x" in cart else x + cart.get("fwd", 0) / 100
        tz = cart["z"] / 100 if "z" in cart else z + cart.get("up", 0) / 100
        target = ik(tx, tz, cart.get("pitch", g))
        moves.update(zip(("lift", "elbow", "wrist"), map(str, target)))
        print(f"집게 끝: 앞 {x*100:.1f}cm 위 {z*100:.1f}cm 기울기 {g:.0f}도 -> 목표 관절 {target}")

    if "off" in argv:
        for i in JOINTS.values():
            ph.write1ByteTxRx(port, i, A_TORQUE, 0)
        print("토크 꺼짐")

    if moves:
        # 토크를 켜기 전에 목표를 현재 위치로 맞춰 튀는 것을 막는다
        for i in JOINTS.values():
            if rd1(i, A_TORQUE) == 0:
                ph.write2ByteTxRx(port, i, A_GOAL, rd2(i, A_POS))
                ph.write1ByteTxRx(port, i, A_ACC, ACC)
                ph.write2ByteTxRx(port, i, A_SPEED, SPEED)
                ph.write1ByteTxRx(port, i, A_TORQUE, 1)
        cur = {n: rd2(JOINTS[n], A_POS) for n in moves}
        goals = {n: clamp_goal(cur[n], s, rd2(JOINTS[n], A_MIN), rd2(JOINTS[n], A_MAX)) for n, s in moves.items()}
        far = max(abs(goals[n] - cur[n]) for n in goals) or 1
        for name, goal in goals.items():
            # 관절들이 동시에 도착하도록 이동폭에 비례한 속도를 준다. 같은 속도면 덜 움직이는
            # 관절이 먼저 멈춰 집게 끝이 직선에서 벗어난다(선반 칸 안에서 벽을 친다).
            ph.write2ByteTxRx(port, JOINTS[name], A_SPEED, max(40, SPEED * abs(goal - cur[name]) // far))
            ph.write2ByteTxRx(port, JOINTS[name], A_GOAL, goal)
        t0 = time.time()
        while time.time() - t0 < TIMEOUT:
            time.sleep(0.1)
            if all(abs(rd2(JOINTS[n], A_POS) - g) < TOL for n, g in goals.items()):
                break
        time.sleep(0.3)
        for name, goal in goals.items():
            pos = rd2(JOINTS[name], A_POS)
            if abs(pos - goal) >= TOL:
                # 막혔으면 계속 밀지 않도록 목표를 현재 위치로 되돌린다.
                # 단, 집게가 닫다가 막힌 것은 물건을 문 것이므로 조이는 힘을 남긴다(모터 자체 토크 제한 50%).
                squeeze = SQUEEZE if name == "grip" and goal < pos else 0
                ph.write2ByteTxRx(port, JOINTS[name], A_GOAL, pos - squeeze)
                print(f"!! {name} 막힘: 목표 {goal}, 실제 {pos}" + (" -> 쥐는 힘 유지" if squeeze else ""))

    for name, i in JOINTS.items():
        load = rd2(i, A_LOAD)
        load = -(load & 0x3FF) if load & 0x400 else load
        print(f"{name:6s} pos={rd2(i, A_POS):4d} [{rd2(i, A_MIN)}~{rd2(i, A_MAX)}] load={load:5d} temp={rd1(i, A_TEMP)}C torque={rd1(i, A_TORQUE)}")
    port.closePort()

    for t in argv:
        if t.startswith("snap"):
            import cv2

            path = t.split(":", 1)[1] if ":" in t else "wrist.jpg"
            cap = cv2.VideoCapture(CAM, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            for _ in range(12):  # 자동 노출이 안정될 때까지 버림
                cap.read()
            ok, frame = cap.read()
            cap.release()
            assert ok, "카메라 프레임 읽기 실패"
            cv2.imwrite(path, frame)
            print("사진:", path)


if __name__ == "__main__":
    main(sys.argv[1:])
