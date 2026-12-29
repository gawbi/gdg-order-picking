#!/usr/bin/env python
"""선반 칸에서 물건을 꺼내 바구니에 담는다. 칸마다 '집는 지점' 하나만 기록하면 나머지 경로는 여기서 만든다.

  pick.py teach top_left    지금 집게 끝 위치를 그 칸의 집는 지점으로 저장 (basket도 같은 방식)
  pick.py plan top_left     움직이지 않고 경로만 계산해 관절 범위 안인지 확인
  pick.py run top_left      실제로 꺼내서 바구니에 담기. 못 잡으면 빠져나와 종료 코드 2
"""
import json
import os
import re
import subprocess
import sys

from arm import fk, ik

HERE = os.path.dirname(os.path.abspath(__file__))
POSES = os.path.join(HERE, "poses.json")
# 2026-12-04 윗단 칸 성공에서 잰 값
CLEAR = 7  # 칸 안을 지날 때 집는 높이보다 이만큼 위로(cm). 선반 바닥판과 상자 윗면을 넘는 높이
STEP = 3.5  # 칸 안에서 한 번에 움직이는 거리(cm)
GRIP_IN, GRIP_OPEN, GRIP_DROP, GRIP_EMPTY = 2450, 3000, 2900, 2090  # 진입, 상자 위 벌림, 놓기, 이보다 닫히면 허공
WAIT = ["lift=867", "elbow=3148", "wrist=2100", "grip=2080"]  # 바구니 위 대기 자세
LIMITS = {"lift": (777, 3178), "elbow": (796, 3156), "wrist": (938, 3266)}


def frange(a, b, s):
    out, v = [], a
    while (v <= b) if s > 0 else (v >= b):
        out.append(round(v, 1))
        v += s
    return out


def reachable(x, z, g):
    try:
        return all(LIMITS[k][0] + 15 <= v <= LIMITS[k][1] - 15 for k, v in zip(LIMITS, ik(x / 100, z / 100, g)))
    except AssertionError:
        return False


def path(c, b):
    """집는 지점 c와 바구니 b로 경로를 만든다. 각 항목은 (설명, arm.py 인자)."""
    x, z, up = c["x"], c["z"], c["z"] + CLEAR
    # 먼 칸은 팔이 다 펴져서 높이 여유가 줄어든다(앞 34.6cm면 28cm까지). 닿는 가장 높은 곳으로 상자 위를 지난다
    top = next((h / 2 for h in range(int(up * 2), int((z + 3) * 2) - 1, -1) if reachable(x, h / 2, 0)), z + 3)
    return (
        [("집게 좁히기", [f"grip={GRIP_IN}"]),
         ("칸 앞으로", [f"pan={c['pan']}", "x=18", f"z={z + 2}", "pitch=-3"])]
        # 상자 바로 위까지 높이를 유지해 간 뒤 벌리고 수직으로 내린다. 비스듬히 내리면 벌린 집게가 상자 모서리에 걸린다
        + [("칸 안으로", [f"x={v}", f"z={min(up, top + 1)}", "pitch=0"]) for v in frange(22, x - STEP, STEP)]
        + [("상자 바로 위", [f"x={x}", f"z={top}", "pitch=0"]),
           ("상자 위에서 벌리기", [f"grip={GRIP_OPEN}"]),
           ("반쯤 내리기", [f"x={x}", f"z={round(z + CLEAR / 2, 1)}", "pitch=-3"]),
           ("상자 양옆으로 내리기", [f"x={x}", f"z={z}", "pitch=-3"]),
           ("CLOSE", []),
           ("1cm 들기", [f"x={x}", f"z={z + 1}", "pitch=-4"])]
        + [("직선 후퇴", [f"x={v}", f"z={z + 2}", "pitch=-5"]) for v in frange(x - STEP, 14, -STEP) + [14]]
        + [("바구니 쪽으로 회전", [f"pan={b['pan']}"]),
           ("바구니 위로", [f"x={b['x'] + 3.5}", f"z={b['z'] + 2}", "pitch=-35"]),
           ("바구니 안으로", [f"x={b['x']}", f"z={b['z']}", "pitch=-40"]),
           ("놓기", [f"grip={GRIP_DROP}"]),
           ("위로 빼기", [f"x={b['x']}", f"z={b['z'] + 7}", "pitch=-40"]),
           ("대기 자세", WAIT)]
    )


def arm(args):
    """arm.py를 한 번 실행하고 (관절값, 출력)을 돌려준다."""
    out = subprocess.run([sys.executable, os.path.join(HERE, "arm.py"), *args], capture_output=True, text=True, check=True).stdout
    return {m[0]: int(m[1]) for m in re.findall(r"^(\w+)\s+pos=\s*(\d+)", out, re.M)}, out


def go(args):
    """한 호출에 관절당 400까지만 움직이므로, 값이 더 안 변할 때까지 최대 4번 같은 명령을 보낸다."""
    prev = None
    for _ in range(4):
        pos, out = arm(args)
        for line in out.splitlines():
            if line.startswith("!!"):
                print("   ", line)
        if prev and all(abs(pos[k] - prev[k]) < 15 for k in pos):
            break
        prev = pos
    return pos


def close():
    """막힐 때까지 닫는다. 막힌 위치가 GRIP_EMPTY보다 크면 잡은 것."""
    for _ in range(4):
        pos, out = arm(["grip=-400"])
        if "grip 막힘" in out:
            break
    return pos["grip"] > GRIP_EMPTY, pos["grip"]


def check(steps):
    """경로의 모든 직교 목표가 팔이 닿고 관절 범위 안인지 본다."""
    bad = []
    for name, args in steps:
        a = dict(s.split("=") for s in args)
        if "x" not in a:
            continue
        try:
            q = dict(zip(LIMITS, ik(float(a["x"]) / 100, float(a["z"]) / 100, float(a["pitch"]))))
        except AssertionError:
            bad.append(f"{name} {a}: 팔이 닿지 않음")
            continue
        bad += [f"{name} {a}: {k}={v}" for k, v in q.items() if not LIMITS[k][0] + 15 <= v <= LIMITS[k][1] - 15]
    return bad


def main(cmd, cell):
    poses = json.load(open(POSES)) if os.path.exists(POSES) else {}
    if cmd == "teach":
        pos, _ = arm(["read"])
        x, z, _ = fk(pos["lift"], pos["elbow"], pos["wrist"])
        poses[cell] = {"pan": pos["pan"], "x": round(x * 100, 1), "z": round(z * 100, 1)}
        json.dump(poses, open(POSES, "w"), indent=1, ensure_ascii=False)
        print(f"{cell} 저장: {poses[cell]}")
        return 0
    steps = path(poses[cell], poses["basket"])
    bad = check(steps)
    if cmd == "plan" or bad:
        for name, args in steps:
            print(f"  {name:12s} {' '.join(args)}")
        print("범위 밖:", *bad, sep="\n  ") if bad else print("모든 지점이 닿음")
        return 1 if bad else 0
    for i, (name, args) in enumerate(steps):
        print(f"[{i + 1}/{len(steps)}] {name}")
        if name != "CLOSE":
            go(args)
            continue
        ok, g = close()
        print(f"    집게 {g}: {'잡음' if ok else '허공'}")
        if not ok:
            # 들어온 길을 거꾸로 밟아 칸에서 빠져나온다
            for _, back in reversed(steps[1:i]):
                if not back[0].startswith("grip"):
                    go(back)
            go(WAIT)
            return 2
    return 0


# 자체 확인: 오늘 성공한 윗단 칸 값으로 만든 경로는 전부 닿아야 한다
assert not check(path({"pan": 1741, "x": 34.6, "z": 21.8}, {"pan": 1764, "x": 13.5, "z": 11.8}))

if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
