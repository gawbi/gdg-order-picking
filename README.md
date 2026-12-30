# AI 오더 피킹 로봇 (GDG DevFest: AFK 준비)

주문 한 줄을 넣으면 SO-101 로봇팔이 선반 칸에서 물건을 꺼내 바구니에 담는 것을 목표로 준비한 코드와 문서입니다. GDG Campus Korea "2026 DevFest: AFK" 해커톤(2026-12-05, 서강대, 4인 팀)에 가져가려고 만들었습니다.

같은 날 실제로 제출한 작품은 웹 서비스 한줄회의입니다. 그 코드는 [gawbi/hanjul](https://github.com/gawbi/hanjul)에 있고, 이 저장소의 `afkathon/`에는 그 제출 문서가 들어 있습니다.

## 된 것과 안 된 것

| 항목 | 상태 |
|---|---|
| 선반 칸에서 상자를 꺼내 바구니에 담기 | 행사 전날 실물로 1회 성공. 반복 성공률은 재지 않음 |
| `pick.py` 자동 피킹 | 경로 계산(`plan`)까지 확인. 실물 `run`은 이 저장소 기준으로 해 보지 않음 |
| Gemini로 칸을 고르고 검수하기 | 계획만 있고 코드는 없음 |
| 로드맵 시뮬레이션 영상 2~4단계 | 완성. 개념 영상이고 실물이 아님 |

## 들어 있는 것

- `arm.py`: SO-101 팔로워 수동 조작 도구. 관절을 조금씩 움직이고, 집게 끝을 cm 단위로 옮기고, 사진을 찍습니다. 한 번에 약 35도까지만 움직이게 막아 두었습니다.
- `pick.py`: 칸마다 집는 지점 하나만 기록하면 진입, 집기, 직선 후퇴, 바구니까지의 경로를 만듭니다. `teach`, `plan`, `run` 세 명령이 있습니다.
- `sim/roadmap.py`, `sim/hud.py`: 로드맵 2~4단계(이동 베이스, 집게와 흡착 겸용, AMR 위 협동로봇) 개념 영상을 만드는 Isaac Sim 스크립트. 진행 기록은 `sim/PROGRESS.md`에 있습니다.
- `START_HERE.md`, `hackathon_day_plan.md`: 행사 당일 상황과 계획.
- `afkathon/`: 한줄회의 기획안, 발표 스크립트, 제출물.

## 실행

```bash
python arm.py read                    # 현재 관절 상태
python arm.py fwd=3 up=-2 snap        # 집게 끝을 앞으로 3cm, 아래로 2cm 옮기고 사진
python pick.py teach top_left         # 지금 위치를 그 칸의 집는 지점으로 저장
python pick.py plan top_left          # 움직이지 않고 경로만 계산
```

로봇은 `ARM_PORT`(기본 `/dev/ttyACM0`), 카메라는 `ARM_CAM`(기본 `/dev/video2`)으로 지정합니다. 칸별 자세 파일 `poses.json`과 실물 사진은 저장소에 없습니다. 행사장마다 로봇과 선반을 다시 고정하고 `teach`를 새로 해야 합니다.

## 빌려 쓴 것

`sim/vendor/kps/assets/mujoco_so101/`은 TheRobotStudio의 SO-ARM100 저장소에서 온 SO-101 모델입니다. 폴더 안의 README와 변경 기록을 그대로 두었습니다.
