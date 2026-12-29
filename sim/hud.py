"""영상 위 글자: 위쪽 단계 제목·자막, 오른쪽 오더 카드(품목·고른 도구·진행), 오른쪽 아래 시뮬레이션 표시. PIL만 쓴다.

  python hud.py out/stage4.png   기존 장면 위에 글자만 얹어 out/hud_test.png로 저장(GPU 없이 배치 확인)
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = str(Path(__file__).resolve().parent / "vendor/fonts/NanumBarunGothic{}.ttf")  # 나눔바른고딕(OFL), 다른 PC에 없어도 되게 같이 둔다
F_TITLE, F_SUB, F_HEAD, F_ROW = (ImageFont.truetype(FONT.format(b), s) for b, s in
                                 (("Bold", 32), ("", 25), ("Bold", 23), ("", 21)))
DOT = [(120, 126, 134), (255, 186, 40), (70, 205, 100)]  # 대기, 진행 중, 완료
TAG = "시뮬레이션 콘셉트 영상  |  NVIDIA Isaac Sim"


def hud(im, title, sub, order=None):
    """im: HxWx3 uint8. order = {"title": "오더 #1043", "items": [[품목, 도구, 상태 0/1/2]], "tool": "집게", "left": 카드를 왼쪽에}."""
    img = Image.fromarray(im)
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, W, 96], fill=(10, 12, 16, 160))
    d.text((28, 12), title, font=F_TITLE, fill="white")
    d.text((28, 58), sub, font=F_SUB, fill=(225, 230, 235))
    if order:
        x0, y0, w = (20 if order.get("left") else W - 372), 112, 352  # left: 오른쪽 위가 작업 위치인 단계
        h = 56 + 38 * len(order["items"]) + 46
        d.rounded_rectangle([x0, y0, x0 + w, y0 + h], 14, fill=(10, 12, 16, 175))
        d.text((x0 + 20, y0 + 14), order["title"], font=F_HEAD, fill="white")
        for i, (name, tool, st) in enumerate(order["items"]):
            y = y0 + 56 + 38 * i
            d.ellipse([x0 + 20, y + 5, x0 + 34, y + 19], fill=DOT[st])
            d.text((x0 + 46, y), name, font=F_ROW, fill="white" if st < 2 else (170, 175, 180))
            d.text((x0 + w - 20, y), tool + (" · 완료" if st == 2 else ""), font=F_ROW,
                   fill=DOT[st] if st else (190, 195, 200), anchor="ra")
        y = y0 + h - 40
        d.line([x0 + 20, y - 6, x0 + w - 20, y - 6], fill=(255, 255, 255, 70))
        d.text((x0 + 20, y + 2), "현재 도구", font=F_ROW, fill=(170, 175, 180))
        d.text((x0 + w - 20, y + 1), order["tool"], font=F_HEAD, fill="white", anchor="ra")
    tw = d.textlength(TAG, font=F_ROW)
    d.rectangle([W - tw - 44, H - 50, W - 14, H - 14], fill=(10, 12, 16, 160))
    d.text((W - tw - 29, H - 46), TAG, font=F_ROW, fill="white")
    return np.asarray(img)


if __name__ == "__main__":
    im = np.asarray(Image.open(sys.argv[1]).convert("RGB")).copy()
    im[:96] = im[96:192]  # 기존 영어 제목줄을 덮는다(배치 확인용)
    order = {"title": "오더 #1043", "tool": "흡착컵 · 진공 ON",
             "items": [["골판지 상자 ×1", "집게", 2], ["택배 비닐봉투 ×1", "흡착", 1]]}
    out = hud(im, "4단계  ·  AMR 위 협동로봇 + 집게·흡착 듀얼 그리퍼",
              "다음 품목은 납작한 비닐봉투 → 손목을 180° 돌려 흡착컵으로 전환", order)
    Image.fromarray(out).save(sys.argv[1].rsplit("/", 1)[0] + "/hud_test.png")
