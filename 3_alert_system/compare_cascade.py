"""
기존 1단계 방식 vs 2단계 방식(사람→안전모)을 Mixkit 테스트 영상 4개의 모든 장면으로 비교해요.

영상에는 정답 이름표가 없어서 '맞았는지'를 직접 채점할 수는 없어요.
그래서 사람 모델이 찾은 사람을 기준으로 이런 것들을 세요:
    - 판단 못 한 사람 : 사람은 있는데 그 사람의 머리 판단(helmet / no_helmet)이 없는 경우
    - 멀리 있는 사람   : 사람 박스 높이가 화면 높이의 FAR_RATIO 보다 작은 사람
    - 사람 밖 머리     : 기존 방식이 찾은 머리 중 어떤 사람 박스 안에도 없는 것 (오탐일 가능성이 높아요)
    - 판단이 다름      : 같은 사람인데 두 방식의 helmet / no_helmet 판단이 다른 경우
정답이 있는 채점은 cascade.py eval (검사용 사진 200장) 결과를 같이 봐 주세요.

실행 방법 (저장소 맨 위 폴더에서):
    .\\.venv\\Scripts\\python.exe 3_alert_system\\compare_cascade.py
    판단이 다른 장면을 사진으로 저장 (runs/cascade_diff/, 커밋 안 됨):
    .\\.venv\\Scripts\\python.exe 3_alert_system\\compare_cascade.py --save-diff
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cascade import ROOT, HELMET_MODEL, Cascade, draw_cascade, get_boxes  # noqa: E402
from webcam import draw_boxes  # noqa: E402 (cascade.py 가 1_train 경로를 이미 추가해 둬요)

VIDEOS = ["mixkit_1436", "mixkit_1440", "mixkit_1443", "mixkit_1459"]
FAR_RATIO = 0.5  # 사람 박스 높이가 화면 높이의 50% 미만이면 '멀리 있는 사람'으로 봐요
DIFF_DIR = ROOT / "runs" / "cascade_diff"


def head_owner(head, people):
    """머리 박스(head)가 어느 사람 박스 안에 있는지 찾아요. 머리 중심이 사람 박스 안이면 그 사람.

    여러 사람 안에 있으면 가장 작은 사람 박스(가장 딱 맞는 사람)를 골라요. 없으면 None.
    """
    cx, cy = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
    best, best_area = None, None
    for i, p in enumerate(people):
        if p[0] <= cx <= p[2] and p[1] <= cy <= p[3]:
            area = (p[2] - p[0]) * (p[3] - p[1])
            if best is None or area < best_area:
                best, best_area = i, area
    return best


def compare_video(name, single, cas, args):
    """영상 하나의 모든 장면을 두 방식으로 돌리고 숫자를 모아요."""
    cap = cv2.VideoCapture(str(ROOT / "datasets" / "videos" / f"{name}.mp4"))
    s = {"frames": 0, "people": 0, "far": 0, "single_judged": 0, "cas_judged": 0,
         "single_far": 0, "cas_far": 0, "outside": 0, "single_heads": 0, "differ": 0, "both": 0,
         "t_single": [], "t_cas": [], "saved": 0}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H = frame.shape[0]
        # 두 방식을 번갈아 먼저 돌려요 (한쪽만 유리하지 않게)
        order = ["single", "cas"] if i % 2 == 0 else ["cas", "single"]
        for m in order:
            t = time.perf_counter()
            if m == "single":
                r = single(frame, conf=0.4, verbose=False)[0]
                t_single = (time.perf_counter() - t) * 1000
            else:
                out = cas(frame)
                t_cas = (time.perf_counter() - t) * 1000
        if i >= 10:  # 처음 10장은 워밍업이라 시간에서 빼요
            s["t_single"].append(t_single)
            s["t_cas"].append(t_cas)
        i += 1

        heads = get_boxes(r)  # 기존 방식이 찾은 머리들
        people = [o[0] for o in out]  # 사람 모델이 찾은 사람들 (2단계와 같은 사람 기준)
        # 기존 방식 머리를 사람에게 짝지어 주기 (사람마다 확신도가 가장 높은 머리 하나)
        single_by_person = {}
        for box, cls, conf in heads:
            owner = head_owner(box, people)
            if owner is None:
                s["outside"] += 1  # 사람 밖 머리
            elif owner not in single_by_person or conf > single_by_person[owner][1]:
                single_by_person[owner] = (single.names[cls], conf)
        s["single_heads"] += len(heads)

        differ_here = False
        for k, (pbox, hbox, status, _) in enumerate(out):
            far = (pbox[3] - pbox[1]) / H < FAR_RATIO
            s["people"] += 1
            s["far"] += far
            single_ok = k in single_by_person
            cas_ok = status != "check"
            s["single_judged"] += single_ok
            s["cas_judged"] += cas_ok
            s["single_far"] += far and single_ok
            s["cas_far"] += far and cas_ok
            if single_ok and cas_ok:
                s["both"] += 1
                if single_by_person[k][0] != status:
                    s["differ"] += 1
                    differ_here = True
        s["frames"] += 1

        # 판단이 다른 장면은 나란히 그려서 저장 (눈으로 누가 맞았는지 확인용)
        if args.save_diff and differ_here and s["saved"] < args.max_save:
            a, b = frame.copy(), frame.copy()
            draw_boxes(a, heads, single.names)
            draw_cascade(b, out)
            DIFF_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(DIFF_DIR / f"{name}_{i:04d}.jpg"), np.hstack([a, b]))
            s["saved"] += 1
    cap.release()
    return s


def pct(a, b):
    return f"{a / b * 100:.1f}%" if b else "-"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-diff", action="store_true", help="판단이 다른 장면을 runs/cascade_diff/ 에 저장")
    parser.add_argument("--max-save", type=int, default=5, help="영상마다 저장할 장면 수")
    args = parser.parse_args()

    single = YOLO(str(HELMET_MODEL), task="detect")
    cas = Cascade()
    rows = {}
    for v in VIDEOS:
        print(f"{v} 처리 중...")
        rows[v] = compare_video(v, single, cas, args)
    total = {k: (sum(r[k] for r in rows.values()) if not k.startswith("t_") else
                 [t for r in rows.values() for t in r[k]]) for k in rows[VIDEOS[0]]}
    rows["전체"] = total

    print(f"\n===== 영상 {len(VIDEOS)}개, 모든 장면 ({total['frames']}장) =====")
    print("기준: 사람 모델이 찾은 사람 (장면마다 센 사람 수의 합)")
    head = f"{'영상':12s} {'장면':>5s} {'사람':>5s} {'FPS 기존':>8s} {'FPS 2단계':>9s} " \
           f"{'판단 기존':>9s} {'판단 2단계':>10s} {'먼사람 기존':>10s} {'먼사람 2단계':>11s} {'사람밖머리':>9s} {'판단다름':>8s}"
    print(head)
    for v, s in rows.items():
        fs = 1000 / statistics.median(s["t_single"])
        fc = 1000 / statistics.median(s["t_cas"])
        print(f"{v:12s} {s['frames']:5d} {s['people']:5d} {fs:8.1f} {fc:9.1f} "
              f"{pct(s['single_judged'], s['people']):>9s} {pct(s['cas_judged'], s['people']):>10s} "
              f"{pct(s['single_far'], s['far']):>10s} {pct(s['cas_far'], s['far']):>11s} "
              f"{s['outside']:4d}/{s['single_heads']:<4d} {pct(s['differ'], s['both']):>8s}")
    print(f"※ 판단 = 사람 중 머리 판단(helmet/no_helmet)이 나온 비율. 먼 사람 = 사람 박스 높이 < 화면의 {FAR_RATIO * 100:.0f}%")
    print("※ 사람밖머리 = 기존 방식 머리 중 사람 박스 밖에 있는 수 / 기존 방식 머리 전체 수")
    print("※ 판단다름 = 두 방식 모두 판단한 사람 중 helmet / no_helmet 이 서로 다른 비율")
    if args.save_diff:
        print(f"판단이 다른 장면 저장: {DIFF_DIR} (왼쪽 기존, 오른쪽 2단계)")


if __name__ == "__main__":
    main()
