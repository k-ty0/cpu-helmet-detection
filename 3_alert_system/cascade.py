"""
2단계 감지(cascade): 사람을 먼저 찾고, 그 사람 안에서 안전모를 판단해요.

cascade(캐스케이드) = 여러 단계를 차례로 이어 붙인 방식이에요.
    기존 방식 (1단계)  : 안전모 모델이 화면 전체에서 머리(helmet / no_helmet)를 한 번에 찾아요.
    2단계 방식          : ① 사람 모델이 사람을 찾고
                          ② 사람 박스의 윗부분(머리가 있을 곳)만 잘라서(crop)
                          ③ 잘라낸 사진을 안전모 모델에 넣어 helmet / no_helmet 을 판단해요.

crop(크롭) = 사진의 일부분만 잘라내는 것.
    잘라낸 작은 사진도 모델에 들어갈 때는 640 크기로 커져요. 그래서 멀리 있는 작은 머리가 더 크게 보여요.

사람마다 나오는 상태:
    helmet    : 안전모 씀 (초록)
    no_helmet : 안전모 안 씀 (빨강)
    check     : 사람은 있는데 머리 판단이 안 나옴 -> "확인 필요" (노랑)
                (뒤돌아 있거나, 머리가 가려졌거나, 너무 흐린 경우)

실행 방법 (저장소 맨 위 폴더에서):
    사진/영상 보기:
        .\\.venv\\Scripts\\python.exe 3_alert_system\\cascade.py demo --source datasets\\videos\\mixkit_1459.mp4
    자를 비율(머리 영역) 실험 - 이름표가 있는 검사용 사진 200장으로 채점:
        .\\.venv\\Scripts\\python.exe 3_alert_system\\cascade.py eval
"""

import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent  # 저장소 맨 위 폴더
sys.path.insert(0, str(ROOT / "1_train"))
from webcam import get_boxes, iou  # noqa: E402 (기존 웹캠 코드의 함수 재사용)

PERSON_MODEL = ROOT / "runs" / "person" / "yolo26n_int8_openvino_model"  # 사람 모델 INT8 (person_model.py 로 만듦)
HELMET_MODEL = ROOT / "runs" / "helmet_shwd" / "weights" / "best_int8_openvino_model"  # 안전모 모델 INT8
PPE_DIR = ROOT / "datasets" / "construction-ppe"  # 이름표(정답)가 있는 원본 데이터셋
PPE_HELMET, PPE_PERSON, PPE_NO_HELMET = 0, 5, 6  # 원본 데이터셋의 번호

# 색깔 (OpenCV 는 BGR 순서)
COLORS = {"helmet": (0, 200, 0), "no_helmet": (0, 0, 255), "check": (0, 220, 255)}
PERSON_COLOR = (200, 150, 0)  # 사람 박스 (파란색 계열)


class Cascade:
    """사람 모델 + 안전모 모델을 이어 붙인 2단계 감지기.

    top_ratio  : 사람 박스 위에서부터 몇 %를 머리 영역으로 자를지 (예: 0.4 = 위쪽 40%)
    pad        : 머리가 박스 끝에 걸려 잘리지 않게 좌우·위로 조금 더 넓게 자르는 비율
    """

    def __init__(self, person_model=PERSON_MODEL, helmet_model=HELMET_MODEL, top_ratio=0.85, pad=0.1,
                 person_conf=0.4, helmet_conf=0.25, safety=0.5):
        # task="detect": 변환한 모델은 어떤 일(물체 감지)을 하는지 파일만으로는 몰라서 알려줘요
        self.person = YOLO(str(person_model), task="detect")
        self.helmet = YOLO(str(helmet_model), task="detect")
        self.names = self.helmet.names  # {0: "helmet", 1: "no_helmet"}
        self.top_ratio, self.pad = top_ratio, pad
        self.person_conf = person_conf
        # 안전모 모델 기준은 기존(0.4)보다 낮게: 이미 '사람이 있는 곳'만 보니까 조금 낮춰도 오탐이 적어요
        self.helmet_conf = helmet_conf
        # 안전 우선 규칙: 한 사람 안에서 no_helmet 이 이 확신도 이상 나오면,
        # helmet 확신도가 더 높아도 no_helmet 으로 판단해요. (1.0 이상이면 규칙 끔)
        # 기본 0.5: eval 실험에서 0.3~0.5 중 no_helmet 맞힘은 같고(110/179) 잘못 경고·오탐이 가장 적었어요
        # 이유: 잘라낸 사진에서 모델이 helmet 0.76 + no_helmet 0.60 을 같이 낸 장면(mixkit_1440)이 있었는데,
        #       안전모 안 쓴 사람을 놓치는 게 쓴 사람을 한 번 더 경고하는 것보다 훨씬 위험해요.
        self.safety = safety

    def head_region(self, person_box, frame_shape):
        """사람 박스에서 머리 영역(자를 곳)의 좌표를 계산해요. 화면 밖으로 나가지 않게 잘라 줘요."""
        x1, y1, x2, y2 = person_box
        w, h = x2 - x1, y2 - y1
        H, W = frame_shape[:2]
        cx1 = max(0, int(x1 - w * self.pad))  # 좌우로 pad 만큼 넓게
        cx2 = min(W, int(x2 + w * self.pad))
        cy1 = max(0, int(y1 - h * self.pad * 0.5))  # 위로도 조금 (박스가 머리 꼭대기에 딱 붙어 있을 때 대비)
        cy2 = min(H, int(y1 + h * self.top_ratio))  # 아래로는 top_ratio 만큼만
        return cx1, cy1, cx2, cy2

    def __call__(self, frame):
        """화면 한 장을 넣으면 사람마다 (사람 박스, 머리 박스, 상태, 확신도) 목록을 돌려줘요.

        머리를 못 찾은 사람은 머리 박스가 None, 상태가 "check", 확신도는 사람 확신도예요.
        """
        # ① 사람 찾기 (classes=[0]: COCO 의 0번 = person 만 남기기)
        people = self.person(frame, classes=[0], conf=self.person_conf, verbose=False)[0]
        out = []
        for pbox, _, pconf in get_boxes(people):
            hbox, status, conf = self.judge(frame, pbox)  # ②③ 이 사람의 머리 판단
            out.append((pbox, hbox, status, conf if hbox is not None else pconf))
        return out

    def judge(self, frame, pbox):
        """사람 박스 하나를 받아서 그 사람의 (머리 박스, 상태, 확신도)를 돌려줘요. (②③ 단계)

        사람 찾기와 따로 떼어 둔 이유: alert.py 는 사람을 찾을 때 '추적'(사람마다 번호 붙이기)까지
        해야 해서, 사람 찾기는 alert.py 가 하고 머리 판단만 이 함수에 맡겨요.
        머리 판단이 안 되면 (None, "check", 0.0) 을 돌려줘요.
        """
        cx1, cy1, cx2, cy2 = self.head_region(pbox, frame.shape)
        if cx2 - cx1 < 8 or cy2 - cy1 < 8:  # 너무 작으면 판단 불가
            return None, "check", 0.0
        crop = frame[cy1:cy2, cx1:cx2]  # ② 머리 영역 잘라내기 (numpy 배열 자르기: [세로, 가로])
        # ③ 잘라낸 사진에서 머리 찾기
        heads = get_boxes(self.helmet(crop, conf=self.helmet_conf, verbose=False)[0])
        # 잘라낸 곳에 옆 사람 머리가 같이 들어올 수 있어서,
        # 머리 중심이 '이 사람 박스의 가로 범위' 안에 있는 것만 후보로 써요
        cands = []  # 이 사람의 머리 후보들
        for (hx1, hy1, hx2, hy2), cls, conf in heads:
            # 잘라낸 사진 속 좌표 -> 원래 화면 좌표 (잘라낸 곳의 왼쪽 위 좌표를 더해요)
            box = [hx1 + cx1, hy1 + cy1, hx2 + cx1, hy2 + cy1]
            mid_x = (box[0] + box[2]) / 2
            if pbox[0] <= mid_x <= pbox[2]:
                cands.append((box, cls, conf))
        # 안전 우선: no_helmet 후보 중 확신도가 safety 이상인 게 있으면 그걸 골라요
        risky = [c for c in cands if self.names[c[1]] == "no_helmet" and c[2] >= self.safety]
        pool = risky or cands  # risky 가 비어 있으면 모든 후보 중에서
        if not pool:
            return None, "check", 0.0  # 사람은 있는데 머리 판단 없음 -> 확인 필요
        box, cls, conf = max(pool, key=lambda c: c[2])  # 확신도가 가장 높은 머리 하나
        return box, self.names[cls], conf


def draw_cascade(frame, results):
    """2단계 결과를 그려요: 사람 박스(얇게) + 머리 박스(상태 색깔)."""
    for pbox, hbox, status, conf in results:
        color = COLORS[status]
        cv2.rectangle(frame, tuple(pbox[:2]), tuple(pbox[2:]), PERSON_COLOR, 1)  # 사람 박스
        if hbox is not None:
            cv2.rectangle(frame, tuple(hbox[:2]), tuple(hbox[2:]), color, 2)  # 머리 박스
            cv2.putText(frame, f"{status} {conf:.2f}", (hbox[0], max(hbox[1] - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        else:  # 확인 필요: 사람 박스 위에 글자만
            cv2.putText(frame, "check", (pbox[0], max(pbox[1] - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def demo(args):
    """사진이나 영상에 2단계 결과를 그려서 보여 줘요. (ESC / q: 종료)"""
    cas = Cascade(top_ratio=args.top_ratio)
    if Path(args.source).suffix.lower() in {".jpg", ".jpeg", ".png"}:
        frame = cv2.imread(args.source)
        draw_cascade(frame, cas(frame))
        cv2.imshow("cascade", frame)
        cv2.waitKey(0)
        return
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        draw_cascade(frame, cas(frame))
        cv2.imshow("cascade", frame)
        if cv2.waitKey(1) in (27, ord("q")):
            break
    cap.release()
    cv2.destroyAllWindows()


# ===================== 자를 비율 실험 (정답 이름표로 채점) =====================

def read_labels(img_path, W, H):
    """원본 데이터셋의 정답 이름표를 읽어서 (머리 박스 목록, 사람 박스 목록)으로 돌려줘요.

    이름표 한 줄 = "번호 중심x 중심y 너비 높이" (0~1 비율) -> 픽셀 좌표 [x1, y1, x2, y2] 로 바꿔요.
    """
    heads, persons = [], []
    path = PPE_DIR / "labels" / "val" / (img_path.stem + ".txt")
    for line in path.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        c, x, y, w, h = int(p[0]), *map(float, p[1:5])
        box = [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]
        if c in (PPE_HELMET, PPE_NO_HELMET):
            heads.append((box, "helmet" if c == PPE_HELMET else "no_helmet"))
        elif c == PPE_PERSON:
            persons.append(box)
    return heads, persons


def score(preds, heads, H, small_ratio):
    """예측한 머리들(preds)을 정답 머리들(heads)과 짝지어 채점해요.

    - 맞힘: 정답 머리와 IoU 0.5 이상 겹치고 클래스(helmet/no_helmet)도 같음
    - 오탐(잘못 찾음): 어떤 정답 머리와도 IoU 0.5 이상 안 겹치는 예측
    - 작은 머리: 머리 높이가 사진 높이의 small_ratio 보다 작은 것 (멀리 있는 사람)
    IoU = 겹친 넓이 / 합친 넓이 (webcam.py 의 iou 함수)
    """
    s = {"gt": len(heads), "hit": 0, "gt_small": 0, "hit_small": 0, "pred": len(preds), "fp": 0}
    used = set()  # 이미 짝지어진 예측 번호 (한 예측이 두 정답을 맞힌 걸로 세지 않게)
    for gbox, gname in heads:
        small = (gbox[3] - gbox[1]) / H < small_ratio
        s["gt_small"] += small
        # 같은 클래스 예측 중 가장 많이 겹치는 것
        best_i, best_v = None, 0.5
        for i, (pbox, pname) in enumerate(preds):
            v = iou(gbox, pbox)
            if i not in used and pname == gname and v >= best_v:
                best_i, best_v = i, v
        if best_i is not None:
            used.add(best_i)
            s["hit"] += 1
            s["hit_small"] += small
    for pbox, _ in preds:  # 어떤 정답 머리와도 안 겹치면 오탐
        if all(iou(pbox, g) < 0.5 for g, _ in heads):
            s["fp"] += 1
    # 안전에 가장 중요한 두 숫자
    #   no_helmet 맞힘 : 정답이 no_helmet 인 머리를 no_helmet 으로 잡은 수 (놓치면 위험!)
    #   잘못 경고      : 정답이 helmet 인 머리를 no_helmet 으로 판단한 수 (괜히 경고음이 울려요)
    s["nh_gt"] = sum(n == "no_helmet" for _, n in heads)
    s["nh_hit"] = sum(n == "no_helmet" and any(pn == "no_helmet" and iou(g, p) >= 0.5 for p, pn in preds)
                      for g, n in heads)
    s["false_alarm"] = sum(n == "helmet" and any(pn == "no_helmet" and iou(g, p) >= 0.5 for p, pn in preds)
                           for g, n in heads)
    return s


def evaluate(args):
    """기존 1단계 방식과 2단계 방식(자르는 비율 여러 개)을 검사용 사진 200장으로 채점해요."""
    images = sorted((PPE_DIR / "images" / "val").glob("*.jpg"))
    single = YOLO(str(HELMET_MODEL), task="detect")
    cas = Cascade()
    # 실험할 조합: (자르는 비율, 안전 우선 기준). 안전 우선 기준이 1.0 이상이면 규칙 끔
    combos = [(r, s) for r in args.ratios for s in args.safety]
    methods = ["기존 1단계 (conf 0.4)"] + [
        f"2단계 {int(r * 100)}% " + ("안전우선 끔" if s >= 1 else f"안전우선 {s}") for r, s in combos]
    total = {m: {} for m in methods}
    person_stats = {m: {"people": 0, "check": 0} for m in methods[1:]}
    for k, img_path in enumerate(images):
        frame = cv2.imread(str(img_path))
        H, W = frame.shape[:2]
        heads, _ = read_labels(img_path, W, H)
        # 기존 방식: 화면 전체에서 한 번에
        r = single(frame, conf=0.4, verbose=False)[0]
        preds = [(b, single.names[c]) for b, c, _ in get_boxes(r)]
        results = {methods[0]: preds}
        # 2단계: 비율마다
        for m, (ratio, safety) in zip(methods[1:], combos):
            cas.top_ratio, cas.safety = ratio, safety
            out = cas(frame)
            results[m] = [(h, st) for _, h, st, _ in out if h is not None]
            person_stats[m]["people"] += len(out)
            person_stats[m]["check"] += sum(st == "check" for _, _, st, _ in out)
        for m, preds in results.items():
            for key, v in score(preds, heads, H, args.small).items():
                total[m][key] = total[m].get(key, 0) + v
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(images)}장 채점 중...")

    print(f"\n===== 검사용 사진 {len(images)}장, 정답 머리 {total[methods[0]]['gt']}개 "
          f"(작은 머리 = 사진 높이의 {args.small * 100:.0f}% 미만: {total[methods[0]]['gt_small']}개) =====")
    print(f"{'방식':26s} {'맞힌 머리':>9s} {'작은 머리':>9s} {'오탐':>5s} {'정밀도':>6s} {'확인필요':>8s} "
          f"{'no_helmet 맞힘':>14s} {'잘못 경고':>8s}")
    for m in methods:
        t = total[m]
        recall = f"{t['hit'] / t['gt'] * 100:.1f}%"
        small = f"{t['hit_small'] / max(t['gt_small'], 1) * 100:.1f}%"
        prec = f"{(t['pred'] - t['fp']) / max(t['pred'], 1) * 100:.1f}%"
        chk = f"{person_stats[m]['check']}/{person_stats[m]['people']}" if m in person_stats else "-"
        nh = f"{t['nh_hit']}/{t['nh_gt']}"
        print(f"{m:26s} {recall:>9s} {small:>9s} {t['fp']:5d} {prec:>6s} {chk:>8s} {nh:>14s} {t['false_alarm']:8d}")
    print("※ 맞힌 머리 = 정답 머리 중 위치(IoU≥0.5)와 클래스까지 맞힌 비율 (재현율)")
    print("※ 정밀도 = 예측한 머리 중 정답 머리 위치와 겹친 비율 (오탐이 적을수록 높아요)")
    print("※ 확인필요 = 찾은 사람 중 머리 판단이 안 나온 사람 수")


def speed(args):
    """테스트 영상 4개에서 고르게 꺼낸 장면으로 기존 방식과 2단계 방식의 1장 처리 시간을 재요.

    공정하게: 같은 장면을 두 방식에 번갈아 넣고(한 장씩 순서도 바꿔 가며), 처음 10장은 워밍업으로 빼요.
    시간 = 모델에 넣고 결과를 받을 때까지 걸린 실제 시간 (사진 준비 + AI 계산 + 박스 정리 + 자르기 전부)
    """
    import statistics
    import time
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from person_model import load_frames  # 1단계에서 만든 '영상에서 장면 꺼내기' 함수 재사용

    frames = load_frames(args.per_video)
    single = YOLO(str(HELMET_MODEL), task="detect")
    cas = Cascade(top_ratio=args.top_ratio)
    run = {"기존 1단계": lambda f: single(f, conf=0.4, verbose=False),
           "2단계 (사람→안전모)": cas}
    times = {name: [] for name in run}
    people = []
    for i, f in enumerate(frames):
        order = list(run) if i % 2 == 0 else list(run)[::-1]  # 한 장씩 순서 바꾸기
        for name in order:
            t = time.perf_counter()
            out = run[name](f)
            if i >= 10:  # 워밍업 10장 제외
                times[name].append((time.perf_counter() - t) * 1000)
            if name.startswith("2단계"):
                people.append(len(out))
    print(f"\n===== CPU 속도 (테스트 영상 {len(frames)}장, 처음 10장 제외) =====")
    for name, t in times.items():
        med = statistics.median(t)
        print(f"{name:18s} 중앙값 {med:5.1f} ms  FPS {1000 / med:5.1f}")
    print(f"장면당 사람 수: 평균 {statistics.mean(people):.2f}명, 최대 {max(people)}명")
    # 사람 수가 많을수록 2단계가 느려지는지 확인 (사람 수별 2단계 평균 시간)
    by_n = {}
    for n, t in zip(people[10:], times["2단계 (사람→안전모)"]):
        by_n.setdefault(n, []).append(t)
    for n in sorted(by_n):
        print(f"  사람 {n}명인 장면: 2단계 평균 {statistics.mean(by_n[n]):5.1f} ms ({len(by_n[n])}장)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["demo", "eval", "speed"],
                        help="demo: 화면 보기, eval: 비율 실험 채점, speed: 속도 비교")
    parser.add_argument("--per-video", type=int, default=50, help="speed: 영상마다 꺼낼 장면 수")
    parser.add_argument("--source", default="0", help="demo: 0=웹캠, 또는 사진/영상 경로")
    # 기본 0.85: eval 실험(검사용 사진 200장)에서 0.25~1.0 중 맞힌 머리·작은 머리·오탐이 가장 좋았어요
    parser.add_argument("--top-ratio", type=float, default=0.85, help="사람 박스 위쪽 몇 %%를 잘라 안전모 모델에 넣을지")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.85], help="eval: 실험할 자르는 비율들")
    parser.add_argument("--safety", type=float, nargs="+", default=[1.0, 0.5, 0.4, 0.3],
                        help="eval: 실험할 안전 우선 기준들 (1.0 = 규칙 끔)")
    parser.add_argument("--small", type=float, default=0.03, help="eval: 작은 머리 기준 (사진 높이 대비)")
    args = parser.parse_args()
    {"demo": demo, "eval": evaluate, "speed": speed}[args.job](args)


if __name__ == "__main__":
    main()
