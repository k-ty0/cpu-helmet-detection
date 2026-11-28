"""
2단계 감지(cascade) 준비 1: '사람 찾기' 모델 만들고 재기

cascade(캐스케이드) = 여러 단계를 차례로 이어 붙인 방식이에요.
    1단계: 사람 모델이 화면에서 사람을 찾아요.
    2단계: 사람 박스 안에서 안전모 모델이 helmet / no_helmet 을 판단해요.
이 파일은 그중 1단계에 쓸 '사람 모델'을 준비하고, 정확도와 CPU 속도를 재요.

사람 모델 = Ultralytics 기본 yolo26n.pt
    - COCO 데이터셋(80가지 물체)으로 학습된 모델이고, 클래스 0 번이 person(사람)이에요.
    - 추론할 때 classes=[0] 을 주면 사람 박스만 남겨 줘요. (Ultralytics 문서 Predict 항목)

할 수 있는 일 (실행 방법, 저장소 맨 위 폴더에서):
    1) 사람만 있는 검사용 데이터셋 만들기 (Construction-PPE 의 'Person' 이름표만 골라요)
        .\\.venv\\Scripts\\python.exe 3_alert_system\\person_model.py prepare
    2) OpenVINO, OpenVINO INT8 으로 변환 (결과는 runs/person/ 에 저장, 커밋 안 됨)
        .\\.venv\\Scripts\\python.exe 3_alert_system\\person_model.py export
    3) 정확도(사람 mAP) 비교: 변환해도 사람을 잘 찾는지
        .\\.venv\\Scripts\\python.exe 3_alert_system\\person_model.py accuracy
    4) CPU 속도 비교: Mixkit 테스트 영상 장면으로 1장 처리 시간 재기
        .\\.venv\\Scripts\\python.exe 3_alert_system\\person_model.py speed
"""

import argparse
import json
import shutil  # 파일 복사 도구
import statistics
import subprocess
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent  # 저장소 맨 위 폴더
PPE_DIR = ROOT / "datasets" / "construction-ppe"  # 원본 데이터셋 (Person 이름표가 5번)
PERSON_DIR = ROOT / "datasets" / "person"  # 사람 이름표만 남긴 새 데이터셋
PERSON_YAML = PERSON_DIR / "data.yaml"
PPE_PERSON_CLASS = 5  # Construction-PPE 에서 'Person' 의 번호
WEIGHTS = ROOT / "runs" / "person"  # 사람 모델과 변환 결과를 둘 폴더 (runs/ 는 커밋 안 됨)
VIDEOS = ["mixkit_1436", "mixkit_1440", "mixkit_1443", "mixkit_1459"]  # 테스트 영상
HELMET_INT8 = ROOT / "runs" / "helmet_shwd" / "weights" / "best_int8_openvino_model"

# 속도를 잴 모델들 (이름: (경로, 사람만 남길지))
MODELS = {
    "person PyTorch": (WEIGHTS / "yolo26n.pt", True),
    "person OpenVINO": (WEIGHTS / "yolo26n_openvino_model", True),
    "person INT8": (WEIGHTS / "yolo26n_int8_openvino_model", True),
    "helmet INT8 (기존)": (HELMET_INT8, False),  # 비교용: 지금 쓰는 안전모 모델
}


def prepare():
    """Construction-PPE 에서 'Person' 이름표만 골라 사람 데이터셋을 만들어요.

    번호는 COCO 와 똑같이 0 = person 으로 맞춰요. 그래야 COCO 모델의 0번 결과와 바로 비교돼요.
    """
    for split in ["train", "val"]:
        img_out = PERSON_DIR / "images" / split
        lbl_out = PERSON_DIR / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        for img in (PPE_DIR / "images" / split).glob("*.jpg"):
            shutil.copy(img, img_out / img.name)
            src = PPE_DIR / "labels" / split / (img.stem + ".txt")
            lines = src.read_text().splitlines() if src.exists() else []
            # 한 줄 = "번호 x y w h". 번호가 5(Person)인 줄만 남기고 번호를 0으로 바꿔요
            keep = ["0 " + l.split(maxsplit=1)[1] for l in lines if l.split() and int(l.split()[0]) == PPE_PERSON_CLASS]
            (lbl_out / (img.stem + ".txt")).write_text("\n".join(keep) + ("\n" if keep else ""))
            n_img += 1
            n_box += len(keep)
        print(f"{split}: 사진 {n_img}장, 사람 박스 {n_box}개")

    # 이름표 목록은 COCO 80개 이름을 그대로 써요 (모델이 80개 클래스를 알고 있어서 개수를 맞춰요)
    names = YOLO(str(ROOT / "yolo26n.pt")).names
    lines = [f"path: {PERSON_DIR.as_posix()}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: {n}" for i, n in names.items()]
    PERSON_YAML.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"저장: {PERSON_YAML}")


def export():
    """yolo26n.pt 를 OpenVINO / OpenVINO INT8 으로 바꿔요. (2_optimize/export.py 와 같은 방법)"""
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    pt = WEIGHTS / "yolo26n.pt"
    if not pt.exists():
        shutil.copy(ROOT / "yolo26n.pt", pt)  # 결과 파일이 runs/person/ 에 생기게 복사해 두기
    model = YOLO(str(pt))
    print(model.export(format="openvino", imgsz=640, device="cpu"))
    # INT8 보정(calibration): 숫자를 8비트로 줄일 범위를 정하려고 사진들을 보여 주는 과정
    # 공사 현장 사진(사람 데이터셋의 '학습용' 800장)으로 보정해요.
    #   - 문서 기본값 coco8 은 사진이 4장뿐이라 부족하다고 문서에도 적혀 있어요.
    #   - 채점(accuracy)에 쓰는 val 사진은 보정에 안 써요. (점수가 실제보다 좋게 나오지 않게)
    print(model.export(format="openvino", imgsz=640, device="cpu", quantize=8,
                       data=str(PERSON_YAML), split="train"))


def accuracy():
    """사람 데이터셋 검사용(val) 사진 200장으로 세 형식의 사람 mAP 를 비교해요.

    주의: COCO 모델은 이 데이터셋으로 학습하지 않았고, 'Person' 박스를 그리는 기준도
    COCO 와 조금 다를 수 있어요. 그래서 점수 자체보다 '형식끼리 차이'를 보는 용도예요.
    """
    print(f"{'모델':18s} {'mAP50':>7s} {'mAP50-95':>9s} {'정밀도P':>8s} {'재현율R':>8s}")
    for name, (path, _) in MODELS.items():
        if not name.startswith("person"):
            continue
        model = YOLO(str(path), task="detect")
        m = model.val(data=str(PERSON_YAML), split="val", imgsz=640, batch=1, device="cpu",
                      classes=[0], plots=False, verbose=False, project=str(ROOT / "runs"),
                      name=f"person_val_{name.split()[1].lower()}", exist_ok=True)
        print(f"{name:18s} {m.box.map50:7.3f} {m.box.map:9.3f} {m.box.mp:8.3f} {m.box.mr:8.3f}")


def load_frames(per_video):
    """테스트 영상 4개에서 고르게 per_video 장씩 꺼내 메모리에 올려 둬요. (원래 크기 1280x720 그대로)"""
    frames = []
    for v in VIDEOS:
        cap = cv2.VideoCapture(str(ROOT / "datasets" / "videos" / f"{v}.mp4"))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in range(per_video):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * total // per_video)  # 영상 전체에서 고르게
            ok, f = cap.read()
            if ok:
                frames.append(f)
        cap.release()
    return frames


def run_one(name, args):
    """[따로 띄운 프로그램 안에서] 모델 하나만 재고, 1장 처리 시간(ms) 목록을 출력해요."""
    path, person_only = MODELS[name]
    frames = load_frames(args.per_video)
    model = YOLO(str(path), task="detect")
    kw = {"imgsz": 640, "conf": 0.4, "verbose": False}
    if person_only:
        kw["classes"] = [0]  # 사람만 남기기
    for f in frames[:args.warmup]:  # 워밍업 (결과 버림)
        model(f, **kw)
    times, counts = [], []
    for f in frames:
        r = model(f, **kw)[0]
        # 2단계 방식은 사진 준비·박스 정리 시간도 사람 수만큼 더해지니까 '전체' 시간을 재요
        times.append(sum(r.speed.values()))  # preprocess + inference + postprocess
        counts.append(len(r.boxes))
    print("RESULT " + json.dumps({"times": times, "counts": counts}))


def speed(args):
    """모델마다 새 프로그램을 띄워서 재요. (2_optimize/benchmark.py 와 같은 이유: 서로 CPU 를 뺏지 않게)"""
    for name, (path, _) in MODELS.items():
        if not path.exists():
            raise SystemExit(f"{name} 모델이 없어요: {path}\n먼저 export 를 실행하세요.")
    results = {name: {"times": [], "counts": []} for name in MODELS}
    names = list(MODELS)
    for r in range(args.rounds):
        order = names[r % len(names):] + names[:r % len(names)]  # 매 회차 순서 돌리기
        print(f"[{r + 1}회차] {' → '.join(order)}")
        for name in order:
            cmd = [sys.executable, __file__, "speed", "--only", name, "--per-video", str(args.per_video),
                   "--warmup", str(args.warmup)]
            out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True).stdout
            data = json.loads(next(l for l in out.splitlines() if l.startswith("RESULT "))[7:])
            results[name]["times"] += data["times"]
            results[name]["counts"] = data["counts"]  # 찾은 개수는 회차마다 같아요
    n = len(results[names[0]]["counts"])
    print(f"\n===== CPU 속도 (테스트 영상 {n}장 × {args.rounds}회, 1장 전체 처리 시간) =====")
    print(f"{'모델':18s} {'중앙값':>8s} {'FPS':>6s} {'장면당 박스 수(평균)':>18s}")
    for name, d in results.items():
        med = statistics.median(d["times"])
        print(f"{name:18s} {med:6.1f}ms {1000 / med:6.1f} {statistics.mean(d['counts']):14.1f}")
    print("※ 사람 모델은 사람 박스 수, 안전모 모델은 머리 박스 수예요. FPS = 1000 / 중앙값")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["prepare", "export", "accuracy", "speed"], help="할 일")
    parser.add_argument("--per-video", type=int, default=50, help="speed: 영상마다 꺼낼 장면 수")
    parser.add_argument("--rounds", type=int, default=3, help="speed: 몇 번 반복할지")
    parser.add_argument("--warmup", type=int, default=10, help="speed: 측정 전에 버리는 장 수")
    parser.add_argument("--only", choices=list(MODELS), help="(내부용) 이 모델 하나만 재기")
    args = parser.parse_args()
    if args.job == "speed" and args.only:
        run_one(args.only, args)
    elif args.job == "speed":
        speed(args)
    else:
        {"prepare": prepare, "export": export, "accuracy": accuracy}[args.job]()


if __name__ == "__main__":
    main()
