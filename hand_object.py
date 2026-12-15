import threading
import time
import cv2
import mediapipe as mp
import ollama
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = "qwen2.5vl:3b"
INTERVAL = 1.0
MARGIN = 0.6
CAM = 0
PROMPT = "A person holds an object in their hand. What is the object? Answer with 1-3 words."

detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
        num_hands=1,
        min_hand_detection_confidence=0.6,
    )
)

label = ""
busy = False


def ask(jpeg):
    global label, busy
    try:
        r = ollama.chat(model=MODEL, messages=[
            {"role": "user", "content": PROMPT, "images": [jpeg]}])
        label = r["message"]["content"].strip()
        print(label)
    except Exception as e:
        label = "blad"
        print("ollama:", e)
    finally:
        busy = False


ollama.generate(model=MODEL, prompt="", keep_alive="10m")

cap = cv2.VideoCapture(CAM, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit(f"nie mozna otworzyc kamery {CAM}")
last_ask = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if res.hand_landmarks:
        pts = res.hand_landmarks[0]
        xs = [p.x * w for p in pts]
        ys = [p.y * h for p in pts]
        for x, y in zip(xs, ys):
            cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), -1)

        # kwadrat wokol dloni, zeby przedmiot sie zmiescil
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        half = max(max(xs) - min(xs), max(ys) - min(ys)) * (0.5 + MARGIN)
        x1, x2 = int(max(cx - half, 0)), int(min(cx + half, w))
        y1, y2 = int(max(cy - half, 0)), int(min(cy + half, h))

        if not busy and time.time() - last_ask > INTERVAL and x2 > x1 and y2 > y1:
            last_ask = time.time()
            busy = True
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 336:
                s = 336 / min(crop.shape[:2])
                crop = cv2.resize(crop, None, fx=s, fy=s)
            _, buf = cv2.imencode(".jpg", crop)
            threading.Thread(target=ask, args=(buf.tobytes(),), daemon=True).start()

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("hand", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
