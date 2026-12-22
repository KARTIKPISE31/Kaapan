"""KAAPAN 2.0 prototype: webcam drowsiness and head-turn alerts. Press q to quit."""
import math, sys, time

# Starting thresholds: calibrate for your face and camera.
EAR_MIN, MAR_MAX = 0.21, 0.60
TURN_MIN, TURN_MAX = 0.30, 0.70
HOLD = {"EYES CLOSED": 1.5, "YAWNING": 1.0, "LOOKING AWAY": 2.0, "FACE NOT VISIBLE": 2.0}
LEFT = [33, 160, 158, 133, 153, 144]
RIGHT = [362, 385, 387, 263, 373, 380]

def ear(p):
    return (math.dist(p[1], p[5]) + math.dist(p[2], p[4])) / (2 * math.dist(p[0], p[3]))

class Timer:
    """True once a condition has held continuously for `hold` seconds."""
    def __init__(self, hold):
        self.hold, self.start = hold, None
    def update(self, active, now):
        if not active:
            self.start = None
            return False
        if self.start is None:
            self.start = now
        return now - self.start >= self.hold

def beep():
    if sys.platform == "win32":
        import winsound
        winsound.Beep(1500, 200)
    else:
        print("\a", end="", flush=True)

def main():
    import cv2, mediapipe as mp
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        sys.exit("No camera found.")
    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
    timers = {k: Timer(v) for k, v in HOLD.items()}
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        state = dict.fromkeys(HOLD, False)
        info = ""
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            pt = lambda i: (lm[i].x * w, lm[i].y * h)
            e = (ear([pt(i) for i in LEFT]) + ear([pt(i) for i in RIGHT])) / 2
            m = math.dist(pt(13), pt(14)) / math.dist(pt(61), pt(291))
            turn = (pt(1)[0] - pt(234)[0]) / (pt(454)[0] - pt(234)[0])
            state.update({"EYES CLOSED": e < EAR_MIN, "YAWNING": m > MAR_MAX,
                          "LOOKING AWAY": not TURN_MIN < turn < TURN_MAX})
            info = f"EAR {e:.2f}  MAR {m:.2f}  TURN {turn:.2f}"
        else:
            state["FACE NOT VISIBLE"] = True
        now = time.monotonic()
        alerts = [k for k, t in timers.items() if t.update(state[k], now)]
        cv2.putText(frame, info, (10, 25), 0, 0.6, (255, 255, 0), 2)
        for n, a in enumerate(alerts):
            cv2.putText(frame, "ALERT: " + a, (10, 65 + 35 * n), 0, 0.9, (0, 0, 255), 2)
        cv2.imshow("KAAPAN 2.0", frame)
        if alerts:
            beep()
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
