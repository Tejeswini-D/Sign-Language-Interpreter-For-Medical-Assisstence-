import cv2
from predictor import SignPredictor

p = SignPredictor(threshold=0.3)
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = p.process(frame)
    txt = f"hands={r.num_hands} raw={r.raw_label} {r.raw_confidence:.2f} -> {r.label}"
    cv2.putText(r.frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("test", r.frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()