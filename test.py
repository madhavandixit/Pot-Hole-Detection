from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train5/weights/best.pt")

results = model("road.jpg")


img = results[0].plot()

cv2.imshow("Detection", img)

cv2.waitKey(0)
cv2.destroyAllWindows()
