from ultralytics import YOLO
from vibration import compute_vibration_score
import cv2


model = YOLO("runs/detect/train5/weights/best.pt")


results = model("road.jpg")


img = results[0].plot()


cv2.imshow("Pothole Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()


potholes = len(results[0].boxes)


pothole_score = min(1, potholes / 5)


vibration_score = compute_vibration_score("dataset/vibration/accdata.csv")


RQI = 0.6 * pothole_score + 0.4 * vibration_score

print("Potholes detected:", potholes)
print("Pothole score:", pothole_score)
print("Vibration score:", vibration_score)
print("Road Quality Index:", RQI)