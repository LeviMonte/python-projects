from ultralytics import YOLO
import cv2

model = YOLO("runs/obb/train2/weights/best.pt")

results = model.predict("vsbattle.jpg", show=True, save=True)
results = model.predict("weirdtest.jpg", show=True, save=True)
