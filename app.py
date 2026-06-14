import os
import cv2
from ultralytics import YOLO

# ১. টার্মিনালের বাড়তি লগ হাইড করার জন্য
os.environ["YOLO_VERBOSE"] = "False"

# ২. YOLOv8 মডেল লোড করা
model = YOLO('yolov8n.pt') 

# ৩. ওয়েবক্যাম চালু করা
cap = cv2.VideoCapture(0)

print("\n" + "="*50)
print("🚀 SYSTEM STATUS: Live Tracking Active")
print("👉 Press 'q' on the video window to close the program.")
print("="*50 + "\n")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("❌ Error: Webcam frame missing.")
        break

    # ৪. ইমেজ প্রসেসিং (স্ট্যান্ডার্ড সাইজ)
    processed_frame = cv2.resize(frame, (640, 480))
    
    # ৫. YOLOv8 ইনফারেন্স
    results = model(processed_frame, verbose=False)

    # 💡 ৬. YOLO-র নিজস্ব ম্যাজিক ফাংশন (.plot)
    # এটি নিখুঁতভাবে অবজেক্টের ওপর রঙিন বক্স এবং নাম (Text) লিখে দেবে
    annotated_frame = results[0].plot()

    # ৭. আউটপুট স্ক্রিনে দেখানো
    cv2.imshow("Sign Language Decoder (YOLOv8 + OpenCV Platform)", annotated_frame)

    # 'q' প্রেস করলে বন্ধ হবে
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# রিসোর্স ফ্রি করা
cap.release()
cv2.destroyAllWindows()
print("\n🔒 Pipeline Terminated Cleanly.")