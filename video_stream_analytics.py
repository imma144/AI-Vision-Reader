import torch
import torch.nn.functional as F
from torchvision import transforms
import cv2
from PIL import Image
import os
import time

from model import ImmaPureCCTVNet


def run_video_stream(video_source=0, model_path="imma_pure_model.pt"):
    print("===============================================================")
    print("🚀 ImmaPureCCTVNet - Real-Time Dynamic Video Analytics Stream 🚀")
    print("===============================================================")

    classes = ['backpack', 'bag', 'bicycle', 'car', 'empty', 'motorcycle', 'person']
    num_classes = len(classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImmaPureCCTVNet(num_classes=num_classes)

    if not os.path.exists(model_path):
        print(f"❌ خطأ: لم يتم العثور على ملف الأوزان المدربة '{model_path}'!")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print(f"💾 تم دمج الأوزان المعايرة بنجاح. التشغيل معتمد على عتاد: {device}")

    inference_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"❌ خطأ: تعذر الوصول إلى مصدر الفيديو المحدد: {video_source}")
        return

    print("\n🟢 تم بدء التدفق البصري بنجاح. اضغط على مفتاح 'Q' في لوحة التحكم لإيقاف التشغيل.")
    print("---------------------------------------------------------------")

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ تنبيه: انتهى ملف الفيديو أو انقطع الاتصال بالبث المباشر.")
            break

        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        input_tensor = inference_transforms(pil_image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, 0)

        predicted_class = classes[predicted_idx.item()]
        confidence_percentage = confidence.item() * 100

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
        prev_time = current_time

        box_color = (0, 255, 0) if predicted_class != "empty" else (0, 255, 255)

        cv2.rectangle(frame, (10, 10), (420, 85), (0, 0, 0), -1)

        status_text = f"DETECTED: {predicted_class.upper()} ({confidence_percentage:.1f}%)"
        cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

        fps_text = f"Performance Speed: {fps:.1f} FPS"
        cv2.putText(frame, fps_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("ImmaPureCCTVNet - Live Video Analytics", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("🛑 تم إيقاف التدفق المباشر بناءً على رغبة المستخدم.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("🧹 تم تحرير موارد الكاميرا وإغلاق النظام بنجاح.")


if __name__ == "__main__":
    run_video_stream(video_source=0)
