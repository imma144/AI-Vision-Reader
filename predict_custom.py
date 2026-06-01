import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
import os

from model import ImmaPureCCTVNet


def predict_single_image(image_path, model_path="imma_pure_model.pt"):
    print("===============================================================")
    print("🎯 ImmaPureCCTVNet - Real-Time Inference & Prediction Script 🎯")
    print("===============================================================")

    classes = ['backpack', 'bag', 'bicycle', 'car', 'empty', 'motorcycle', 'person']
    num_classes = len(classes)

    if not os.path.exists(image_path):
        print(f"❌ خطأ: لم يتم العثور على الصورة المراد فحصها في المسار: {image_path}")
        return

    if not os.path.exists(model_path):
        print(f"❌ خطأ: ملف الأوزان المدربة '{model_path}' غير موجود! تأكدي من إتمام التدريب أولاً.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImmaPureCCTVNet(num_classes=num_classes)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print("💾 تم تحميل الأوزان المستقرة والمعايرة بنجاح.")

    prediction_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        raw_image = Image.open(image_path).convert('RGB')
        input_tensor = prediction_transforms(raw_image).unsqueeze(0).to(device)
    except Exception as e:
        print(f"❌ خطأ أثناء قراءة ومعالجة الصورة: {e}")
        return

    print("🔍 جاري فك الشفرة البصرية وتحليل المعالم...")
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]
        confidence, predicted_idx = torch.max(probabilities, 0)

    predicted_class = classes[predicted_idx.item()]
    confidence_percentage = confidence.item() * 100

    print("\n================📊 نتائج التحليل البصري 📊================")
    print(f"📦 الفئة المتوقعة: {predicted_class.upper()}")
    print(f"🛡️ نسبة الثقة الإحصائية: {confidence_percentage:.2f}%")
    print("==========================================================")

    try:
        draw = ImageDraw.Draw(raw_image)
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except IOError:
            font = ImageFont.load_default()

        result_text = f"{predicted_class.upper()} ({confidence_percentage:.1f}%)"

        draw.rectangle([10, 10, 350, 45], fill="black")
        draw.text((15, 12), result_text, fill="green" if predicted_class != "empty" else "yellow", font=font)

        output_filename = "predicted_output.jpg"
        raw_image.save(output_filename)
        print(f"🎨 تم رسم النتيجة وحفظ الصورة بنجاح باسم: '{output_filename}'")

        raw_image.show()

    except Exception as e:
        print(f"⚠️ تنبيه: نجح التوقع ولكن تعذر رسم النص أو عرض الصورة: {e}")


if __name__ == "__main__":
    target_image = "test.jpg"

    predict_single_image(image_path=target_image)
