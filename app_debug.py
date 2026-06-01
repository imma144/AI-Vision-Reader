
import os
import sys
print("Starting app_debug.py...", file=sys.stderr)

try:
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    from PIL import Image
    from flask import Flask, request, render_template, jsonify

    print("Imports successful!", file=sys.stderr)

    # استيراد بنية نموذجك الذكي
    from model import ImmaPureCCTVNet
    print("Model imported!", file=sys.stderr)

    app = Flask(__name__)
    UPLOAD_FOLDER = 'static/uploads'
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

    print("App configured!", file=sys.stderr)

    # 1. إعداد النموذج وتجهيز الأوزان
    classes = ['backpack', 'bag', 'bicycle', 'car', 'empty', 'motorcycle', 'person']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImmaPureCCTVNet(num_classes=len(classes))

    print("Model initialized!", file=sys.stderr)

    # تحميل الأوزان المستقرة
    if os.path.exists("imma_pure_model.pt"):
        model.load_state_dict(torch.load("imma_pure_model.pt", map_location=device))
        model.to(device)
        model.eval()
        print("🎯 [Flask] تم دمج أوزان ImmaPureCCTVNet بنجاح وجاهز للاستدلال!", file=sys.stderr)
    else:
        print("⚠️ [Flask] تحذير: ملف الأوزان 'imma_pure_model.pt' غير موجود.", file=sys.stderr)

    print("Model loaded!", file=sys.stderr)

    # 2. مصفوفة التحويلات البكسلية الموزونة
    inference_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print("Transforms created!", file=sys.stderr)

    @app.route('/', methods=['GET'])
    def index():
        # عرض الصفحة الرئيسية
        print("Index route called!", file=sys.stderr)
        return render_template('index.html')

    @app.route('/predict', methods=['POST'])
    def predict():
        print("Predict route called!", file=sys.stderr)
        if 'image' not in request.files:
            return jsonify({'error': 'لم يتم رفع أي صورة'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'اسم الملف فارغ'}), 400

        if file:
            # حفظ الصورة المرفوعة مؤقتاً لعرضها في الواجهة
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)

            try:
                # معالجة الصورة وتمريرها عبر الشبكة العصبية
                raw_image = Image.open(file_path).convert('RGB')
                input_tensor = inference_transform(raw_image).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = F.softmax(outputs, dim=1)[0]
                    confidence, predicted_idx = torch.max(probabilities, 0)

                predicted_class = classes[predicted_idx.item()]
                confidence_percentage = f"{confidence.item() * 100:.2f}%"

                return jsonify({
                    'class': predicted_class.upper(),
                    'confidence': confidence_percentage,
                    'image_path': file_path
                })

            except Exception as e:
                print(f"Error: {str(e)}", file=sys.stderr)
                import traceback
                print(traceback.format_exc(), file=sys.stderr)
                return jsonify({'error': f'حدث خطأ أثناء تحليل الصورة: {str(e)}'}), 500

    print("Routes registered!", file=sys.stderr)
    print("Starting Flask server on port 5000...", file=sys.stderr)
    app.run(debug=False, port=5000)
    print("Server stopped!", file=sys.stderr)
except Exception as e:
    print(f"Error in app_debug.py: {str(e)}", file=sys.stderr)
    import traceback
    print(traceback.format_exc(), file=sys.stderr)
    sys.exit(1)
