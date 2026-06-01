
import os
import cv2
import torch
import torch.nn.functional as F
from flask import Flask, render_template, request, jsonify
from torchvision import transforms
from PIL import Image
from model import ImmaPureCCTVNet
from gradcam import GradCAM, overlay_cam

app = Flask(__name__)
UPLOAD_DIR = "static/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR

classes = ["backpack", "bag", "bicycle", "car", "empty", "motorcycle", "person"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ImmaPureCCTVNet(num_classes=len(classes))

total_params = sum(p.numel() for p in model.parameters())
print(f"📊 Total params: {total_params:,}")

if os.path.exists("imma_pure_model.pt"):
    model.load_state_dict(torch.load("imma_pure_model.pt", map_location=device), strict=False)
    model.to(device)
    model.eval()
    print("🎯 Model loaded and ready!")

img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

gradcam = GradCAM(model, model.features[-1])

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(file_path)

    try:
        img = Image.open(file_path).convert("RGB")
        input_tensor = img_transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)[0]
            conf, pred_idx = torch.max(probs, 0)
        
        cam = gradcam.generate(input_tensor, pred_idx.item())
        overlay = overlay_cam(file_path, cam)
        cam_path = os.path.join(app.config["UPLOAD_FOLDER"], "interpretability.jpg")
        cv2.imwrite(cam_path, overlay)
        
        pred_class = classes[pred_idx.item()].upper()
        conf_pct = f"{conf.item() * 100:.2f}%"
        return jsonify({
            "class": pred_class,
            "confidence": conf_pct,
            "interpretability_path": cam_path
        })
    except Exception as e:
        return jsonify({"error": f"Error processing image: {str(e)}"}), 500

if __name__ == "__main__":
    print("✅ Server is starting at http://127.0.0.1:5000")
    app.run(debug=False, port=5000, use_reloader=False)
