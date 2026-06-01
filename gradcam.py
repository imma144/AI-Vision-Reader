
import torch
import numpy as np
import cv2
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.feats = []
        self.grads = []
        
        self.target_layer.register_forward_hook(self._save_feats)
        self.target_layer.register_backward_hook(self._save_grads)

    def _save_feats(self, module, input, output):
        self.feats.append(output.detach())

    def _save_grads(self, module, grad_input, grad_output):
        self.grads.append(grad_output[0].detach())

    def generate(self, x, class_idx=None):
        self.model.eval()
        self.feats = []
        self.grads = []
        
        outputs = self.model(x)
        if class_idx is None:
            class_idx = outputs.argmax(dim=1).item()
        
        self.model.zero_grad()
        outputs[0, class_idx].backward()
        
        feat = self.feats[0].cpu().numpy()[0]
        grad = self.grads[0].cpu().numpy()[0]
        
        weights = np.mean(grad, axis=(1, 2))
        cam = np.zeros(feat.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * feat[i]
        
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def overlay_cam(img_path, cam):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
