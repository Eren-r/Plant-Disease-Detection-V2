"""Grad-CAM for the *Grapes* checkpoint, not the V2 six-class model.

The visualization uses the center-cropped 224 x 224 view actually fed to
EfficientNet-B0. It reveals model attention, not biological causation.
"""
from __future__ import annotations

from io import BytesIO

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torchvision import transforms


def generate_grapes_gradcam(service, image: Image.Image) -> tuple[bytes, dict]:
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image")

    # Image shown to the user matches the preprocessing geometry exactly.
    visible_crop = transforms.CenterCrop(224)(
        transforms.Resize(256)(image.convert("RGB"))
    )
    tensor = service.transform(image.convert("RGB")).unsqueeze(0).to(service.device)
    # Use a short-lived hook, removed even on error; avoids retaining gradients
    # across requests or interfering with the V2 explainability service.
    captured: dict = {}

    def capture(module, inputs, output):
        captured["features"] = output
        output.register_hook(lambda grad: captured.__setitem__("gradients", grad))

    with service.lock, torch.enable_grad():
        handle = service.model.features[-1].register_forward_hook(capture)
        try:
            service.model.zero_grad(set_to_none=True)
            logits = service.model(tensor)
            probabilities = torch.softmax(logits.detach(), dim=1)[0]
            index = int(probabilities.argmax().item())
            logits[0, index].backward()

            gradients = captured.get("gradients")
            features = captured.get("features")
            if gradients is None or features is None:
                raise RuntimeError("Grapes Grad-CAM hooks did not capture model features")

            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * features).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
            cam = cam.detach()[0, 0].float().cpu().numpy()
            cam -= float(cam.min())
            peak = float(cam.max())
            if peak > 0:
                cam /= peak
            score = float(probabilities[index].item())
        finally:
            handle.remove()
            service.model.zero_grad(set_to_none=True)

    heatmap_rgb = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    crop_rgb = np.asarray(visible_crop, dtype=np.uint8)
    blended = np.uint8(np.clip(.60 * crop_rgb + .40 * heatmap_rgb, 0, 255))
    with BytesIO() as buffer:
        Image.fromarray(blended, "RGB").save(buffer, format="PNG")
        png_bytes = buffer.getvalue()
    return png_bytes, {
        "predicted_class": service.classes[index],
        "uncalibrated_score": score,
        "visualized_view": "model_center_crop_224",
        "note": "Grad-CAM indicates image regions influencing the model, not biological evidence of a disease.",
    }
