"""API isolation: Grapes explanations must never use the Potato/Tomato model."""
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

import app.api as api_module


client = TestClient(api_module.app)


def make_image():
    img = Image.new("RGB", (224, 224), "green")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def upload(crop, data=None):
    return client.post(
        "/explain-crop", data={"crop": crop},
        files={"file": ("grape.jpg", data or make_image(), "image/jpeg")}
    )


def test_explain_grapes_routes_to_grape_service_not_v2(monkeypatch):
    invoked = []

    class FakeGrapeService:
        def explain(self, image):
            invoked.append(image.size)
            buf = BytesIO()
            Image.new("RGB", (224, 224), "red").save(buf, format="PNG")
            return buf.getvalue(), {
                "predicted_class": "Grapes_Black_rot",
                "uncalibrated_score": .91,
                "visualized_view": "model_center_crop_224",
            }

    monkeypatch.setattr(api_module, "get_grape_service", lambda: FakeGrapeService())
    response = upload("Grapes")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-predicted-class"] == "Grapes_Black_rot"
    assert response.headers["x-explanation-status"] == "experimental"
    assert invoked == [(224, 224)]


def test_explain_other_crops_cannot_call_grape_model(monkeypatch):
    def must_not_run():
        raise AssertionError("V2 must not be routed to Grapes explain endpoint")
    monkeypatch.setattr(api_module, "get_grape_service", must_not_run)
    assert upload("Potato").status_code == 422
    assert upload("Tomato").status_code == 422


def test_explain_rejects_invalid_grape_image():
    response = client.post(
        "/explain-crop", data={"crop": "Grapes"},
        files={"file": ("fake.jpg", b"not a picture", "image/jpeg")}
    )
    assert response.status_code == 400


def test_existing_v2_explain_route_still_exists():
    paths = [route.path for route in api_module.app.routes]
    assert "/explain" in paths
    assert "/explain-crop" in paths
