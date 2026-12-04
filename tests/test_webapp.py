import io

import pytest
from PIL import Image

from chromalux.inference import CHECKPOINT_DIR

if not any(CHECKPOINT_DIR.glob("*.pth")):
    pytest.skip("no checkpoints present", allow_module_level=True)

from webapp.app import app  # noqa: E402  (pre-loads the default model)


@pytest.fixture
def client():
    return app.test_client()


def test_models_endpoint_lists_checkpoints(client):
    models = client.get("/api/models").get_json()["models"]
    assert models and models[0]["is_recommended"]


def test_enhance_returns_images(client):
    buf = io.BytesIO()
    Image.new("RGB", (70, 50), (10, 10, 20)).save(buf, format="PNG")
    buf.seek(0)
    res = client.post("/api/enhance", data={"image": (buf, "dark.png")}, content_type="multipart/form-data")
    body = res.get_json()
    assert res.status_code == 200, body
    assert body["resolution"] == "70 × 50"
    assert body["enhanced"].startswith("data:image/jpeg;base64,")


def test_enhance_rejects_path_traversal(client):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format="PNG")
    buf.seek(0)
    res = client.post("/api/enhance", data={"image": (buf, "x.png"), "model": "../checkpoints/stable_best_psnr.pth"},
                      content_type="multipart/form-data")
    assert res.status_code == 500
