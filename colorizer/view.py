import base64
import os
import tempfile

import cv2
from django.shortcuts import render

from . import pipeline


def home(request):
    context = {}
    upload = request.FILES.get("image") if request.method == "POST" else None

    if request.method == "POST" and upload is None:
        context["error"] = "Choose a black and white image first."
    elif upload is not None:
        suffix = os.path.splitext(upload.name)[1].lower() or ".png"
        if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            context["error"] = "Use a JPG, PNG, or WEBP image."
        else:
            fd, path = tempfile.mkstemp(suffix=suffix)
            try:
                with os.fdopen(fd, "wb") as tmp:
                    for chunk in upload.chunks():
                        tmp.write(chunk)
                colorized = pipeline.colorize_image(path)
                ok, encoded = cv2.imencode(".png", colorized)
                if not ok:
                    context["error"] = "Could not save the colorized image."
                else:
                    with open(path, "rb") as original:
                        original_bytes = original.read()
                    mime = upload.content_type or "image/jpeg"
                    context["original_image"] = (
                        f"data:{mime};base64,"
                        + base64.b64encode(original_bytes).decode()
                    )
                    context["colorized_image"] = (
                        "data:image/png;base64,"
                        + base64.b64encode(encoded.tobytes()).decode()
                    )
                    context["filename"] = os.path.splitext(upload.name)[0] + "-color.png"
            except Exception:
                context["error"] = "That image could not be colorized. Try another file."
            finally:
                if os.path.exists(path):
                    os.remove(path)

    return render(request, "home.html", context)
