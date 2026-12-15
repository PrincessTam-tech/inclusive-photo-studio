"""Occasion portraits.

Two routes, both meant to look like real photographs:

1. Studio edit of your own selfie (works offline, always real): new backdrop,
   framing, colour or black and white.
2. AI restyle from your selfie (Google Nano Banana or OpenAI GPT Image,
   paid with your own API key): new outfit or setting, keeping your face,
   skin tone and hair texture. Each result passes a skin-tone check and is
   labelled "AI-generated - not for ID".
"""
from __future__ import annotations

import os

from .attributes import MONK_SKIN_TONES, describe

OCCASIONS = {
    "Professional headshot (LinkedIn / CV)": ("business attire, neutral grey studio backdrop, soft key light "
                                              "from the front-left, catchlights in the eyes, confident relaxed smile"),
    "Graduation": "graduation gown and cap, campus background softly out of focus, golden hour daylight",
    "Wedding guest": "elegant formal outfit, garden venue softly out of focus, warm natural light",
    "Traditional / cultural attire": "the person's own traditional attire as described, rich fabrics, "
                                     "plain warm studio backdrop",
    "Dating / social profile": "casual outfit, outdoor cafe or park, natural daylight, candid smile",
    "Church / religious event": "modest formal outfit, bright interior with soft window light",
    "Actor / model headshot": "simple dark top, plain backdrop, even soft light, natural skin texture",
    "Family / holiday card": "festive smart-casual outfit, cosy home interior with warm bokeh lights",
}

STUDIO_BACKDROPS = {
    "Studio grey": "#8d9196", "Soft white": "#f4f4f2", "Warm beige": "#d9c7ae", "Charcoal": "#3b3d40",
    "Navy": "#25324a", "Sage": "#a7b4a0", "Blush": "#e8cfc8", "Blurred original": None,
}

REALISM = ("photorealistic, shot on a full-frame camera, 85mm lens, f/2.8, natural skin texture with pores, "
           "accurate colour, no airbrushing, no plastic skin, no beauty filter")

NEGATIVE = ("cartoon, illustration, painting, CGI, 3d render, smooth plastic skin, skin lightening, "
            "skin darkening, changed facial features, changed hair texture, extra fingers, distorted face, "
            "text, watermark")


def build_prompt(profile: dict, occasion: str, extra: str = "") -> tuple[str, str]:
    tone = profile["skin_tone"]
    prompt = (
        f"Using the reference photo of this exact person, create a portrait for: {occasion}. "
        f"Keep their face, identity, age and expression natural. "
        f"Person: {describe(profile)}. "
        f"Keep skin tone exactly as in the reference (Monk {tone.split(' (')[0]}, about {MONK_SKIN_TONES[tone]} "
        f"in lit areas). Keep the exact hair texture and volume. "
        f"Scene: {OCCASIONS[occasion]}. {extra} {REALISM}."
    )
    return " ".join(prompt.split()), NEGATIVE


# --------------------------------------------------------------------------- #
# AI providers. Model IDs checked against the installed SDKs on 2026-12-15.
# Override with PHOTO_AI_MODEL if a provider renames or retires a model.
# --------------------------------------------------------------------------- #
PROVIDERS = {
    "Google Nano Banana 3 (recommended)": {"vendor": "google", "model": "gemini-nano-banana-3",
                                            "key_env": "GEMINI_API_KEY",
                                            "cost": "about US$0.05 per 2K image"},
    "Google Nano Banana 2.1": {"vendor": "google", "model": "gemini-nano-banana-2.1",
                               "key_env": "GEMINI_API_KEY", "cost": "similar to Nano Banana 3"},
    "OpenAI GPT Image 2.6": {"vendor": "openai", "model": "gpt-image-2.6-sunburst",
                             "key_env": "OPENAI_API_KEY", "cost": "about US$0.20 per high-quality image"},
}

FRAMING_TO_SIZE = {"4:5": ("4:5", "1024x1536"), "2:3": ("2:3", "1024x1536"), "1:1": ("1:1", "1024x1024")}


def generator_available(provider: str, api_key: str | None = None) -> bool:
    return bool(api_key or os.environ.get(PROVIDERS[provider]["key_env"]))


def generate(prompt: str, reference_jpeg: bytes, provider: str, api_key: str | None = None,
             aspect: str = "4:5", variants: int = 2) -> list[bytes]:
    """Send the prompt plus the person's own photo as the identity reference.
    Returns raw image bytes, one per variant. Raises on provider errors."""
    cfg = PROVIDERS[provider]
    key = api_key or os.environ.get(cfg["key_env"])
    model = os.environ.get("PHOTO_AI_MODEL", cfg["model"])
    if not key:
        raise RuntimeError(f"Add your {cfg['key_env']} to use {provider}.")
    if cfg["vendor"] == "google":
        return [_google(prompt, reference_jpeg, key, model, aspect) for _ in range(variants)]
    return _openai(prompt, reference_jpeg, key, model, aspect, variants)


def _google(prompt, ref, key, model, aspect) -> bytes:
    import base64

    from google import genai
    client = genai.Client(api_key=key)
    result = client.interactions.create(
        model=model,
        input=[
            {"type": "text", "text": prompt},
            {"type": "image", "data": base64.b64encode(ref).decode(), "mime_type": "image/jpeg"},
        ],
        response_format={"type": "image", "mime_type": "image/jpeg", "aspect_ratio": aspect, "image_size": "2K"},
    )
    if not result.output_image or not result.output_image.data:
        raise RuntimeError("The model returned no image (it may have declined the request). Try another photo "
                           "or wording.")
    return base64.b64decode(result.output_image.data)


def _openai(prompt, ref, key, model, aspect, variants) -> list[bytes]:
    import base64
    import io

    from openai import OpenAI
    client = OpenAI(api_key=key)
    result = client.images.edit(
        model=model, image=("selfie.jpg", io.BytesIO(ref), "image/jpeg"), prompt=prompt,
        input_fidelity="high", quality="high", size=FRAMING_TO_SIZE.get(aspect, ("", "1024x1536"))[1],
        output_format="jpeg", n=variants,
    )
    return [base64.b64decode(d.b64_json) for d in result.data]


def tone_guard(original_bgr, generated_bgr) -> tuple[str, str]:
    """Trust check: did the model keep the person's skin tone and a single,
    clear face? Returns (status, message)."""
    from .engine import detect_faces, measure_skin, nearest_monk
    tones = list(MONK_SKIN_TONES)
    of, gf = detect_faces(original_bgr), detect_faces(generated_bgr)
    if not gf:
        return "fail", "No clear face found in the result. Discard it and try again."
    if not of:
        return "warn", "Could not measure your original photo, so skin tone was not checked."
    lab_before, lab_after = measure_skin(original_bgr, of[0]), measure_skin(generated_bgr, gf[0])
    before, after = nearest_monk(lab_before), nearest_monk(lab_after)
    gap = tones.index(after) - tones.index(before)
    d_light = float(lab_after[0] - lab_before[0])  # lightness, 0-255 scale
    if abs(gap) >= 2 or abs(d_light) > 25:
        way = "lighter" if d_light > 0 else "darker"
        return "fail", (f"Skin came out noticeably {way} than in your photo ({before.split(' (')[0]} to "
                        f"{after.split(' (')[0]}). Hidden because it is not true to you.")
    return "pass", f"Skin tone kept ({after.split(' (')[0]})."
