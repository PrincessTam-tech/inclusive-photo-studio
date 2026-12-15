"""Run: pytest -q  (uses the scikit-image sample portrait; pip install scikit-image)"""
import cv2
import numpy as np
import pytest

from photo_engine import attributes as A
from photo_engine import engine as E
from photo_engine.specs import SPECS

skimage = pytest.importorskip("skimage.data")
PROFILE = dict(skin_tone="MST 3", headwear="None", hair_type="2A - loose waves",
               hair_length="Chin length", hair_style="Worn out / loose", hair_colour="Light brown")


@pytest.fixture(scope="module")
def img():
    return cv2.cvtColor(skimage.astronaut(), cv2.COLOR_RGB2BGR)


def darken(img, gamma):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = (255 * (lab[..., 0] / 255.0) ** gamma).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


@pytest.mark.parametrize("gamma", [1.0, 1.8, 2.6])
def test_one_face_found_even_in_low_light(img, gamma):
    assert len(E.detect_faces(darken(img, gamma))) == 1


@pytest.mark.parametrize("spec_name", list(SPECS))
def test_head_size_within_spec(img, spec_name):
    spec = SPECS[spec_name]
    face = E.detect_faces(img)[0]
    alpha = E.person_mask(img, face, face.y - A.head_top_offset(PROFILE) * face.h)
    top, _ = E.estimate_head_top(face, PROFILE, alpha)
    photo, frac, _, _ = E.crop_to_spec(img, face, top, spec, spec.background)
    assert photo.shape[1::-1] == spec.digital_px
    assert spec.head_min <= frac <= spec.head_max


def test_exposure_never_changes_skin_hue(img):
    face = E.detect_faces(img)[0]
    out, gamma = E.exposure_to_tone(darken(img, 1.8), face, "MST 3")
    before = E.measure_skin(darken(img, 1.8), face)
    after = E.measure_skin(out, face)
    assert gamma < 1  # brightened
    hue = lambda lab: np.degrees(np.arctan2(lab[2] - 128, lab[1] - 128))
    assert abs(hue(before) - hue(after)) < 4


def test_bigger_hair_raises_head_top():
    afro = dict(PROFILE, hair_type="4C - tightly coiled", hair_length="Shoulder length", hair_style="Afro (picked out)")
    cornrows = dict(afro, hair_style="Cornrows")
    gele = dict(PROFILE, headwear="Headwrap / gele")
    assert A.head_top_offset(afro) > A.head_top_offset(cornrows)
    assert A.head_top_offset(gele) > A.head_top_offset(PROFILE)


def test_us_file_under_240kb(img):
    spec = SPECS["US passport / US visa (2x2 in)"]
    face = E.detect_faces(img)[0]
    photo, *_ = E.crop_to_spec(img, face, face.y - 0.3 * face.h, spec, spec.background)
    assert len(E.jpeg_bytes(photo, spec.max_kb)) <= 240 * 1024


def test_tone_guard_rejects_lightened_skin(img):
    from photo_engine.portraits import tone_guard
    assert tone_guard(img, img)[0] == "pass"
    assert tone_guard(darken(img, 2.6), img)[0] == "fail"  # result came out much lighter


def test_openai_provider_call_shape(img, monkeypatch):
    import base64
    import types

    import openai
    from photo_engine import portraits as P
    seen = {}

    class FakeImages:
        def edit(self, **kw):
            seen.update(kw)
            data = [types.SimpleNamespace(b64_json=base64.b64encode(b"img").decode())] * kw["n"]
            return types.SimpleNamespace(data=data)

    monkeypatch.setattr(openai, "OpenAI", lambda api_key: types.SimpleNamespace(images=FakeImages()))
    out = P.generate("p", E.jpeg_bytes(img), "OpenAI GPT Image 2.6", "k", "4:5", 2)
    assert out == [b"img", b"img"] and seen["input_fidelity"] == "high"


def test_auto_background_white_by_default_soft_for_light_hair():
    from photo_engine.specs import choose_background
    us = SPECS["US passport / US visa (2x2 in)"]
    dark = dict(PROFILE, hair_colour="Jet black", skin_tone="MST 9")
    assert choose_background(us, dark)[0] == "#ffffff"
    assert choose_background(us, dict(dark, hair_colour="Platinum / ash blonde"))[0] != "#ffffff"
    strict = SPECS["India passport / visa (2x2 in)"]   # plain white only
    assert choose_background(strict, dict(dark, hair_colour="Platinum / ash blonde"))[0] == "#ffffff"


def test_replace_background_gives_clean_plain_corners(img):
    face = E.detect_faces(img)[0]
    alpha = E.person_mask(img, face, face.y - A.head_top_offset(PROFILE) * face.h)
    out = E.replace_background(img, alpha, face, "#ffffff")
    corner = out[:20, :20].reshape(-1, 3)
    assert corner.min() >= 250
    core = (slice(face.y + face.h // 3, face.y + face.h // 2), slice(face.x + face.w // 3, face.x + face.w // 2))
    assert np.array_equal(out[core], img[core])  # face pixels untouched
