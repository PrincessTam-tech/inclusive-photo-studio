"""Compliance and quality checks. Each check returns (status, title, detail)
where status is 'pass', 'warn' or 'fail'. These are guidance, not a
guarantee: the issuing authority always makes the final decision."""
from __future__ import annotations

import cv2
import numpy as np

from .attributes import LIGHT_HAIR, MONK_SKIN_TONES
from .engine import Face, measure_skin, nearest_monk, skin_region
from .specs import PhotoSpec

TONES = list(MONK_SKIN_TONES)


def run_checks(*, original: np.ndarray, faces: list[Face], face: Face, spec: PhotoSpec, profile: dict,
               photo: np.ndarray, head_fraction: float, padded: bool, scale: float,
               edits: list[str], background_replaced: bool, gamma: float) -> list[tuple[str, str, str]]:
    out = []

    # One person only.
    if len(faces) == 1:
        out.append(("pass", "One face found", "Only you are in the photo."))
    else:
        out.append(("fail", f"{len(faces)} faces found", "The photo must show only you. Retake without others."))

    # Head size.
    lo, hi = spec.head_min, spec.head_max
    status = "pass" if lo <= head_fraction <= hi else "fail"
    out.append((status, "Head size", f"Chin to top of head is {head_fraction:.0%} of the photo height "
                                     f"(allowed {lo:.0%}-{hi:.0%})."))

    # Resolution: are we enlarging the original a lot?
    if scale > 1.6:
        out.append(("warn", "Low resolution", "Your face is small in the original, so it was enlarged and may look "
                                              "soft. Move closer or use the back camera at full resolution."))
    else:
        out.append(("pass", "Resolution", "Enough detail for the output size."))

    if padded:
        out.append(("warn", "Photo edge filled in", "The original was too tightly framed, so an edge was filled "
                                                     "with background colour. Retake with more space around you."))

    # Sharpness on the face, normalised by face size.
    fy0, fy1 = face.y, face.y + face.h
    gray = cv2.cvtColor(original[fy0:fy1, face.x:face.x + face.w], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (200, 200), interpolation=cv2.INTER_AREA)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    out.append(("pass" if sharp > 40 else "warn", "Sharpness",
                "In focus." if sharp > 40 else f"The face looks blurred (score {sharp:.0f}). Hold still, "
                                                "tap to focus, or prop the phone up and use a timer."))

    # Exposure on the face (clipping), judged on the ORIGINAL.
    lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
    m = skin_region(original, face) > 0
    l = lab[..., 0][m]
    blown, crushed = float(np.mean(l > 250)), float(np.mean(l < 10))
    if blown > 0.03:
        out.append(("warn", "Bright spots on skin", "Part of your face is overexposed (shine or flash). "
                                                    "Turn off the flash, face a window, and blot shine."))
    elif crushed > 0.08:
        out.append(("warn", "Face too dark to recover", "Some facial detail is lost in shadow. Add soft light "
                                                         "from in front, like a window or a lamp behind the phone."))
    else:
        out.append(("pass", "Exposure", "No blown highlights or crushed shadows on your face."))

    # Even lighting: compare cheeks.
    left = lab[..., 0][int(face.y + .55 * face.h):int(face.y + .7 * face.h), int(face.x + .2 * face.w):int(face.x + .4 * face.w)]
    right = lab[..., 0][int(face.y + .55 * face.h):int(face.y + .7 * face.h), int(face.x + .6 * face.w):int(face.x + .8 * face.w)]
    if left.size and right.size:
        a, b = float(np.median(left)), float(np.median(right))
        ratio = min(a, b) / max(a, b, 1)
        if ratio < 0.78:
            out.append(("warn", "Shadow on one side", "One side of your face is much darker. Face the light "
                                                      "source directly, or bounce light with a white sheet."))
        else:
            out.append(("pass", "Even lighting", "Both sides of your face are evenly lit."))

    # Declared vs measured tone: a big gap means the light is changing how you look.
    measured = nearest_monk(measure_skin(original, face))  # before any correction
    declared = profile.get("skin_tone")
    if declared in TONES:
        gap = abs(TONES.index(measured) - TONES.index(declared))
        if gap == 2:
            out.append(("pass", "Skin tone close", f"Photo reads as {measured.split(' (')[0]}, close to your "
                        f"choice of {declared.split(' (')[0]}. Daylight from a window gives the truest match."))
        elif gap >= 3:
            out.append(("warn", "Skin tone looks different", f"You chose {declared.split(' (')[0]}, the photo reads "
                        f"as {measured.split(' (')[0]}. Coloured or dim light is likely shifting it. Retake by a "
                        f"window in daylight for a true match."))
        else:
            out.append(("pass", "True skin tone", f"Photo reads as {measured.split(' (')[0]}, matching your "
                                                  f"choice of {declared.split(' (')[0]}."))

    # Background.
    border = np.concatenate([photo[:int(photo.shape[0] * .12), :].reshape(-1, 3),
                             photo[:int(photo.shape[0] * .5), :int(photo.shape[1] * .06)].reshape(-1, 3),
                             photo[:int(photo.shape[0] * .5), -int(photo.shape[1] * .06):].reshape(-1, 3)])
    lum = border.mean(axis=1)
    if lum.std() > 14:
        out.append(("warn", "Background not plain", "There is texture or objects behind you. Stand in front of "
                                                     "a plain light wall or door, about 1 m away."))
    elif lum.mean() < 180:
        out.append(("warn", "Background too dark", f"Needs to be {spec.background_rule.lower()}."))
    else:
        out.append(("pass", "Background", f"Plain and light ({spec.background_rule})."))

    if profile.get("hair_colour", "").startswith(LIGHT_HAIR) and lum.mean() > 235:
        out.append(("warn", "Light hair on light background", "Your hair may blend into the background. "
                    "Where allowed, use light grey or off-white so the outline of your head is clear."))

    # Glasses / headwear.
    g = profile.get("glasses", "None")
    if g != "None" and not spec.glasses_allowed:
        status = "warn" if g.startswith("Medical") else "fail"
        out.append((status, "Glasses", "Glasses are not allowed for this document"
                    + (" unless you include the signed medical statement." if status == "warn" else ". Remove them.")))
    elif g != "None":
        out.append(("warn", "Glasses", "Allowed, but no glare on the lenses and frames must not cover your eyes."))
    hw = profile.get("headwear", "None")
    if hw != "None":
        out.append(("pass", "Head covering", f"{hw} is accepted for religious or medical reasons. Your full face "
                    "from chin to forehead must show, with no shadows on it."))

    # Edits. A plain-background swap is what most at-home tools do and is
    # normally accepted; changing how you look is not. Say both plainly.
    big_exposure = abs(gamma - 1) > 0.15
    note = ""
    if background_replaced:
        note += (" Only the background was replaced; your face, skin and hair are untouched. Authorities ban "
                 "edits that change your appearance, so if an officer asks, this is a background change only. "
                 "For the very safest photo, also stand in front of a plain light wall.")
    if big_exposure:
        note += " The brightness change was larger than usual: retaking in better light is safer."
    out.append(("warn" if big_exposure else "pass", "Edits applied",
                ("; ".join(edits) or "Crop and resize only") + f". Rule: {spec.edits_rule}" + note))

    out.append(("pass" if spec.verified else "warn", "Spec source",
                f"Checked against the official page on {spec.verified}." if spec.verified
                else "These measurements are common defaults, not yet checked against the official page. "
                     "Confirm with the embassy or passport office."))
    return out

