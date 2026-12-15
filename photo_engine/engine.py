"""Core image processing: face finding, person cut-out, tone-true
correction, spec cropping, portraits and print sheets.

Images are OpenCV BGR uint8 arrays throughout.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np

from .attributes import MONK_SKIN_TONES, head_top_offset
from .specs import MM_PER_INCH, PhotoSpec

# Where features sit inside an OpenCV Haar frontal-face box, in box heights
# from the box top. Tuned by eye on test photos; the app lets people nudge.
EYE_LINE = 0.40
CHIN_LINE = 1.05


@dataclass
class Face:
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def eye_y(self) -> float:
        return self.y + EYE_LINE * self.h

    @property
    def chin_y(self) -> float:
        return self.y + CHIN_LINE * self.h


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
_CASCADE = None


def _cascade():
    global _CASCADE
    if _CASCADE is None:
        _CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _CASCADE


def detect_faces(img: np.ndarray) -> list[Face]:
    """Find frontal faces. Runs on a contrast-equalised copy as well as the
    plain one, because a single global exposure often leaves deep skin tones
    in low light with too little contrast for the detector."""
    h, w = img.shape[:2]
    scale = 800 / max(h, w) if max(h, w) > 800 else 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    min_side = int(min(gray.shape) * 0.08)
    found = []
    for g in (gray, clahe):
        rects, _, weights = _cascade().detectMultiScale3(
            g, scaleFactor=1.08, minNeighbors=6, minSize=(min_side, min_side), outputRejectLevels=True)
        found.extend((float(wt), tuple(r)) for r, wt in zip(rects, np.ravel(weights)))
    if not found:
        return []
    # Keep confident detections only: a contrast-boosted pass can produce a
    # weak false face in patterned backgrounds.
    best = max(wt for wt, _ in found)
    confident = [(wt, r) for wt, r in found if wt >= max(1.0, 0.5 * best)]
    faces = _merge([Face(*(int(v / scale) for v in r)) for _, r in sorted(confident, reverse=True)])
    return faces


def _merge(faces: list[Face]) -> list[Face]:
    kept: list[Face] = []
    for f in faces:  # already ordered by confidence
        if all(_iou(f, k) < 0.3 for k in kept):
            kept.append(f)
    return kept


def _iou(a: Face, b: Face) -> float:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / float(a.w * a.h + b.w * b.h - inter)


def skin_region(img: np.ndarray, face: Face) -> np.ndarray:
    """Mask of cheeks and forehead (avoids eyes, brows, mouth, hair)."""
    m = np.zeros(img.shape[:2], np.uint8)
    for (fx, fy, rx, ry) in ((0.30, 0.62, 0.11, 0.09), (0.70, 0.62, 0.11, 0.09), (0.50, 0.17, 0.20, 0.06)):
        cv2.ellipse(m, (int(face.x + fx * face.w), int(face.y + fy * face.h)),
                    (int(rx * face.w), int(ry * face.h)), 0, 0, 360, 255, -1)
    return m


# --------------------------------------------------------------------------- #
# Person cut-out
# --------------------------------------------------------------------------- #
def person_mask(img: np.ndarray, face: Face, head_top_prior: float) -> np.ndarray:
    """Soft alpha (float32 0..1) of the person, by GrabCut seeded from the
    face and the hair/headwear height the person told us about."""
    h, w = img.shape[:2]
    s = 512 / max(h, w) if max(h, w) > 512 else 1.0
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
    sh, sw = small.shape[:2]
    fx, fy, fw, fh = (v * s for v in (face.x, face.y, face.w, face.h))
    top = head_top_prior * s

    mask = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    # Everything plausibly person is "probably background" to start.
    x0, x1 = int(max(0, fx - 1.6 * fw)), int(min(sw, fx + 2.6 * fw))
    y0 = int(max(0, top - 0.35 * fh))
    mask[y0:, x0:x1] = cv2.GC_PR_BGD
    # Hair / headwear band and torso: probably person.
    cv2.ellipse(mask, (int(fx + fw / 2), int(fy + fh * 0.35)),
                (int(fw * 0.62), int(max(fh * 0.5, fy + fh * 0.35 - top))), 0, 0, 360, cv2.GC_PR_FGD, -1)
    neck_y = int(fy + fh * 1.15)
    mask[neck_y:, int(max(0, fx - 0.25 * fw)):int(min(sw, fx + 1.25 * fw))] = cv2.GC_PR_FGD
    shoulders_y = int(fy + fh * 1.6)
    mask[shoulders_y:, int(max(0, fx - 0.9 * fw)):int(min(sw, fx + 1.9 * fw))] = cv2.GC_PR_FGD
    # Neck and chest centre: definitely person, so clothing that looks like
    # the background is not thrown away.
    mask[int(fy + fh * 1.1):, int(fx + 0.3 * fw):int(fx + 0.7 * fw)] = cv2.GC_FGD
    # Face core: definitely person.
    cv2.ellipse(mask, (int(fx + fw / 2), int(fy + fh * 0.55)), (int(fw * 0.36), int(fh * 0.48)),
                0, 0, 360, cv2.GC_FGD, -1)
    # Image corners above the head: definitely background.
    band = max(2, int(sh * 0.03))
    if top - fh * 0.3 > band:
        mask[:band, :] = cv2.GC_BGD

    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:
        core = labels[int(fy + fh / 2), int(fx + fw / 2)]
        if core == 0:
            core = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(labels == core, 255, 0).astype(np.uint8)
    # Fill holes (e.g. a light shirt pattern) by flood-filling from outside.
    flood = fg.copy()
    cv2.floodFill(flood, np.zeros((sh + 2, sw + 2), np.uint8), (0, 0), 255)
    fg = fg | cv2.bitwise_not(flood)

    alpha = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    k = max(3, int(face.w * 0.03) | 1)
    return cv2.GaussianBlur(alpha, (k, k), 0)


def head_top_from_mask(alpha: np.ndarray, face: Face) -> float | None:
    """Topmost person pixel above the face, in the middle third of the face."""
    cols = alpha[:, int(face.x + face.w * 0.33):int(face.x + face.w * 0.67)]
    tops = []
    for c in cols.T:
        ys = np.flatnonzero(c[: face.y + 1] > 0.5)
        if ys.size:
            tops.append(ys[0])
    return float(np.median(tops)) if tops else None


def estimate_head_top(face: Face, profile: dict, alpha: np.ndarray | None) -> tuple[float, str]:
    prior = face.y - head_top_offset(profile) * face.h
    if alpha is not None:
        measured = head_top_from_mask(alpha, face)
        if measured is not None and abs(measured - prior) < 0.30 * face.h:
            return measured, "measured from photo"
    return prior, "estimated from your hair / headwear choices"


# --------------------------------------------------------------------------- #
# Tone-true correction
# --------------------------------------------------------------------------- #
def hex_to_lab(hex_colour: str) -> np.ndarray:
    rgb = np.array([[[int(hex_colour[i:i + 2], 16) for i in (5, 3, 1)]]], np.uint8)  # BGR
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


MONK_LAB = {k: hex_to_lab(v) for k, v in MONK_SKIN_TONES.items()}


def measure_skin(img: np.ndarray, face: Face) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    m = skin_region(img, face) > 0
    px = lab[m]
    # Lit skin, not shaded skin: the MST swatches describe how skin looks in
    # good light, so compare against the brighter part of the cheeks.
    lit = px[px[:, 0] >= np.percentile(px[:, 0], 50)]
    return np.median(lit, axis=0).astype(np.float32)


def nearest_monk(lab: np.ndarray) -> str:
    """Nearest MST swatch, weighting lightness most."""
    wts = np.array([1.0, 0.6, 0.6], np.float32)
    return min(MONK_LAB, key=lambda k: float(np.sum(wts * (MONK_LAB[k] - lab) ** 2)))


def white_balance(img: np.ndarray, face: Face, strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Shades-of-grey white balance estimated from everything EXCEPT the face
    and neck. Estimating from skin would pull warm and deep skin toward grey,
    which is exactly the bias we are avoiding."""
    excl = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(excl, (int(face.cx), int(face.y + face.h * 0.7)), (int(face.w * 0.8), int(face.h * 1.0)),
                0, 0, 360, 255, -1)
    f = img.astype(np.float32)
    lum = f.mean(axis=2)
    use = (excl == 0) & (lum > 20) & (lum < 245)
    if use.sum() < 500:
        return img, np.ones(3, np.float32)
    px = f[use]
    illum = np.power(np.mean(np.power(px, 6), axis=0), 1 / 6)
    gains = np.clip(illum.mean() / illum, 0.85, 1.20)
    gains = 1 + (gains - 1) * strength
    out = np.clip(f * gains, 0, 255).astype(np.uint8)
    return out, gains


def exposure_to_tone(img: np.ndarray, face: Face, declared: str | None,
                     limits=(0.75, 1.35), tolerance: float = 18.0) -> tuple[np.ndarray, float]:
    """Global lightness gamma so the face lands near the person's OWN declared
    skin tone, never a one-size 'correct' brightness. Only L changes, so hue
    and saturation of skin are untouched."""
    if not declared or declared not in MONK_LAB:
        return img, 1.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    current = float(measure_skin(img, face)[0])
    target = float(MONK_LAB[declared][0])
    if abs(current - target) <= tolerance:
        return img, 1.0
    goal = target - tolerance / 2 if current < target else target + tolerance / 2
    goal = float(np.clip(goal, 8, 247))
    g = np.log(goal / 255) / np.log(max(current, 1) / 255)
    g = float(np.clip(g, *limits))
    lut = np.clip(255 * (np.arange(256) / 255) ** g, 0, 255).astype(np.uint8)
    lab[..., 0] = cv2.LUT(lab[..., 0], lut)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), g


def soften_shadows(img: np.ndarray, amount: float = 1.4) -> np.ndarray:
    """Local contrast on lightness only, for portraits (not ID photos)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=amount, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def to_black_and_white(img: np.ndarray, face: Face) -> np.ndarray:
    """Monochrome that keeps detail in deep skin: lightness channel, then a
    gentle lift only if the face would sit in the bottom of the range."""
    l = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    face_l = float(np.median(l[skin_region(img, face) > 0]))
    if face_l < 70:
        g = np.log(70 / 255) / np.log(max(face_l, 1) / 255)
        l = cv2.LUT(l, np.clip(255 * (np.arange(256) / 255) ** g, 0, 255).astype(np.uint8))
    l = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(l, cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------- #
# Backgrounds
# --------------------------------------------------------------------------- #
def hex_to_bgr(hex_colour: str) -> tuple[int, int, int]:
    return tuple(int(hex_colour[i:i + 2], 16) for i in (5, 3, 1))


def composite(img: np.ndarray, alpha: np.ndarray, background: np.ndarray) -> np.ndarray:
    a = alpha[..., None]
    return (img.astype(np.float32) * a + background.astype(np.float32) * (1 - a)).astype(np.uint8)


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def refine_alpha(img: np.ndarray, alpha: np.ndarray, face: Face) -> np.ndarray:
    """Edge-aware matte refinement (guided filter, He et al. 2010). The rough
    cut-out is snapped to real edges in the photo, so coily hair, afros,
    locs, puffs and the folds of a head wrap keep their natural outline
    instead of a blurry halo or a 'helmet' shape."""
    h, w = alpha.shape
    s = 1024 / max(h, w) if max(h, w) > 1024 else 1.0
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = (cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g).astype(np.float32) / 255
    p = cv2.resize(alpha, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA) if s < 1 else alpha
    r = max(2, int(face.w * s * 0.04))
    eps = 1e-3
    mg, mp = _box(g, r), _box(p, r)
    cov = _box(g * p, r) - mg * mp
    var = _box(g * g, r) - mg * mg
    a = cov / (var + eps)
    b = mp - a * mg
    q = _box(a, r) * g + _box(b, r)
    q = np.clip(q, 0, 1)
    if s < 1:
        q = cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
    # Keep the solid interior solid and the far background clean.
    q[alpha > 0.98] = 1.0
    q[alpha < 0.02] = np.minimum(q[alpha < 0.02], 0.0)
    band = (alpha > 0.02) & (alpha < 0.98)
    band = cv2.dilate(band.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = alpha.copy()
    out[band] = q[band]
    return np.clip(out, 0, 1).astype(np.float32)


def decontaminate(img: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Remove the old background's colour from semi-transparent edge pixels
    (e.g. a yellow wall showing through hair), by pulling them toward the
    colour of nearby solid foreground."""
    solid = (alpha > 0.95).astype(np.float32)
    k = (31, 31)
    num = cv2.blur(img.astype(np.float32) * solid[..., None], k)
    den = cv2.blur(solid, k)[..., None]
    local_fg = np.where(den > 1e-3, num / np.maximum(den, 1e-3), img.astype(np.float32))
    edge = ((alpha > 0.02) & (alpha < 0.95))[..., None]
    mix = np.clip((1 - alpha)[..., None] * 0.8, 0, 0.8)
    out = img.astype(np.float32) * (1 - mix) + local_fg * mix
    return np.where(edge, out, img).astype(np.uint8)


def replace_background(img: np.ndarray, alpha: np.ndarray, face: Face, hex_colour: str) -> np.ndarray:
    """Clean plain background with natural edges, for ID photos."""
    refined = refine_alpha(img, alpha, face)
    return composite(decontaminate(img, refined), refined, solid(img.shape, hex_colour))


def solid(shape, hex_colour: str) -> np.ndarray:
    bg = np.empty(shape, np.uint8)
    bg[:] = hex_to_bgr(hex_colour)
    return bg


def studio_gradient(shape, hex_colour: str) -> np.ndarray:
    """Soft radial falloff like a lit studio backdrop."""
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h * 0.35) / h) ** 2)
    shade = np.clip(1.08 - 0.55 * d, 0.6, 1.08)[..., None]
    base = np.array(hex_to_bgr(hex_colour), np.float32)
    return np.clip(base * shade, 0, 255).astype(np.uint8)


def blurred(img: np.ndarray, face: Face) -> np.ndarray:
    k = int(face.w * 0.35) | 1
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (k // 4 | 1, k // 4 | 1), 0)
    return cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- #
# Cropping and layout
# --------------------------------------------------------------------------- #
def crop_to_spec(img: np.ndarray, face: Face, head_top: float, spec: PhotoSpec,
                 pad_hex: str, head_fraction: float | None = None, nudge=(0.0, 0.0)):
    """Scale and place the head so chin-to-crown fills the spec's range.
    Returns (photo, actual_head_fraction, padded)."""
    out_w, out_h = spec.digital_px
    frac = head_fraction or (spec.head_min + spec.head_max) / 2
    head_px = face.chin_y - head_top
    scale = frac * out_h / head_px
    top_margin = 0.35 * (1 - frac) * out_h * (1 + nudge[1])
    tx = out_w / 2 - face.cx * scale + nudge[0] * out_w
    ty = top_margin - head_top * scale
    M = np.float32([[scale, 0, tx], [0, scale, ty]])
    photo = cv2.warpAffine(img, M, (out_w, out_h), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=hex_to_bgr(pad_hex))
    sx0, sy0 = -tx / scale, -ty / scale
    sx1, sy1 = (out_w - tx) / scale, (out_h - ty) / scale
    padded = sx0 < 0 or sy0 < 0 or sx1 > img.shape[1] or sy1 > img.shape[0]
    return photo, frac, padded, scale


def crop_portrait(img: np.ndarray, face: Face, head_top: float, framing: str) -> np.ndarray:
    sizes = {"Headshot (4:5)": ((1080, 1350), 0.42), "Head and shoulders (4:5)": ((1080, 1350), 0.30),
             "Half body (2:3)": ((1080, 1620), 0.20), "Square profile (1:1)": ((1080, 1080), 0.45)}
    (w, h), frac = sizes[framing]
    head_px = face.chin_y - head_top
    scale = frac * h / head_px
    tx = w / 2 - face.cx * scale
    ty = 0.12 * h - head_top * scale
    M = np.float32([[scale, 0, tx], [0, scale, ty]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def print_sheet(photo: np.ndarray, spec: PhotoSpec, dpi: int = 300) -> np.ndarray:
    """4x6 inch sheet of copies with cut guides, for a home or shop printer."""
    sheet_w, sheet_h = 6 * dpi, 4 * dpi
    pw = int(round(spec.width_mm / MM_PER_INCH * dpi))
    ph = int(round(spec.height_mm / MM_PER_INCH * dpi))
    tile = cv2.resize(photo, (pw, ph), interpolation=cv2.INTER_AREA)
    gap = int(0.12 * dpi)
    cols = max(1, (sheet_w - gap) // (pw + gap))
    rows = max(1, (sheet_h - gap) // (ph + gap))
    sheet = np.full((sheet_h, sheet_w, 3), 255, np.uint8)
    ox = (sheet_w - cols * pw - (cols - 1) * gap) // 2
    oy = (sheet_h - rows * ph - (rows - 1) * gap) // 2
    for r in range(rows):
        for c in range(cols):
            x, y = ox + c * (pw + gap), oy + r * (ph + gap)
            sheet[y:y + ph, x:x + pw] = tile
            cv2.rectangle(sheet, (x - 1, y - 1), (x + pw, y + ph), (190, 190, 190), 1)
    cv2.putText(sheet, f"{spec.name} - print at 100% (no scaling), 4x6 in", (gap, sheet_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1, cv2.LINE_AA)
    return sheet


def jpeg_bytes(img: np.ndarray, max_kb: int | None = None, dpi: int = 300) -> bytes:
    from PIL import Image
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    for q in (95, 90, 85, 80, 75, 70, 65, 60):
        buf = io.BytesIO()
        pil.save(buf, "JPEG", quality=q, dpi=(dpi, dpi), subsampling=0 if q >= 90 else 2)
        if max_kb is None or buf.tell() <= max_kb * 1024:
            break
    return buf.getvalue()


def label_ai_image(png_or_jpeg: bytes, prompt: str) -> bytes:
    """Stamp an AI-generated image so it is never mistaken for a camera photo:
    metadata tag plus a small visible corner label."""
    from PIL import Image, ImageDraw, PngImagePlugin
    im = Image.open(io.BytesIO(png_or_jpeg)).convert("RGB")
    d = ImageDraw.Draw(im)
    text = "AI-generated - not for ID"
    d.rectangle([0, im.height - 22, 8 + 7 * len(text), im.height], fill=(0, 0, 0))
    d.text((4, im.height - 18), text, fill=(255, 255, 255))
    info = PngImagePlugin.PngInfo()
    info.add_text("ai_generated", "true")
    info.add_text("prompt", prompt)
    info.add_text("usage", "Not valid for passports, visas or any identity document")
    buf = io.BytesIO()
    im.save(buf, "PNG", pnginfo=info)
    return buf.getvalue()
