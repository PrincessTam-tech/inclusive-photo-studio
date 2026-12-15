"""Official photo specifications.

`verified` records which entries were checked against the official source
and when. Everything else is a best-effort default: the app tells the person
to confirm it with the issuing authority before relying on it.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PhotoSpec:
    name: str
    width_mm: float
    height_mm: float
    digital_px: tuple            # (width, height) for the digital file
    head_min: float              # chin-to-crown as fraction of photo height
    head_max: float
    background: str              # hex colour used for the automatic background
    background_rule: str
    colour_only: bool = True
    soft_background: str | None = None   # lighter-contrast alternative the rules allow
    max_kb: int | None = None
    glasses_allowed: bool = True
    edits_rule: str = "Do not alter your appearance. Cropping and resizing are fine."
    source: str = ""
    verified: str = ""           # e.g. "2026-12-15" when checked against source
    notes: list = field(default_factory=list)


MM_PER_INCH = 25.4

SPECS = {
    "US passport / US visa (2x2 in)": PhotoSpec(
        name="US passport / US visa (2x2 in)",
        width_mm=51, height_mm=51, digital_px=(600, 600),
        head_min=0.50, head_max=0.69,
        background="#ffffff", background_rule="Plain white or off-white", soft_background="#f1f1ef",
        max_kb=240, glasses_allowed=False,
        edits_rule="Must not be digitally enhanced or altered to change your appearance in any way.",
        source="https://travel.state.gov/content/travel/en/us-visas/visa-information-resources/photos.html",
        verified="2026-12-15",
        notes=["Taken in the last 6 months", "No glasses unless medical statement",
               "Religious head covering only if worn daily; hairline must be visible",
               "Digital file: JPEG, 600-1200 px square, max 240 kB, sRGB"],
    ),
    "UK passport (35x45 mm)": PhotoSpec(
        name="UK passport (35x45 mm)",
        width_mm=35, height_mm=45, digital_px=(600, 750),
        head_min=29 / 45, head_max=34 / 45,
        background="#ffffff", background_rule="Plain, light-coloured, in clear contrast to you", soft_background="#e6e6e4",
        edits_rule="Must not be altered by computer software. Online applications crop the photo for you.",
        source="https://www.gov.uk/photos-for-passports/digital-photo-rules",
        verified="2026-12-15 (digital rules); printed head size not re-checked",
        notes=["Digital: at least 600x750 px, 50 kB-10 MB", "Include head, shoulders and upper body"],
    ),
    "Schengen visa / EU ID (35x45 mm)": PhotoSpec(
        name="Schengen visa / EU ID (35x45 mm)",
        width_mm=35, height_mm=45, digital_px=(709, 945),
        head_min=32 / 45, head_max=36 / 45,
        background="#ffffff", background_rule="Plain light grey, light blue or white (varies by country)", soft_background="#e6e6e6",
        notes=["ICAO 9303 head size 32-36 mm", "Check the consulate's own page"],
    ),
    "Canada passport (50x70 mm)": PhotoSpec(
        name="Canada passport (50x70 mm)",
        width_mm=50, height_mm=70, digital_px=(500, 700),
        head_min=31 / 70, head_max=36 / 70,
        background="#ffffff", background_rule="Plain white or light-coloured", soft_background="#eeeeec",
        notes=["Printed photos need the studio stamp: home prints may be refused"],
    ),
    "India passport / visa (2x2 in)": PhotoSpec(
        name="India passport / visa (2x2 in)",
        width_mm=51, height_mm=51, digital_px=(600, 600),
        head_min=0.50, head_max=0.69,
        background="#ffffff", background_rule="Plain white",
    ),
    "Nigeria passport (35x45 mm)": PhotoSpec(
        name="Nigeria passport (35x45 mm)",
        width_mm=35, height_mm=45, digital_px=(700, 900),
        head_min=32 / 45, head_max=36 / 45,
        background="#ffffff", background_rule="Plain white",
        notes=["Ears often required to be visible"],
    ),
    "China visa (33x48 mm)": PhotoSpec(
        name="China visa (33x48 mm)",
        width_mm=33, height_mm=48, digital_px=(354, 472),
        head_min=28 / 48, head_max=33 / 48,
        background="#ffffff", background_rule="Plain white",
    ),
}


def choose_background(spec: PhotoSpec, profile: dict) -> tuple[str, str]:
    """White by default. Switch to the rules' lighter-contrast option when
    white would swallow the outline of light hair or very light skin."""
    from .attributes import LIGHT_HAIR
    light_hair = profile.get("hair_colour", "").startswith(LIGHT_HAIR) and profile.get("headwear", "None") == "None"
    very_light_skin = profile.get("skin_tone", "").startswith(("MST 1 ", "MST 1(", "MST 2"))
    if spec.soft_background and (light_hair or very_light_skin):
        why = "light hair" if light_hair else "very light skin"
        return spec.soft_background, f"off-white, so your {why} stands out (allowed by these rules)"
    return spec.background, "white"
