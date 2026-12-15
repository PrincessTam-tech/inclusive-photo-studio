"""Appearance categories shown as dropdowns in the app.

Every option is chosen by the person, never inferred from nationality or
ethnicity. The values drive real processing decisions:

* skin tone   -> exposure target, so dark skin is not over-brightened and
                 light skin is not blown out
* hair type,
  length,
  style,
  headwear    -> how far the top of the head sits above the face, which
                 official specs measure "including hair"
* hair colour -> background contrast warnings (e.g. white hair on white)
* glasses     -> compliance warnings
* the rest    -> descriptive text for occasion portraits
"""

# Monk Skin Tone (MST) scale, 10 points (Google / Dr Ellis Monk, CC-BY 4.0).
MONK_SKIN_TONES = {
    "MST 1 (lightest)": "#f6ede4",
    "MST 2": "#f3e7db",
    "MST 3": "#f7ead0",
    "MST 4": "#eadaba",
    "MST 5": "#d7bd96",
    "MST 6": "#a07e56",
    "MST 7": "#825c43",
    "MST 8": "#604134",
    "MST 9": "#3a312a",
    "MST 10 (deepest)": "#292420",
}

UNDERTONES = ["Not sure", "Cool (pink/red)", "Neutral", "Warm (golden/yellow)", "Olive"]

HAIR_TYPES = [
    "1A - straight, fine", "1B - straight, medium", "1C - straight, coarse",
    "2A - loose waves", "2B - defined waves", "2C - strong waves",
    "3A - loose curls", "3B - springy curls", "3C - tight corkscrew curls",
    "4A - soft coils", "4B - z-pattern coils", "4C - tightly coiled",
    "No hair / bald", "Not sure",
]

HAIR_LENGTHS = [
    "Shaved / buzz", "TWA (teeny weeny afro)", "Short (ear length)", "Chin length",
    "Shoulder length", "Mid-back", "Waist length or longer",
]

HAIR_STYLES = [
    "Worn out / loose", "Afro (picked out)", "Afro puff / high puff", "Bun or top knot",
    "Ponytail", "Box braids", "Cornrows", "Locs", "Twists", "Bantu knots",
    "Silk press / straightened", "Wig", "Slicked back", "Other",
]

HAIR_COLOURS = [
    "Jet black", "Soft black", "Dark brown", "Medium brown", "Light brown",
    "Dark blonde", "Golden blonde", "Platinum / ash blonde", "Strawberry blonde",
    "Auburn", "Copper / ginger", "Red", "Salt and pepper", "Grey", "Silver / white",
    "Dyed - bright colour", "Ombre / highlights",
]

EYE_COLOURS = ["Dark brown", "Brown", "Hazel", "Amber", "Green", "Grey", "Blue", "Mixed / heterochromia"]

FACIAL_HAIR = ["None", "Stubble", "Moustache", "Goatee", "Short beard", "Full beard", "Long beard"]

HEADWEAR = [
    "None", "Hijab", "Turban / dastar", "Kippah / yarmulke", "Headwrap / gele",
    "Tichel / snood", "Kufi / taqiyah", "Medical head covering",
]

GLASSES = ["None", "Prescription glasses (clear)", "Medical exception (have a statement)"]

DISTINCT_FEATURES = [
    "Freckles", "Vitiligo", "Birthmark", "Albinism", "Scars", "Tattoos visible",
    "Facial piercings", "Hearing aid", "Moles",
]

AGE_GROUPS = ["Baby (0-1)", "Child (2-12)", "Teen (13-17)", "Adult (18-39)", "Adult (40-64)", "Senior (65+)"]

CLOTHING = ["Dark top", "Mid-tone top", "Light top", "White top", "Patterned top", "Traditional attire"]


def _hair_rise(hair_type: str, length: str, style: str) -> float:
    """Height of hair above the skull top, as a fraction of face-box height."""
    if hair_type.startswith("No hair") or length.startswith("Shaved"):
        return 0.0
    flat_styles = ("Cornrows", "Slicked back", "Silk press", "Box braids", "Locs", "Twists", "Ponytail")
    if style.startswith(flat_styles):
        return 0.05
    if style.startswith(("Afro puff", "Bun", "Bantu")):
        return 0.30
    family = hair_type[:1]
    long_order = HAIR_LENGTHS.index(length) if length in HAIR_LENGTHS else 2
    if family in ("1", "2"):
        return 0.03 + 0.01 * long_order
    if family == "3":
        return 0.08 + 0.05 * long_order
    if family == "4":
        base = 0.10 + 0.08 * long_order
        if style.startswith("Afro"):
            base += 0.10
        return min(base, 0.70)
    return 0.10


HEADWEAR_RISE = {
    "None": None, "Hijab": 0.12, "Turban / dastar": 0.35, "Kippah / yarmulke": 0.04,
    "Headwrap / gele": 0.45, "Tichel / snood": 0.18, "Kufi / taqiyah": 0.10,
    "Medical head covering": 0.08,
}


def head_top_offset(profile: dict) -> float:
    """Distance from the face-box top to the top of the head/hair/covering,
    in face-box heights. 0.22 is the skull above a Haar face box."""
    skull = 0.22
    covering = HEADWEAR_RISE.get(profile.get("headwear", "None"))
    if covering is not None:
        return skull + covering
    return skull + _hair_rise(profile.get("hair_type", "Not sure"),
                              profile.get("hair_length", "Short (ear length)"),
                              profile.get("hair_style", "Worn out / loose"))


LIGHT_HAIR = ("Platinum", "Silver", "Grey", "Golden blonde", "Strawberry", "Dark blonde", "Salt")


def describe(profile: dict) -> str:
    """Plain-language description used for occasion-portrait prompts."""
    parts = [
        f"{profile['age_group'].split(' (')[0].lower()} person",
        f"skin tone {profile['skin_tone'].split(' (')[0]} on the Monk scale",
    ]
    if profile.get("undertone", "Not sure") != "Not sure":
        parts.append(f"{profile['undertone'].split(' (')[0].lower()} undertone")
    if profile.get("headwear", "None") != "None":
        parts.append(f"wearing a {profile['headwear'].lower()}")
    elif not profile["hair_type"].startswith("No hair"):
        parts.append(
            f"{profile['hair_colour'].lower()} {profile['hair_type'].split(' - ')[0]} hair "
            f"({profile['hair_type'].split(' - ')[-1]}), {profile['hair_length'].lower()}, "
            f"styled {profile['hair_style'].lower()}"
        )
    else:
        parts.append("bald")
    parts.append(f"{profile['eye_colour'].lower()} eyes")
    if profile.get("facial_hair", "None") != "None":
        parts.append(profile["facial_hair"].lower())
    if profile.get("glasses", "None") != "None":
        parts.append("wearing clear glasses")
    if profile.get("features"):
        parts.append("visible " + ", ".join(f.lower() for f in profile["features"]))
    return ", ".join(parts)
