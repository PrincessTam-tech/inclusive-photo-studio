"""Inclusive at-home photo studio.

Run:  streamlit run app.py
Nothing is stored: photos, results and contact details live only in the
browser session's memory and are wiped when the person finishes, after 15
idle minutes, or when the tab closes. See photo_engine/session.py.
"""
import cv2
import numpy as np
import streamlit as st

from photo_engine import attributes as A
from photo_engine import engine as E
from photo_engine import portraits as P
from photo_engine import session as S
from photo_engine.checks import run_checks
from photo_engine.specs import SPECS, choose_background

st.set_page_config(page_title="At-home photo studio", page_icon="📷", layout="wide")


# ----------------------------------------------------------------- profile --
def profile_sidebar() -> dict:
    sb = st.sidebar
    sb.header("About you")
    sb.caption("Choose what matches you. Nothing is assumed from nationality or ethnicity. "
               "These choices tune framing, exposure and checks.")
    tone = sb.selectbox("Skin tone (Monk scale)", list(A.MONK_SKIN_TONES), index=4, key=S.key("Skin tone (Monk scale)"))
    sb.markdown(
        "".join(f"<span title='{k}' style='display:inline-block;width:9%;height:18px;background:{v};"
                f"border:{'3px solid #e4572e' if k == tone else '1px solid #ccc'}'></span>"
                for k, v in A.MONK_SKIN_TONES.items()), unsafe_allow_html=True)
    p = {
        "skin_tone": tone,
        "undertone": sb.selectbox("Undertone", A.UNDERTONES, key=S.key("Undertone")),
        "age_group": sb.selectbox("Age group", A.AGE_GROUPS, index=3, key=S.key("Age group")),
    }
    sb.subheader("Hair")
    p["headwear"] = sb.selectbox("Head covering", A.HEADWEAR, key=S.key("Head covering"))
    p["hair_type"] = sb.selectbox("Hair type", A.HAIR_TYPES, index=13, key=S.key("Hair type"))
    p["hair_length"] = sb.selectbox("Hair length", A.HAIR_LENGTHS, index=2, key=S.key("Hair length"))
    p["hair_style"] = sb.selectbox("Hair style today", A.HAIR_STYLES, key=S.key("Hair style today"))
    p["hair_colour"] = sb.selectbox("Hair colour", A.HAIR_COLOURS, index=1, key=S.key("Hair colour"))
    sb.subheader("Face")
    p["eye_colour"] = sb.selectbox("Eye colour", A.EYE_COLOURS, key=S.key("Eye colour"))
    p["facial_hair"] = sb.selectbox("Facial hair", A.FACIAL_HAIR, key=S.key("Facial hair"))
    p["glasses"] = sb.selectbox("Glasses", A.GLASSES, key=S.key("Glasses"))
    p["features"] = sb.multiselect("Distinctive features (kept as they are)", A.DISTINCT_FEATURES, key=S.key("Distinctive features (kept as they are)"))
    p["clothing"] = sb.selectbox("What you're wearing", A.CLOTHING, key=S.key("What you're wearing"))
    return p


# ------------------------------------------------------------------- input --
def get_photo(key: str):
    src = st.radio("Photo source", ["Upload a photo", "Use camera"], horizontal=True, key=S.key(f"src_{key}"))
    f = st.file_uploader("Photo (JPG/PNG)", type=["jpg", "jpeg", "png"], key=S.key(f"up_{key}")) \
        if src == "Upload a photo" else st.camera_input("Take a selfie", key=S.key(f"cam_{key}"))
    if not f:
        return None
    data = np.frombuffer(f.getvalue(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return _fix_orientation(f.getvalue(), img)


def _fix_orientation(raw: bytes, img):
    """Respect phone EXIF rotation."""
    try:
        import io
        from PIL import Image, ImageOps
        pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return img


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌"}


def cached_mask(img_bytes: bytes, shape, face_tuple, prior):
    """Per-person memo (never shared between people, wiped with the session)."""
    import hashlib
    k = hashlib.sha1(img_bytes + repr((shape, face_tuple, round(prior, 1))).encode()).hexdigest()
    memo = S.recall("mask")
    if memo and memo[0] == k:
        return memo[1]
    img = np.frombuffer(img_bytes, np.uint8).reshape(shape)
    alpha = E.person_mask(img, E.Face(*face_tuple), prior)
    S.remember("mask", (k, alpha))
    return alpha


def find_face(img):
    faces = E.detect_faces(img)
    if not faces:
        st.error("No face found. Face the camera straight on, with your whole face in soft, even light, "
                 "and try again.")
        st.stop()
    return faces, faces[0]


# --------------------------------------------------------------------- ID ---
def id_tab(profile):
    st.subheader("Passport and visa photos")
    st.info("ID photos must be real photos of you. This tool only frames and lightly corrects your own photo. "
            "It never generates or changes your face.")
    spec = SPECS[st.selectbox("Document", list(SPECS), key=S.key("Document"))]
    with st.expander("Official rules for this document", expanded=False):
        st.write(f"**Background:** {spec.background_rule}")
        st.write(f"**Editing:** {spec.edits_rule}")
        for n in spec.notes:
            st.write(f"- {n}")
        if spec.source:
            st.write(f"[Official source]({spec.source})")
        if not spec.verified:
            st.warning("Not yet checked against the official page. Confirm before you print.")

    img = get_photo("id")
    if img is None:
        st.caption("Tip: stand about 1 m in front of a plain light wall, face a window, phone at eye level, "
                   "use the self-timer.")
        return
    faces, face = find_face(img)

    c1, c2 = st.columns(2)
    with c1:
        bg_hex, bg_why = choose_background(spec, profile)
        auto_bg = st.checkbox("Automatic plain background", value=True, key=S.key("auto_bg"),
                              help="Replaces whatever is behind you with a clean background that meets the "
                                   "rules. Untick only if you shot against a plain light wall.")
        if auto_bg:
            st.caption(f"Background: {bg_why}.")
        correct_tone = st.checkbox("Match exposure to my chosen skin tone", value=True,
                                   help="Brightens or darkens the whole photo slightly so your face reads as "
                                        "the tone you chose, not lighter or darker. Hue is never changed.", key=S.key("Match exposure to my chosen skin tone"))
        auto_wb = st.checkbox("Remove colour cast from room lighting", value=True,
                              help="Measured from the background only, never from your skin.", key=S.key("Remove colour cast from room lighting"))
    with c2:
        st.caption("Fine-tune if the framing is off")
        hair_adj = st.slider("Top of head / hair", -0.3, 0.3, 0.0, 0.02,
                             help="Raise if hair or head covering is cut off", key=S.key("Top of head / hair"))
        size_adj = st.slider("Head size", spec.head_min, spec.head_max, (spec.head_min + spec.head_max) / 2, 0.01, key=S.key("Head size"))
        x_adj = st.slider("Left / right", -0.1, 0.1, 0.0, 0.01, key=S.key("Left / right"))

    work, edits, gamma = img, [], 1.0
    if auto_wb:
        work, gains = E.white_balance(work, face, 0.8)
        if np.abs(gains - 1).max() > 0.03:
            edits.append("colour cast removed")
    if correct_tone:
        work, gamma = E.exposure_to_tone(work, face, profile["skin_tone"], limits=(0.85, 1.2))
        if gamma != 1.0:
            edits.append(f"exposure adjusted (gamma {gamma:.2f})")

    prior = face.y - A.head_top_offset(profile) * face.h
    alpha = cached_mask(work.tobytes(), work.shape, (face.x, face.y, face.w, face.h), prior)
    head_top, how = E.estimate_head_top(face, profile, alpha)
    head_top -= hair_adj * face.h

    replaced = auto_bg
    if replaced:
        work = E.replace_background(work, alpha, face, bg_hex)
        edits.append("background replaced")
    photo, frac, padded, scale = E.crop_to_spec(work, face, head_top, spec, bg_hex if replaced else spec.background, size_adj, (x_adj, 0))

    checks = run_checks(original=img, faces=faces, face=face, spec=spec, profile=profile, photo=photo,
                        head_fraction=frac, padded=padded, scale=scale, edits=edits,
                        background_replaced=replaced, gamma=gamma)

    a, b, c = st.columns([1, 1, 1.2])
    a.image(rgb(img), caption="Your photo", use_container_width=True)
    b.image(rgb(photo), caption=f"{spec.name} - top of head {how}", use_container_width=True)
    with c:
        st.markdown("**Checks**")
        for status, title, detail in checks:
            st.markdown(f"{ICON[status]} **{title}** - {detail}")
        fails = sum(s == "fail" for s, *_ in checks)
        (st.error if fails else st.success)(
            f"{fails} problem(s) to fix before using this photo." if fails else
            "Ready to download. The embassy or passport office makes the final decision.")

    digital = E.jpeg_bytes(photo, spec.max_kb)
    sheet = E.jpeg_bytes(E.print_sheet(photo, spec))
    d1, d2 = st.columns(2)
    d1.download_button("Download digital photo (JPEG)", digital, file_name="id_photo.jpg", mime="image/jpeg")
    d2.download_button("Download 4x6 print sheet", sheet, file_name="id_print_sheet_4x6.jpg", mime="image/jpeg")
    S.delivery_panel([("id_photo.jpg", digital, "image/jpeg"), ("id_print_sheet_4x6.jpg", sheet, "image/jpeg")],
                     f"{spec.name} photo", "id")
    st.caption("Print the sheet at 100% scale on glossy or matte photo paper at any pharmacy kiosk or at home.")


# --------------------------------------------------------------- portrait ---
def portrait_tab(profile):
    st.subheader("Photos for other occasions")
    route = st.radio("How", ["Studio edit of my real photo", "AI restyle (new outfit or setting)"], horizontal=True, key=S.key("How"))
    img = get_photo("portrait")
    if img is None:
        return
    faces, face = find_face(img)

    if route.startswith("Studio"):
        c1, c2, c3 = st.columns(3)
        framing = c1.selectbox("Framing", ["Headshot (4:5)", "Head and shoulders (4:5)", "Half body (2:3)",
                                           "Square profile (1:1)"], key=S.key("Framing"))
        backdrop = c2.selectbox("Backdrop", list(P.STUDIO_BACKDROPS), key=S.key("Backdrop"))
        style = c3.selectbox("Finish", ["Colour", "Black and white"], key=S.key("Finish"))
        lift = st.slider("Soften shadows", 0.0, 3.0, 1.2, 0.1,
                         help="Brings out detail in shadows without changing your skin colour.", key=S.key("Soften shadows"))

        work, _ = E.white_balance(img, face, 0.8)
        work, _ = E.exposure_to_tone(work, face, profile["skin_tone"], limits=(0.6, 1.5))
        if lift > 0:
            work = E.soften_shadows(work, lift)
        prior = face.y - A.head_top_offset(profile) * face.h
        alpha = cached_mask(work.tobytes(), work.shape, (face.x, face.y, face.w, face.h), prior)
        head_top, _ = E.estimate_head_top(face, profile, alpha)
        hexc = P.STUDIO_BACKDROPS[backdrop]
        bg = E.blurred(work, face) if hexc is None else E.studio_gradient(work.shape, hexc)
        work = E.composite(work, alpha, bg)
        if style == "Black and white":
            work = E.to_black_and_white(work, face)
        out = E.crop_portrait(work, face, head_top, framing)
        a, b = st.columns(2)
        a.image(rgb(img), caption="Original", use_container_width=True)
        b.image(rgb(out), caption=f"{framing}, {backdrop.lower()}, {style.lower()}", use_container_width=True)
        data = E.jpeg_bytes(out)
        st.download_button("Download portrait", data, file_name="portrait.jpg", mime="image/jpeg")
        S.delivery_panel([("portrait.jpg", data, "image/jpeg")], "portrait", "studio")
    else:
        st.warning("AI-restyled photos are labelled \"AI-generated - not for ID\" and must never be used for "
                   "passports, visas or any identity document.")
        occasion = st.selectbox("Occasion", list(P.OCCASIONS), key=S.key("Occasion"))
        extra = st.text_input("Anything else (outfit colour, setting)", "", key=S.key("Anything else (outfit colour, setting)"))
        prompt, negative = P.build_prompt(profile, occasion, extra)
        st.text_area("Prompt sent to the image model", prompt, height=140)
        st.caption(f"Avoid: {negative}")
        c1, c2, c3 = st.columns(3)
        provider = c1.selectbox("Image model", list(P.PROVIDERS), key=S.key("Image model"))
        aspect = c2.selectbox("Shape", ["4:5", "2:3", "1:1"], key=S.key("Shape"))
        variants = c3.slider("Options to generate", 1, 4, 2, key=S.key("Options to generate"))
        cfg = P.PROVIDERS[provider]
        key = st.text_input(f"{cfg['key_env']} (kept only for this session)", type="password",
                            key=S.key("api_key"),
                            help="Or set it as an environment variable or app secret.")
        st.caption(f"Cost: {cfg['cost']}, paid by your own account with the provider.")
        if not P.generator_available(provider, key):
            st.info(f"Add your {cfg['key_env']} to generate. See the README for how to get one.")
        elif st.button("Generate", type="primary"):
            # Send a colour-corrected copy so the model sees your true tone.
            ref, _ = E.white_balance(img, face, 0.8)
            with st.spinner("Creating your photos. This takes 10 to 40 seconds..."):
                try:
                    results = P.generate(prompt, E.jpeg_bytes(ref), provider, key or None, aspect, variants)
                except Exception as e:  # provider errors are shown, never hidden
                    st.error(f"The image model returned an error: {e}")
                    return
            kept = []
            for raw in results:
                gen = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                status, msg = P.tone_guard(img, gen)
                kept.append((status, msg, None if status == "fail" else E.label_ai_image(raw, prompt)))
            S.remember("ai_results", kept)

        results = S.recall("ai_results") or []
        if results:
            cols = st.columns(len(results))
            for i, (col, (status, msg, labelled)) in enumerate(zip(cols, results)):
                col.markdown(f"{ICON[status]} {msg}")
                if labelled is None:
                    continue
                col.image(labelled, use_container_width=True)
                col.download_button("Download", labelled, file_name=f"ai_portrait_{i + 1}.png",
                                    mime="image/png", key=S.key(f"dl_ai_{i}"))
            files = [(f"ai_portrait_{i + 1}.png", lab, "image/png") for i, (_, _, lab) in enumerate(results) if lab]
            if files:
                S.delivery_panel(files, "AI portraits (not for ID use)", "ai")


def guide_tab():
    st.subheader("Taking a great photo at home, for every skin tone")
    st.markdown("""
- **Light:** face a window in daylight. Turn off coloured or overhead bulbs that tint skin. No flash.
- **Deeper skin tones:** add front light (a white sheet or paper below your chin bounces light up). Avoid a
  bright window *behind* you, which makes the camera darken your face.
- **Lighter skin tones / light hair:** avoid direct sun, which blows out skin and hair edges. Use light grey
  rather than pure white behind you where the rules allow.
- **Background:** plain light wall or door, you about 1 m in front of it so no shadow falls on it.
- **Camera:** at eye level, about 1.2 m away, back camera if someone can help, 2x zoom if available.
  Use the self-timer and hold still.
- **Hair:** for afros, puffs and voluminous styles, leave space above your head. Your whole hair must be
  in the frame.
- **Expression:** neutral, mouth closed, both eyes open, looking at the lens.
""")


def main():
    S.start()
    st.title("📷 At-home photo studio")
    st.caption("Official-size ID photos and real-looking portraits, tuned for every skin tone, hair type and "
               "head covering. Nothing is stored: your photos are wiped when you finish.")
    contact = S.sign_in_gate()
    profile = profile_sidebar()
    if contact:
        where = contact["address"] if contact["channel"] == "email" else "+" + contact["address"]
        st.sidebar.caption(f"Signed in: {where}")
    if st.sidebar.button("Finish and wipe my data"):
        S.wipe()
    t1, t2, t3 = st.tabs(["Passport / visa photo", "Occasion portrait", "How to take the photo"])
    with t1:
        id_tab(profile)
    with t2:
        portrait_tab(profile)
    with t3:
        guide_tab()


if __name__ == "__main__":
    main()
