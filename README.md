# At-home photo studio (prototype v0.3)

Passport and visa photos you can take at home the night before an appointment, plus real-looking portraits for other occasions. It is built so the result is as good for a person with 4C hair and MST 10 skin as for a person with platinum hair and MST 1 skin.

## Run it

On a Mac: install Python 3.11 or newer from python.org, unzip this folder, open Terminal inside it, then run:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

It opens in your browser.

## Privacy: nothing is stored

- Photos, results, sign-in codes, API keys and contact details exist only in the person's browser session, in memory. Nothing is written to disk, a database or a shared cache.
- Everything is wiped when the person clicks **Finish and wipe my data**, after 15 minutes without activity, or when the tab is closed.
- Sign-in codes are kept only as a salted hash and expire after 10 minutes, with 5 tries.
- After a photo is sent on WhatsApp, its uploaded copy is deleted from Meta's servers.
- Email: choose an SMTP provider that doesn't keep a "Sent" copy (for example a transactional service such as Amazon SES, Postmark or Brevo). Gmail keeps one in your Sent folder.

## Sign-in and delivery

People sign in in one of three ways, and their photos are sent the same way:

| Sign-in | Photos go to | You need |
|---|---|---|
| Email code | Their email, as attachments | An SMTP account (`SMTP_*` settings) |
| Google | Their Google email | A Google OAuth client (`[auth]` settings) plus SMTP |
| WhatsApp code | Their WhatsApp | Meta WhatsApp Cloud API (`WHATSAPP_*` settings) and two approved message templates |

Any channel you don't set up is hidden. If none is set up, the app offers download-only. See `.streamlit/secrets.toml.example`.

**WhatsApp templates to create in Meta WhatsApp Manager:**
1. `photo_login_code`, category Authentication, with a copy-code button.
2. `photo_ready`, category Utility, with an **image header** and a body such as "Here is the photo you made with Photo Studio. We don't keep a copy."

Meta charges per message, and authentication and utility messages are cheap in most countries. Check Meta's current rates for your users' countries.

## Put it online (Streamlit Community Cloud, free)

1. Push this folder to a private GitHub repo.
2. Go to share.streamlit.io, sign in with GitHub, then click **Create app** and pick the repo, branch `main` and file `app.py`.
3. Under **Advanced settings > Secrets**, paste your filled-in `secrets.toml.example`.
4. Deploy. You get a link like `https://your-app.streamlit.app` that works on any phone.

Community Cloud suits a pilot. For a paid business, move to your own hosting later. The code stays the same.

## What it does

**Sidebar, "About you".** You choose these yourself. Nothing is assumed from nationality or ethnicity.
- Skin tone on the 10-point Monk scale, plus undertone
- Hair type (1A to 4C), length (shaved, TWA, up to waist), style (afro, puff, locs, braids, cornrows, silk press and more) and colour (any colour, for anyone)
- Head covering (hijab, turban, gele, kippah and more), eyes, facial hair, glasses, distinctive features, age group and clothing

These choices change what the app does:

| Choice | What it changes |
|---|---|
| Skin tone | Exposure is matched to *your* tone, so deep skin isn't brightened to a "standard" level and light skin isn't blown out. Only lightness changes, never hue. A warning appears if the light is making you look several shades off. |
| Hair type, length, style, head covering | Where the top of your head is. Official sizes count hair, so a big afro or a gele needs a different crop from cornrows. |
| Hair colour | Warns when light hair would disappear into a white background. |
| Glasses | Fails the US check, which bans glasses unless you have a medical statement. |

**Passport / visa tab.** Upload or take a selfie. The app finds your face (it also searches a contrast-boosted copy so faces in dim light are found), removes colour casts using the background only (never your skin), crops to the document's size, **automatically replaces the background with plain white** (or the off-white the rules allow when white would swallow light hair or very light skin), with edge refinement so coily hair, afros, locs and head wraps keep their natural outline, and runs checks: one face, head size, sharpness, exposure, even lighting, true skin tone, plain background, glasses, head covering, and what was edited. You can download the digital file (US files are kept under 240 kB) and a 4x6 print sheet.

**Occasion portrait tab.**
- *Studio edit of my real photo:* headshot, head and shoulders, half body or square, on grey, white, beige, charcoal, navy, sage, blush or a blurred version of your own background, in colour or black and white. These are real photos, so they look real.
- *AI restyle:* a new outfit or setting that stays photorealistic, keeping the same face, skin tone and hair texture. Your colour-corrected selfie is sent to Google Nano Banana 3 (recommended), Nano Banana 2.1 or OpenAI GPT Image 2.6, with a prompt built from your choices. Each result goes through a **skin-tone guard**: if the model made you more than about one shade lighter or darker, the result is hidden. Results that pass get a visible "AI-generated, not for ID" label and a metadata tag. Google also adds its invisible SynthID watermark.

**How to take the photo tab.** Lighting tips for every skin tone and hair type.

## Documents included

| Document | Checked against the official page |
|---|---|
| US passport / visa 2x2 in | Yes, travel.state.gov, 15 Dec 2026 |
| UK passport 35x45 mm | Digital rules yes (gov.uk, 15 Dec 2026), printed head size no |
| Schengen / EU, Canada, India, Nigeria, China | No, these are common defaults. Confirm before printing. |

Specs are in `photo_engine/specs.py`. To add a country, add one entry there.

## Important rules

- ID photos must be real photos of you. The app never generates or changes your face for ID use.
- The US says photos "must not be digitally enhanced or altered to change your appearance". The UK says "not altered by computer software". Cropping and a plain background are normal, but the safest photo is taken against a plain light wall, so nothing needs replacing.
- The embassy or passport office always makes the final decision.

## Known limits (v0.1)

- Face finding uses OpenCV's classic detector. It works for straight-on faces but is weaker on tilted faces. A modern detector is the next upgrade.
- The person cut-out uses GrabCut, which is fine on plain walls and rougher on busy backgrounds and very fine hair edges.
- So far it has been tested on one public sample portrait, including simulated dim and warm-bulb light. **It still needs testing on real photos across all 10 Monk tones and all hair types**, with volunteers who consent or a properly licensed, diverse face dataset.

## Connecting an AI image model (for photorealistic restyles)

You pay the provider directly, per image. The app asks for the key in the Occasion tab, keeps it only for that session, and never saves it.

**Google Nano Banana 3 (recommended, about US$0.05 per 2K image)**
1. Go to Google AI Studio (aistudio.google.com) and click **Get API key**.
2. Turn on billing for that project, because Nano Banana 3 has no free tier.
3. Paste the key into the app, or run `export GEMINI_API_KEY=...` before `streamlit run app.py`.

**OpenAI GPT Image 2.6 (about US$0.20 per high-quality image)**
1. Create a key at platform.openai.com under API keys. OpenAI may ask you to verify your organisation before you can use image models.
2. Paste it into the app, or run `export OPENAI_API_KEY=...`.

If a provider renames a model, set `PHOTO_AI_MODEL` to the new ID. No code change is needed.

## Tests

```bash
pip install pytest scikit-image
pytest -q
```
