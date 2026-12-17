"""
Concept-Spatial Grounding (CSG) - Skin Lesion Analysis prototype
Run:  streamlit run app.py
"""
import os, json, time
import numpy as np
import torch
import torch.nn.functional as F
import streamlit as st
from PIL import Image, ImageFilter
from matplotlib import colormaps

import csg_model as cm

HERE = os.path.dirname(os.path.abspath(__file__))
GAL = os.path.join(HERE, "gallery")
RES = os.path.join(HERE, "results")

st.set_page_config(page_title="CSG Skin Lesion Analysis", page_icon="🔬", layout="wide")

CONCEPT_LABELS = {
    "lesion": "Whole lesion", "border": "Lesion border", "interior": "Lesion interior",
    "irregular_border": "Irregular border", "blue_white_veil": "Blue-white veil",
    "pigment_network": "Pigment network", "globules": "Globules / dots", "streaks": "Streaks",
    "milia_like_cyst": "Milia-like cysts", "regression": "Regression areas",
}
EXAMPLE_QUERIES = [
    "Dermoscopy image showing pigment network",
    "brown lesion with irregular rough edge and hair",
    "lesion with milia like cysts, pink background",
    "dark lesion with globules, ruler present",
    "small light brown lesion with smooth edge",
]


# ============================================================================ cached resources
@st.cache_resource(show_spinner=False)
def get_model(variant, device):
    t = time.time()
    model, ck = cm.load_model(variant, device)
    return model, ck, time.time() - t


@st.cache_resource(show_spinner=False)
def get_gallery():
    idx = torch.load(os.path.join(GAL, "retrieval_index.pt"), map_location="cpu", weights_only=False)
    caps = json.load(open(os.path.join(GAL, "captions.json"), encoding="utf-8"))
    G, T = idx["G"].float(), idx["T"].float()
    return G, T, idx["stems"], caps


def thumb(stem):
    return os.path.join(GAL, "thumbs", f"{stem}.jpg")


def sample_list():
    d = os.path.join(GAL, "samples")
    if not os.path.isdir(d):
        return []
    found = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".jpg"))
    try:   # curated order (clearest examples first)
        order = json.load(open(os.path.join(d, "order.json")))
        return [s for s in order if s in found] + [s for s in found if s not in order]
    except Exception:
        return found


# ============================================================================ drawing helpers
def overlay(img, heat, alpha=0.5, cmap="jet"):
    base = np.asarray(img.convert("RGB"), np.float32) / 255.
    col = colormaps[cmap](np.clip(heat, 0, 1))[..., :3]
    return Image.fromarray((255 * ((1 - alpha) * base + alpha * col)).astype(np.uint8))


def contour(img, mask, color=(0, 255, 0), width=2):
    m = Image.fromarray((mask > 0.5).astype(np.uint8) * 255)
    er = m.filter(ImageFilter.MinFilter(2 * width + 1))
    edge = (np.asarray(m) > 0) & ~(np.asarray(er) > 0)
    out = np.asarray(img.convert("RGB")).copy()
    out[edge] = color
    return Image.fromarray(out)


def dice(a, b):
    a, b = a > 0.5, b > 0.5
    return 2 * (a & b).sum() / (a.sum() + b.sum() + 1e-6)


# ============================================================================ sidebar
st.sidebar.title("⚙️ Settings")

variants = {
    "Full model (offline, 784 MB)": "full",
    "Slim model (4 MB, downloads backbones once)": "slim",
}
present = {k: v for k, v in variants.items() if os.path.exists(cm.MODEL_FILES[v])}
if not present:
    st.error("No model file found in the `models/` folder. Put `csg_v3_final.pt` and/or "
             "`csg_v3_final_slim.pt` there and restart.")
    st.stop()
v_label = st.sidebar.radio("Model", list(present.keys()),
                           help="Both give identical predictions. **Full** contains the DINOv2 and "
                                "Bio_ClinicalBERT backbones, so it needs no internet. **Slim** contains only "
                                "the trained CSG heads and downloads the public backbones (~780 MB) from "
                                "Hugging Face on first use, then works offline from the cache.")
variant = present[v_label]

devs = cm.available_devices()
dev_names = {"cuda": "GPU (CUDA)", "mps": "Apple GPU (MPS)", "cpu": "CPU"}
device = st.sidebar.selectbox("Run on", devs, format_func=lambda d: dev_names[d],
                              help="Only devices available on this computer are listed. "
                                   "CPU works everywhere (≈0.3–1 s per image).")
if "cuda" not in devs:
    st.sidebar.caption("No NVIDIA GPU detected – running on CPU.")

thr = st.sidebar.slider("Lesion threshold", 0.1, 0.9, 0.5, 0.05,
                        help="Probability above which a pixel counts as lesion.")
alpha = st.sidebar.slider("Heat-map opacity", 0.2, 0.8, 0.5, 0.05)

try:
    with st.spinner(f"Loading {variant} model on {dev_names[device]} … (first time can take a minute)"):
        model, ckpt, load_s = get_model(variant, device)
except Exception as e:
    st.error(f"Could not load the **{variant}** model on **{device}**: {e}")
    if variant == "slim":
        st.info("The slim model needs internet the first time to download the backbones from "
                "Hugging Face. Choose the **Full model** to run fully offline.")
    st.stop()
st.sidebar.success(f"Model ready on {dev_names[device]} ({load_s:.1f}s)")
G, T, STEMS, CAPS = get_gallery()

# ============================================================================ header
st.title("🔬 Concept-Spatial Grounding for Dermoscopic Images")
st.caption("DINOv2 + Bio_ClinicalBERT with trained concept-grounding heads · "
           "research prototype – **not a medical diagnostic tool**.")

tab_an, tab_search, tab_res, tab_about = st.tabs(
    ["🩺 Lesion analysis", "🔎 Text → image search", "📊 Model results", "ℹ️ About"])

# ============================================================================ TAB 1: analysis
with tab_an:
    c_src, c_pick = st.columns([1, 2])
    src = c_src.radio("Image source", ["Sample from test set", "Upload my own"], horizontal=False)
    gt_mask, img, name = None, None, None
    if src == "Upload my own":
        up = c_pick.file_uploader("Dermoscopic image (jpg / png)", type=["jpg", "jpeg", "png", "bmp"])
        if up is not None:
            img, name = Image.open(up).convert("RGB"), up.name
    else:
        samples = sample_list()
        stem = c_pick.selectbox("Sample image", samples,
                                format_func=lambda s: f"{s}  –  {', '.join(cm.parse_caption(CAPS.get(s, ''))[0]) or 'no tags'}")
        if stem:
            img, name = Image.open(os.path.join(GAL, "samples", f"{stem}.jpg")).convert("RGB"), stem
            mp = os.path.join(GAL, "samples", f"{stem}_mask.png")
            if os.path.exists(mp):
                a = np.asarray(Image.open(mp).convert("L").resize((224, 224), Image.NEAREST), np.float32)
                gt_mask = (a > 127).astype(np.float32)

    if img is None:
        st.info("Upload an image or choose a sample to start.")
    else:
        x, img224 = cm.preprocess(img)
        t0 = time.time()
        out = model.analyse(x.to(model.device), support_thr=thr)
        Hp, Wp = out["grid"]
        sup = out["support"]
        maps = {"lesion": cm.upsample(sup)}
        for c in ("border", "interior"):
            maps[c] = cm.upsample(model.grounding_map(out["patch"], Hp, Wp, model.concept_embedding(c), sup))
        infer_s = time.time() - t0
        lesion = (maps["lesion"] > thr).astype(np.float32)

        st.subheader("Lesion localisation")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Lesion area", f"{100 * lesion.mean():.1f}% of image")
        m2.metric("Mean lesion confidence", f"{maps['lesion'][lesion > 0].mean():.2f}" if lesion.any() else "–")
        if gt_mask is not None:
            m3.metric("Dice vs ground truth", f"{dice(lesion, gt_mask):.3f}")
        m4.metric("Inference time", f"{infer_s:.2f}s")

        cols = st.columns(5)
        cols[0].image(img224, caption="Input (224×224)", width="stretch")
        cols[1].image(contour(overlay(img224, maps["lesion"], alpha), lesion),
                      caption="Predicted lesion (green = boundary)", width="stretch")
        cols[2].image(overlay(img224, maps["border"] / max(maps["border"].max(), 1e-6), alpha),
                      caption="Border grounding", width="stretch")
        cols[3].image(overlay(img224, maps["interior"], alpha), caption="Interior grounding",
                      width="stretch")
        if gt_mask is not None:
            cols[4].image(contour(contour(img224, gt_mask, (255, 255, 0)), lesion, (0, 255, 0)),
                          caption="Yellow = ground truth, green = predicted", width="stretch")
        else:
            cols[4].image(Image.fromarray((lesion * 255).astype(np.uint8)), caption="Binary lesion mask",
                          width="stretch")

        # ---- concept maps
        st.subheader("Dermoscopic concept grounding")
        st.caption("Where in the lesion each clinical concept is located (patch–text similarity × lesion "
                   "support). Brighter = stronger match. Peak = highest activation in the map.")
        names = [n for n in model.cfg["concept_prompts"] if n not in ("lesion", "border", "interior")]
        cmaps = {n: cm.upsample(model.grounding_map(out["patch"], Hp, Wp, model.concept_embedding(n), sup))
                 for n in names}
        cc = st.columns(len(names))
        for col, n in zip(cc, names):
            hm = cmaps[n]
            col.image(overlay(img224, hm / max(hm.max(), 1e-6), alpha), width="stretch",
                      caption=f"{CONCEPT_LABELS.get(n, n)} · peak {hm.max():.2f}")

        q = st.text_input("Ground your own text query in this image",
                          placeholder="e.g. dark brown irregular area at the edge")
        if q.strip():
            hm = cm.upsample(model.grounding_map(out["patch"], Hp, Wp, model.query_embedding(q.strip()), sup))
            qc = st.columns([1, 1, 3])
            qc[0].image(img224, caption="Input", width="stretch")
            qc[1].image(overlay(img224, hm / max(hm.max(), 1e-6), alpha),
                        caption=f"“{q.strip()}” · peak {hm.max():.2f}", width="stretch")

        # ---- retrieval
        st.subheader("Closest findings and similar cases")
        st.caption("Image → text retrieval against the 1,600 test-set reports, and image → image search "
                   "in the shared embedding space.")
        g = out["global"].float().cpu()
        rc1, rc2 = st.columns([1, 1])
        with rc1:
            st.markdown("**Most similar finding descriptions**")
            sims = (g @ T.t())[0]
            for r, i in enumerate(sims.topk(5).indices.tolist(), 1):
                st.markdown(f"**{r}.** `{sims[i]:.3f}` — {CAPS[STEMS[i]]}")
        with rc2:
            st.markdown("**Most similar test-set images**")
            simi = (g @ G.t())[0]
            if name in STEMS:   # do not return the query image itself
                simi[STEMS.index(name)] = -2
            top = simi.topk(6).indices.tolist()
            ic = st.columns(3)
            for k, i in enumerate(top):
                ic[k % 3].image(thumb(STEMS[i]), caption=f"{STEMS[i]} · {simi[i]:.3f}",
                                width="stretch")

# ============================================================================ TAB 2: search
with tab_search:
    st.subheader("Find dermoscopic images that match a description")
    ex = st.selectbox("Example queries", ["(type your own below)"] + EXAMPLE_QUERIES)
    query = st.text_input("Description", value="" if ex.startswith("(") else ex,
                          placeholder="e.g. lesion with pigment network and rough edge")
    k = st.slider("Number of results", 4, 24, 12, 4)
    if query.strip():
        t0 = time.time()
        te = model.encode_text([query.strip()]).float().cpu()
        s = (te @ G.t())[0]
        top = s.topk(k)
        st.caption(f"Searched {len(STEMS)} test images in {time.time() - t0:.2f}s")
        cols = st.columns(4)
        for j, (sc, i) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
            with cols[j % 4]:
                st.image(thumb(STEMS[i]), width="stretch", caption=f"#{j + 1} · score {sc:.3f}")
                tags = cm.parse_caption(CAPS[STEMS[i]])[0]
                with st.expander(", ".join(tags) if tags else STEMS[i]):
                    st.write(CAPS[STEMS[i]])
    else:
        st.info("Enter a description or pick an example query.")

# ============================================================================ TAB 3: results
with tab_res:
    st.subheader("Test-set performance (1,600 images)")
    met, base = ckpt.get("metrics", {}), ckpt.get("baselines", {})
    a, b, c = st.columns(3)
    a.metric("Text→image R@10", f"{100 * met.get('t2i_R@10', 0):.1f}%",
             f"{100 * (met.get('t2i_R@10', 0) - max([v.get('t2i_R@10', 0) for v in base.values()] or [0])):.1f} pts vs CLIP")
    b.metric("Lesion Dice", f"{met.get('dice_lesion', 0):.3f}")
    c.metric("Interior Dice", f"{met.get('dice_interior', 0):.3f}")

    rows = [("CSG (ours)", met)] + [(n.replace("openai/", "CLIP "), v) for n, v in base.items()]
    keys = ["t2i_R@1", "t2i_R@5", "t2i_R@10", "i2t_R@1", "i2t_R@5", "i2t_R@10"]
    st.markdown("**Retrieval recall (%)**")
    st.table({"Model": [r[0] for r in rows],
              **{kk: [f"{100 * r[1].get(kk, 0):.2f}" for r in rows] for kk in keys}})
    st.markdown("**Grounding Dice**")
    st.table({"Concept": ["Lesion", "Border", "Interior"],
              "Dice": [f"{met.get('dice_' + n, 0):.3f}" for n in ("lesion", "border", "interior")]})

    hist = ckpt.get("history", [])
    if hist:
        st.markdown("**Training curves**")
        h1, h2 = st.columns(2)
        h1.line_chart({k: [h[k] for h in hist] for k in ("global", "support", "ground", "consist")},
                      x_label="epoch", y_label="loss")
        import pandas as pd
        vr = pd.DataFrame([(h["epoch"], h["val_r10"]) for h in hist if h.get("val_r10") is not None],
                          columns=["epoch", "validation R@10"]).set_index("epoch")
        h2.line_chart(vr, x_label="epoch", y_label="validation text→image R@10")

    figs = sorted([f for f in os.listdir(RES) if f.endswith(".png")],
                  key=lambda f: int("".join(ch for ch in f.split("_")[0] if ch.isdigit()) or 0)) \
        if os.path.isdir(RES) else []
    if figs:
        st.markdown("**Figures from the training run**")
        f = st.selectbox("Figure", figs)
        st.image(os.path.join(RES, f), width="stretch")

# ============================================================================ TAB 4: about
with tab_about:
    arch = os.path.join(HERE, "assets", "architecture.png")
    if os.path.exists(arch):
        st.image(arch, caption="Concept-Spatial Grounding system architecture", width="stretch")
    cfg = model.cfg
    st.markdown(f"""
**How it works**

1. **Vision encoder** – DINOv2-base (frozen) turns the 224×224 image into a 16×16 grid of patch features.
2. **Text encoder** – Bio_ClinicalBERT (frozen) embeds finding descriptions and concept prompts.
3. **Trained CSG heads** (~1 M parameters) project both into a shared {cfg['embed_dim']}-d space:
   * a *support head* predicts where the lesion is,
   * patch–concept similarity produces a heat map for any clinical concept or free-text query,
   * lesion-focused global embeddings enable image ↔ text retrieval.

**Training** – {cfg['epochs']} epochs, three phases (contrastive → + lesion support → + concept grounding),
on 4,594 dermoscopic images with masks and structured captions; evaluated on 1,600 test images.

**Model options** – the *full* and *slim* checkpoints give identical results. *Full* is self-contained
(works with no internet). *Slim* downloads the public DINOv2 / Bio_ClinicalBERT weights once.

**Limitations** – border grounding is weak (Dice ≈ 0.11) because the 16×16 patch grid is too coarse for
thin edges; concept maps for rare structures (e.g. streaks) are less reliable. This is a research
prototype and must not be used for clinical decisions.
""")
    st.caption(f"Device: {device} · torch {torch.__version__}")
