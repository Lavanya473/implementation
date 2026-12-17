"""
Concept-Spatial Grounding (CSG) model - inference code for the Streamlit prototype.

Architecture (identical to the training notebook):
  * Vision backbone : DINOv2-base (frozen)
  * Text backbone   : Bio_ClinicalBERT (frozen)
  * Trained heads   : vis_proj, txt_proj, patch_proj, support_head, logit/spatial scales

Two ways to load the trained model:
  * "full"  -> models/csg_v3_final.pt      (~784 MB, contains backbones -> 100% offline)
  * "slim"  -> models/csg_v3_final_slim.pt (~4 MB, backbones downloaded once from Hugging Face)
"""
import os, re
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = {
    "full": os.path.join(HERE, "models", "csg_v3_final.pt"),
    "slim": os.path.join(HERE, "models", "csg_v3_final_slim.pt"),
}
VOCAB_FILE = os.path.join(HERE, "assets", "bio_clinicalbert", "vocab.txt")

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# --------------------------------------------------------------------------- backbones
def _dinov2_config():
    from transformers import Dinov2Config
    return Dinov2Config(hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                        mlp_ratio=4, image_size=518, patch_size=14, num_channels=3,
                        layerscale_value=1.0, layer_norm_eps=1e-6, hidden_act="gelu",
                        qkv_bias=True, use_swiglu_ffn=False, drop_path_rate=0.0)


def _bert_config():
    from transformers import BertConfig
    return BertConfig(vocab_size=28996, hidden_size=768, num_hidden_layers=12,
                      num_attention_heads=12, intermediate_size=3072, hidden_act="gelu",
                      max_position_embeddings=512, type_vocab_size=2, layer_norm_eps=1e-12)


def _tokenizer():
    from transformers import BertTokenizer
    # Bio_ClinicalBERT ships no tokenizer_config, so AutoTokenizer used BERT defaults
    # (do_lower_case=True) during training - we reproduce that exactly.
    return BertTokenizer(VOCAB_FILE, do_lower_case=True)


# --------------------------------------------------------------------------- model
class CSGModel(nn.Module):
    def __init__(self, cfg, vision, text):
        super().__init__()
        self.cfg = cfg
        self.vision, self.text = vision, text
        self.tokenizer = _tokenizer()
        D, V, T = cfg["embed_dim"], cfg["vis_dim"], cfg["txt_dim"]

        def proj(d):
            return nn.Sequential(nn.Linear(d, D), nn.LayerNorm(D), nn.GELU(),
                                 nn.Dropout(0.1), nn.Linear(D, D), nn.LayerNorm(D))
        self.vis_proj, self.txt_proj = proj(V), proj(T)
        self.patch_proj = nn.Linear(V, D)
        self.logit_scale = nn.Parameter(torch.tensor(0.0))
        self.spatial_scale = nn.Parameter(torch.tensor(4.0))
        self.support_head = nn.Sequential(nn.Conv2d(D, D // 2, 3, padding=1), nn.GroupNorm(8, D // 2),
                                          nn.GELU(), nn.Conv2d(D // 2, 1, 1))
        self._ccache, self._emean = {}, None

    @property
    def device(self):
        return self.patch_proj.weight.device

    # ---- text
    @torch.no_grad()
    def encode_text_raw(self, texts):
        tok = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=self.cfg["max_text_len"], return_tensors="pt").to(self.device)
        h = self.text(**tok).last_hidden_state
        m = tok["attention_mask"].unsqueeze(-1)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    @torch.no_grad()
    def encode_text(self, texts):
        return F.normalize(self.txt_proj(self.encode_text_raw(texts)), dim=-1)

    @torch.no_grad()
    def concept_mean(self):
        if self._emean is None:
            E = self.encode_text(list(self.cfg["concept_prompts"].values()))
            self._emean = E.mean(0, keepdim=True)
        return self._emean

    @torch.no_grad()
    def query_embedding(self, text):
        """Centered concept embedding for any free-text query (used for grounding maps)."""
        e = self.encode_text([text])
        if self.cfg.get("use_centering", True):
            e = F.normalize(e - self.concept_mean(), dim=-1)
        return e

    @torch.no_grad()
    def concept_embedding(self, name):
        if name not in self._ccache:
            self._ccache[name] = self.query_embedding(self.cfg["concept_prompts"][name])
        return self._ccache[name]

    # ---- image
    @torch.no_grad()
    def _backbone(self, x):
        hs = self.vision(pixel_values=x).last_hidden_state
        return hs[:, 0], hs[:, 1:]

    def _global(self, cls_t, patch_t, mask_grid=None):
        B = cls_t.shape[0]
        if mask_grid is not None:
            mg = mask_grid.reshape(B, -1).unsqueeze(-1)
            pooled = (patch_t * mg).sum(1) / mg.sum(1).clamp(min=1)
        else:
            pooled = patch_t.mean(1)
        return F.normalize(self.vis_proj(cls_t + pooled), dim=-1)

    @torch.no_grad()
    def analyse(self, x, lesion_mask=None, support_thr=0.5):
        """x: (B,3,224,224) normalised. Returns global embedding, patch tokens and lesion support.
        If no ground-truth lesion mask is given, the model's own predicted lesion (support map)
        is used for lesion-focused pooling, mirroring training where the GT mask was used."""
        B = x.shape[0]
        g = self.cfg["img_size"] // self.cfg["patch_size"]
        cls_t, patch_t = self._backbone(x)
        P = self.patch_proj(patch_t)
        support = torch.sigmoid(self.support_head(P.transpose(1, 2).reshape(B, -1, g, g)))
        if lesion_mask is not None:
            mg = F.interpolate(lesion_mask, size=(g, g), mode="nearest")
        else:
            mg = (support > support_thr).float()
            empty = mg.flatten(1).sum(1) == 0          # nothing detected -> use whole image
            mg[empty] = 1.0
        return {"global": self._global(cls_t, patch_t, mg), "patch": P, "grid": (g, g),
                "support": support}

    @torch.no_grad()
    def grounding_map(self, P, Hp, Wp, concept_emb, support_prob=None):
        Pc = (P - P.mean(1, keepdim=True)) if self.cfg.get("use_centering", True) else P
        sim = F.normalize(Pc, dim=-1) @ concept_emb.squeeze(0)
        m = torch.sigmoid(sim * self.spatial_scale.clamp(1.0, 20.0)).view(-1, 1, Hp, Wp)
        if support_prob is not None:
            m = m * support_prob
        return m


# --------------------------------------------------------------------------- loading
def available_devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.insert(0, "cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devs.insert(0, "mps")
    return devs


# DINOv2 attention layers are named differently across transformers releases
# (newer: q_proj/k_proj/v_proj/o_proj, older: attention.query/key/value + output.dense).
_ATTN_NAMES = [("attention.q_proj.", "attention.attention.query."),
               ("attention.k_proj.", "attention.attention.key."),
               ("attention.v_proj.", "attention.attention.value."),
               ("attention.o_proj.", "attention.output.dense.")]


def _adapt_keys(sd, model_keys):
    """Rename checkpoint keys so they match the installed transformers version."""
    out = {}
    for k, v in sd.items():
        if k not in model_keys:
            for new, old in _ATTN_NAMES:
                for a, b in ((new, old), (old, new)):
                    if a in k and k.replace(a, b) in model_keys:
                        k = k.replace(a, b); break
                else:
                    continue
                break
        out[k] = v
    return out


def load_model(variant="full", device="cpu"):
    path = MODEL_FILES[variant]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg, sd = ck["cfg"], ck["model_state"]

    if variant == "full":
        from transformers import Dinov2Model, BertModel
        vision, text = Dinov2Model(_dinov2_config()), BertModel(_bert_config())
    else:   # slim: frozen backbones are the public pretrained weights -> fetch from Hugging Face once
        from transformers import AutoModel
        vision = AutoModel.from_pretrained(cfg["vision_model"])
        text = AutoModel.from_pretrained(cfg["text_model"])
        sd = {**{f"vision.{k}": v for k, v in vision.state_dict().items()},
              **{f"text.{k}": v for k, v in text.state_dict().items()}, **sd}

    model = CSGModel(cfg, vision, text)
    sd = _adapt_keys(sd, set(model.state_dict().keys()))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]
    if missing:
        import transformers
        raise RuntimeError(f"Checkpoint is missing weights {missing[:3]} ... (transformers "
                           f"{transformers.__version__}). Run: pip install -r requirements.txt")
    model.eval().to(device)
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    return model, ck


# --------------------------------------------------------------------------- helpers
def preprocess(img: Image.Image, size=224):
    img = img.convert("RGB").resize((size, size))
    x = torch.from_numpy(np.asarray(img, np.float32) / 255.).permute(2, 0, 1)
    return ((x - MEAN) / STD).unsqueeze(0), img


def upsample(m, size=224):
    return F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()


# caption -> structured sentence (same as training notebook)
FIELD_RE = re.compile(r"^[A-Za-z][A-Za-z ()%]*:\s")
TAG_RE = re.compile(r"^[a-z][a-z_]*_[a-z_]*$")
CONCEPT_KEYS = {"streaks", "globules", "dots", "pigment_network", "milia_like_cyst"}


def _is_absent(v):
    vl = v.lower().strip().rstrip(".")
    return vl in ("no", "none", "absent", "without") or vl.startswith(("no ", "none", "not ", "absent", "without"))


def parse_caption(cap):
    cap = cap.replace("，", ", ")
    tags, fields, cur = [], [], None
    for fr in [x.strip() for x in cap.split(",")]:
        if TAG_RE.match(fr):
            tags.append(fr); continue
        if FIELD_RE.match(fr):
            if cur is not None: fields.append(cur)
            cur = fr
        else:
            cur = fr if cur is None else cur + ", " + fr
    if cur is not None: fields.append(cur)
    attrs = {}
    for fld in fields:
        k, _, v = fld.partition(":"); k = k.strip().lower(); v = v.strip(); attrs[k] = v
        if k in CONCEPT_KEYS and not _is_absent(v): tags.append(k)
    return tags, attrs


def to_sentence(cap):
    tags, attrs = parse_caption(cap)
    if not (tags or attrs):
        return cap
    t = ", ".join(t.replace("_", " ") for t in tags) if tags else "no specific structures"
    return f"Dermoscopy image showing {t}. " + "; ".join(f"{k}: {v}" for k, v in attrs.items()) + "."
