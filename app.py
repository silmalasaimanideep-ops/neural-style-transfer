# app.py - Fast mode (parameters removed) - Dark UI retained
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
from io import BytesIO
import time

st.set_page_config(page_title="Neural Style Transfer (Fast)", layout="centered")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Dark CSS (keeps your theme) ===
st.markdown("""
<style>
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
        background-color: #0b1220 !important;
        color: #e6eef6 !important;
    }
    .stApp { background-color: #0b1220 !important; }
    section[data-testid="stSidebar"] { background-color: #071020 !important; }
    .stButton > button {
        background-color: #6ee7b7 !important;
        color: #0b1220 !important;
        border-radius: 0.5rem;
        border: none;
        font-weight: 500;
        transition: all 0.2s;
    }
    .stButton > button:hover { background-color: #5fd1a3 !important; transform: translateY(-1px); }
    .stProgress > div > div > div { background-color: #6ee7b7 !important; }
    .stImage > img { border-radius: 0.5rem; box-shadow: 0 4px 12px rgba(0,0,0,0.5); }
    h1,h2,h3,h4,h5,h6 { color: #e6eef6 !important; }
    .stMarkdown { color: #e6eef6 !important; }
</style>
""", unsafe_allow_html=True)

# -----------------------
# FAST CONFIG (no user parameters)
# -----------------------
MAX_SIZE = 256          # smaller = faster (try 256 or 320)
STEPS = 100             # fewer iterations = faster
STYLE_WEIGHT = 1e6
CONTENT_WEIGHT = 1.0

# -----------------------
# Utilities
# -----------------------
def load_image(pil_image, max_size=MAX_SIZE, shape=None):
    if max(pil_image.size) > max_size:
        pil_image = pil_image.copy()
        pil_image.thumbnail((max_size, max_size), Image.LANCZOS)
    if shape is not None:
        pil_image = pil_image.resize(shape, Image.LANCZOS)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(pil_image).unsqueeze(0).to(device)

def im_convert(tensor):
    tensor = tensor.clone().detach().cpu().squeeze(0)
    unloader = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )
    tensor = unloader(tensor)
    tensor = torch.clamp(tensor, 0, 1)
    return transforms.ToPILImage()(tensor)

def gram_matrix(tensor):
    b, ch, h, w = tensor.size()
    features = tensor.view(b * ch, h * w)
    G = torch.mm(features, features.t())
    return G.div(b * ch * h * w)

# -----------------------
# VGG feature extractor (unchanged)
# -----------------------
class VGGFeatures(nn.Module):
    def __init__(self, content_layers=None, style_layers=None):
        super().__init__()
        vgg = models.vgg19(pretrained=True).features.to(device).eval()
        self.vgg = vgg
        self.content_layers = content_layers or ['21']
        self.style_layers = style_layers or ['0','5','10','19','28']

    def forward(self, x):
        content_feats = {}
        style_feats = {}
        for idx, layer in enumerate(self.vgg):
            x = layer(x)
            key = str(idx)
            if key in self.content_layers:
                content_feats[key] = x
            if key in self.style_layers:
                style_feats[key] = x
        return content_feats, style_feats

# -----------------------
# FAST style transfer loop (Adam, fixed steps)
# -----------------------
def run_style_transfer_fast(content_img, style_img,
                            num_steps=STEPS,
                            style_weight=STYLE_WEIGHT,
                            content_weight=CONTENT_WEIGHT,
                            progress_cb=None):
    # Resize style to content size
    _, _, h, w = content_img.size()
    style_img_resized = transforms.Resize((h, w))(style_img.squeeze(0)).unsqueeze(0).to(device)

    model = VGGFeatures().to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    content_feats, _ = model(content_img)
    _, style_feats = model(style_img_resized)
    style_grams = {k: gram_matrix(style_feats[k]) for k in style_feats}

    # optimize pixels of input image (start from content image)
    input_img = content_img.clone().detach().requires_grad_(True).to(device)
    optimizer = optim.Adam([input_img], lr=0.02)  # relatively large lr for faster changes
    mse = nn.MSELoss()

    for step in range(1, num_steps+1):
        optimizer.zero_grad()
        in_content_feats, in_style_feats = model(input_img)

        # content loss
        c_loss = 0.0
        for k in content_feats:
            c_loss += mse(in_content_feats[k], content_feats[k])

        # style loss
        s_loss = 0.0
        for k in style_grams:
            G = gram_matrix(in_style_feats[k])
            A = style_grams[k]
            s_loss += mse(G, A)

        loss = content_weight * c_loss + style_weight * s_loss
        loss.backward()
        optimizer.step()

        if progress_cb and (step % max(1, num_steps // 50) == 0 or step==1 or step==num_steps):
            try:
                progress_cb(step, num_steps, float(loss.item()))
            except Exception:
                pass

    with torch.no_grad():
        input_img.clamp_(0, 1)
    return input_img.detach()

# -----------------------
# UI - stripped parameters
# -----------------------
st.title("🖼️ Neural Style Transfer — Fast Mode")
st.markdown("Uploads only — parameters hidden for speed. (Smaller images & fewer steps = faster generation.)")

col1, col2 = st.columns(2, gap="medium")
with col1:
    st.markdown("### 📸 Content Image")
    content_file = st.file_uploader("Choose content image", type=["png","jpg","jpeg"], help="Main subject/structure")
with col2:
    st.markdown("### 🎨 Style Image")
    style_file = st.file_uploader("Choose style image", type=["png","jpg","jpeg"], help="Artistic style")

st.markdown("**Note:** This mode uses fixed fast settings: max image side = 256 px, steps = 100.")

if content_file and style_file:
    content_pil = Image.open(content_file).convert('RGB')
    style_pil = Image.open(style_file).convert('RGB')

    st.subheader("Preview")
    p1, p2 = st.columns(2)
    p1.image(content_pil, caption="Content", use_column_width=True)
    p2.image(style_pil, caption="Style", use_column_width=True)

    col_a, col_b = st.columns([3,1])
    with col_a:
        run_btn = st.button("🎨 Generate (Fast)")
    with col_b:
        if st.button("🔄 Reset"):
            st.experimental_rerun()

    if run_btn:
        st.info(f"Using device: **{device}** — generating on small size for speed")
        prog = st.progress(0)
        status = st.empty()

        c_tensor = load_image(content_pil, max_size=MAX_SIZE)
        s_tensor = load_image(style_pil, max_size=MAX_SIZE, shape=(content_pil.size[1], content_pil.size[0]))

        def cb(step, total, loss):
            prog.progress(step/total)
            status.text(f"Step {step}/{total} — loss {loss:.2f}")

        start = time.time()
        with st.spinner("Generating... this should be faster now"):
            out_tensor = run_style_transfer_fast(c_tensor, s_tensor, num_steps=STEPS,
                                                 style_weight=STYLE_WEIGHT, content_weight=CONTENT_WEIGHT,
                                                 progress_cb=cb)
        elapsed = time.time() - start

        out_img = im_convert(out_tensor)
        st.success(f"Done in {elapsed:.1f}s")
        st.image(out_img, caption="Result", use_column_width=True)

        buf = BytesIO()
        out_img.save(buf, format="PNG")
        buf.seek(0)
        st.download_button("💾 Download PNG", buf.getvalue(), "stylized_fast.png", "image/png")
else:
    st.info("Upload both images to start (fast mode).")

# -----------------------
# Tips for further speed
# -----------------------
st.markdown("---")
st.markdown("""
**Speed tips**
- Use smaller photos (max side <= 256 px) for quick previews.
- Use a GPU (CUDA) — will be much faster.
- For near-instant results, I can add a pretrained *feed-forward* style transfer model (very fast at inference).  
If you'd like that, tell me and I’ll add it.
""")
