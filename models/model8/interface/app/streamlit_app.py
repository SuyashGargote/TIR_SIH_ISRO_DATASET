import os
import sys
import torch
import streamlit as st
from PIL import Image
import numpy as np
import torchvision.transforms as T
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mean_squared_error

# ✅ Add model path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../model")))
from model_with_plots import FusionSRNet  # Ensure this file exists and matches your architecture

# ------------------------------------------------------------
# ⚙️ STREAMLIT CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="FusionSRNet Thermal Super-Resolution 🔥",
    page_icon="🛰️",
    layout="wide"
)

st.title("🛰️ FusionSRNet: Physics-Aware Thermal Super-Resolution")
st.markdown("""
Upload **RGB + Thermal Band10 + Band11** images to enhance resolution.
Optionally, upload **High-Resolution Ground Truth (HR)** for comparison.
""")

# ------------------------------------------------------------
# 🧩 MODEL LOADING
# ------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def load_model():
    model = FusionSRNet(base=64, n_res=4).to(device)
    ckpt_path = r"D:\SIH\final model\models\model8\interface\model\training_outputs\checkpoints\best_model.pth"
    
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        st.success("✅ Model checkpoint loaded successfully!")
    else:
        st.warning("⚠️ No checkpoint found — running with random weights.")
    model.eval()
    return model

model = load_model()

# ------------------------------------------------------------
# 📂 FILE UPLOAD SECTION
# ------------------------------------------------------------
st.header("📸 Upload Input Images")

col1, col2, col3, col4 = st.columns(4)
with col1:
    rgb_file = st.file_uploader("Upload Optical RGB Image", type=["png", "jpg"])
with col2:
    thermal_b10 = st.file_uploader("Upload LR Thermal Band 10", type=["tif", "png", "jpg"])
with col3:
    thermal_b11 = st.file_uploader("Upload LR zThermal Band 11", type=["tif", "png", "jpg"])
with col4:
    hr_file = st.file_uploader("Upload High-Resolution Ground Truth (Optional)", type=["png", "jpg", "tif"])

# ------------------------------------------------------------
# 🔄 PROCESSING
# ------------------------------------------------------------
if rgb_file and thermal_b10 and thermal_b11:
    st.subheader("🧠 Running Inference...")
    with st.spinner("Model processing inputs..."):

        # Load and preprocess
        rgb = Image.open(rgb_file).convert("RGB")
        b10 = Image.open(thermal_b10).convert("L")
        b11 = Image.open(thermal_b11).convert("L")

        transform_rgb = T.Compose([T.Resize((512, 512)), T.ToTensor()])
        transform_th = T.Compose([T.Resize((128, 128)), T.ToTensor()])

        rgb_t = transform_rgb(rgb).unsqueeze(0).to(device)
        b10_t = transform_th(b10).unsqueeze(0)
        b11_t = transform_th(b11).unsqueeze(0)
        thermal_t = torch.cat([b10_t, b11_t], dim=1).to(device)

        # Run model
        with torch.no_grad():
            sr, lr_up, att = model(rgb_t, thermal_t)

        # Convert outputs
        sr_img = sr[0, 0].cpu().numpy()
        lr_up_img = lr_up[0, 0].cpu().numpy()

        sr_img = (sr_img - sr_img.min()) / (sr_img.max() - sr_img.min() + 1e-8)
        lr_up_img = (lr_up_img - lr_up_img.min()) / (lr_up_img.max() - lr_up_img.min() + 1e-8)

        # Optional HR load
        if hr_file:
            hr = Image.open(hr_file).convert("L")
            transform_hr = T.Compose([T.Resize((512, 512)), T.ToTensor()])
            hr_t = transform_hr(hr)[0].numpy()
            hr_t = (hr_t - hr_t.min()) / (hr_t.max() - hr_t.min() + 1e-8)

# ------------------------------------------------------------
# 🖼️ DISPLAY RESULTS
# ------------------------------------------------------------
    st.subheader("📊 Output Visualization")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(rgb, caption="Optical RGB Input", use_container_width=True)
    with col2:
        st.image(lr_up_img, caption="Upsampled Thermal (Baseline)", use_container_width=True, clamp=True)
    with col3:
        st.image(sr_img, caption="Super-Resolved Thermal Output", use_container_width=True, clamp=True)

    # Optional HR comparison
    if hr_file:
        st.subheader("📈 Quantitative Evaluation vs Ground Truth")
        psnr_val = psnr(hr_t, sr_img, data_range=1)
        ssim_val = ssim(hr_t, sr_img, data_range=1)
        rmse_val = np.sqrt(mean_squared_error(hr_t, sr_img))

        st.write(f"**PSNR:** {psnr_val:.3f}")
        st.write(f"**SSIM:** {ssim_val:.4f}")
        st.write(f"**RMSE:** {rmse_val:.5f}")

        # Side-by-side comparison
        col1, col2 = st.columns(2)
        with col1:
            st.image(hr_t, caption="Ground Truth (High-Resolution Thermal)", use_container_width=True, clamp=True)
        with col2:
            st.image(sr_img, caption="Predicted Super-Resolved Output", use_container_width=True, clamp=True)

        # Heatmap comparison
        st.subheader("🌡️ Thermal Heatmap Comparison")
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        axs[0].imshow(hr_t, cmap="inferno")
        axs[0].set_title("Ground Truth")
        axs[1].imshow(sr_img, cmap="inferno")
        axs[1].set_title("Predicted SR")
        diff = np.abs(hr_t - sr_img)
        axs[2].imshow(diff, cmap="plasma")
        axs[2].set_title("Error Map")
        for ax in axs:
            ax.axis("off")
        st.pyplot(fig)

else:
    st.info("⬆️ Upload RGB, Band10, Band11 images to begin inference.")

# ------------------------------------------------------------
# 📘 FOOTER
# ------------------------------------------------------------
st.markdown("---")
st.markdown("""
**Developed for Smart India Hackathon (SIH)**  
Built using **PyTorch**, **Streamlit**, and **ISRO Dataset**  
**Model:** FusionSRNet (Physics-aware Dual-Branch AI)  
**Team:** [CyberStriders] 🚀
""")
