import streamlit as st
import tempfile
import torch
import math
import py3Dmol
import streamlit.components.v1 as components

from model import MiniGNoME
from cif_to_pyg import cif_to_pyg
from paths import MODEL_PATH


# ================= MODEL =================
@st.cache_resource
def load_model():
    model = MiniGNoME()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


# ================= HELPERS =================
def save_temp_cif(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".cif") as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name


def predict_with_uncertainty(model, cif_path, runs=10):
    data = cif_to_pyg(filename=cif_path, cutoff=3.0)
    energies = []

    with torch.no_grad():
        for _ in range(runs):
            energies.append(model(data).item())

    mean = sum(energies) / len(energies)
    var = sum((e - mean) ** 2 for e in energies) / len(energies)
    std = math.sqrt(var)

    return mean, std


def validate_cif_for_prediction(cif_path):
    try:
        cif_to_pyg(filename=cif_path, cutoff=3.0)
        return None
    except Exception as exc:
        return str(exc)


# ================= 3D RENDERER (STABLE) =================
def render_structure(cif_path, width=460, height=460, show_surface=False):
    with open(cif_path, "r") as f:
        cif_text = f.read()

    view = py3Dmol.view(width=width, height=height)

    # Load CIF directly (CRITICAL)
    view.addModel(cif_text, "cif")

    # Ball-and-stick crystal style
    view.setStyle(
        {"model": 0},
        {
            "sphere": {"scale": 0.28, "colorscheme": "Jmol"},
            "stick": {"radius": 0.12, "colorscheme": "Jmol"},
        },
    )

    if show_surface:
        view.addSurface(
            py3Dmol.VDW,
            {
                "opacity": 0.18,
                "color": "lightblue",
            },
            {"model": 0},
        )

    # Camera control after styling/surfaces for stable framing
    view.zoomTo({"model": 0})
    view.center({"model": 0})

    view.setBackgroundColor("#0f0f0f")
    return view


# ================= UI =================
st.set_page_config(
    page_title="Mini-GNoME",
    page_icon="MG",
    layout="centered"
)

st.title("Mini-GNoME")
st.subheader("GNoME-inspired Crystal Stability Comparator")

st.markdown("""
This application demonstrates a **GNoME-inspired materials AI**.

### Features
- Real `.cif` crystal structure input
- **Stable 3D crystal visualization**
- Ball-and-stick + translucent volume
- Geometry-aware Graph Neural Network
- Relative stability prediction with uncertainty

**Educational / research prototype only**
""")

model = load_model()

# ================= FILE UPLOAD =================
cif_a = st.file_uploader("Upload CIF file A", type=["cif"], key="cif_a")
cif_b = st.file_uploader("Upload CIF file B", type=["cif"], key="cif_b")

if cif_a is not None and cif_b is not None:
    st.success("Both CIF files uploaded successfully!")

    path_a = save_temp_cif(cif_a)
    path_b = save_temp_cif(cif_b)

    err_a = validate_cif_for_prediction(path_a)
    err_b = validate_cif_for_prediction(path_b)

    if err_a:
        st.error(f"Structure A cannot be used for prediction: {err_a}")
    if err_b:
        st.error(f"Structure B cannot be used for prediction: {err_b}")

    # ================= 3D VIEW =================
    st.subheader("3D Crystal Structure Visualization")

    colA, colB = st.columns(2)

    with colA:
        st.markdown("**Structure A**")
        view_a = render_structure(path_a)
        components.html(view_a._make_html(), height=470, width=460)

    with colB:
        st.markdown("**Structure B**")
        view_b = render_structure(path_b)
        components.html(view_b._make_html(), height=470, width=460)

    # ================= PREDICTION =================
    compare_disabled = bool(err_a or err_b)
    if st.button("Compare Stability", disabled=compare_disabled):
        with st.spinner("Running Mini-GNoME with uncertainty estimation..."):
            try:
                mean_a, std_a = predict_with_uncertainty(model, path_a)
                mean_b, std_b = predict_with_uncertainty(model, path_b)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.stop()

        st.subheader("Results")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Structure A Energy", f"{mean_a:.4f}", f"+/- {std_a:.4f}")
        with col2:
            st.metric("Structure B Energy", f"{mean_b:.4f}", f"+/- {std_b:.4f}")

        if mean_a < mean_b:
            st.success("Structure A is predicted to be MORE stable")
        elif mean_b < mean_a:
            st.success("Structure B is predicted to be MORE stable")
        else:
            st.info("Both structures have similar predicted stability")

        st.info("Lower energy -> higher predicted stability")

        st.markdown("""
        ### How to interpret results
        - Energies are **relative**, not absolute
        - Only comparisons between structures are meaningful
        - Uncertainty reflects model sensitivity
        """)

        st.markdown("---")
        st.caption(
            "Mini-GNoME - GNoME-inspired Materials AI - Educational Prototype"
        )

else:
    st.warning("Please upload **two** CIF files to continue.")
