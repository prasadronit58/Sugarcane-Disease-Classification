import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import pickle
from PIL import Image
from torchvision import transforms
import timm
from pytorch_tabnet.tab_model import TabNetClassifier
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 1. SYSTEM CONFIGURATION & LOCAL PATHS
# ==========================================
st.set_page_config(page_title="Sugarcane Expert System", layout="wide")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ['BacterialBlights', 'Healthy', 'Mosaic', 'RedRot', 'Rust', 'Yellow']

# Fully mapped indices for all specific disease gates
IDX_BLIGHT = 0
IDX_HEALTHY = 1
IDX_MOSAIC = 2
IDX_REDROT = 3
IDX_RUST = 4
IDX_YELLOW = 5

# WINDOWS PATHS (Using raw strings to prevent slash errors)
BASE_DIR = r"H:\sugercane"

# Ensure the weights filename exactly matches what you downloaded
CNN_MODEL_PATH = rf"{BASE_DIR}\best_model.pth"
TABNET_MODEL_PATH = rf"{BASE_DIR}\tabnet_sugarcane_model_PRETRAINED.zip" 
ENCODERS_PATH = rf"{BASE_DIR}\tabnet_label_encoders.pkl"

# ==========================================
# 2. CACHED MODEL LOADING
# ==========================================
@st.cache_resource
def load_models():
    cnn = timm.create_model('efficientnet_b1', pretrained=False)
    cnn.classifier = nn.Linear(cnn.classifier.in_features, len(CLASSES))
    cnn.load_state_dict(torch.load(CNN_MODEL_PATH, map_location=DEVICE))
    cnn.to(DEVICE)
    cnn.eval()

    tabnet = TabNetClassifier()
    tabnet.load_model(TABNET_MODEL_PATH)

    with open(ENCODERS_PATH, 'rb') as f:
        encoders = pickle.load(f)
        
    return cnn, tabnet, encoders

cnn_model, tabnet_model, label_encoders = load_models()

# ==========================================
# 3. PREPROCESSING & SANITIZATION
# ==========================================
def process_image(uploaded_image):
    img = Image.open(uploaded_image).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((240, 240)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) 
    ])
    return transform(img).unsqueeze(0).to(DEVICE)

def process_tabular(user_dict):
    # --- PHYSICAL REALITY ENFORCEMENT ---
    # If the cane wasn't split, they can't know the internal state.
    if user_dict.get('does_split_cane_smell_sour') == 'Unknown':
        user_dict['is_internal_tissue_red_with_white_bands'] = 'Unknown'
        user_dict['is_cane_hollow_or_weightless'] = 'Unknown'
        
    ordered_keys = label_encoders.keys()
    ordered_dict = {key: user_dict.get(key, 'Unknown') for key in ordered_keys}
    df = pd.DataFrame([ordered_dict])
    
    for col in df.columns:
        le = label_encoders[col]
        if df[col][0] not in le.classes_:
            df[col] = 'Unknown'
        df[col] = le.transform(df[col].astype(str))
    return df.values

# ==========================================
# 4. THE DYNAMIC FUSION ALGORITHM
# ==========================================
def execute_dynamic_fusion(image_file, user_answers):
    img_tensor = process_image(image_file)
    with torch.no_grad():
        cnn_out = cnn_model(img_tensor)
        cnn_probs = torch.softmax(cnn_out, dim=1).cpu().numpy()[0]
        
    tab_tensor = process_tabular(user_answers)
    tab_probs = tabnet_model.predict_proba(tab_tensor)[0]
    
    # Baselines shifted to respect Optimized TabNet (84.04% acc)
    w_cnn, w_tab = 0.80, 0.20 
    logic_flag = "Standard Weighted Average Applied."
    
    cnn_top_class = np.argmax(cnn_probs)
    tab_top_class = np.argmax(tab_probs)
    cnn_max_conf = cnn_probs[cnn_top_class]
    
    unknown_count = sum(1 for v in user_answers.values() if v == 'Unknown')

    # --- DYNAMIC DECISION GATES ---
    
    # Gate 0: The "Double Blind" Trap (CRITICAL EDGE CASE)
    if unknown_count >= 10 and cnn_max_conf < 0.35:
        w_cnn, w_tab = 0.50, 0.50
        logic_flag = "CRITICAL WARNING: Image is poor quality AND questionnaire is empty. Diagnosis is highly unreliable."

    # Gate 1: The "Lazy Farmer" (Missing Data Override)
    elif unknown_count >= 10:
        w_cnn, w_tab = 0.95, 0.05
        logic_flag = "High missing data detected. Shifted focus entirely to visual analysis."

    # Gate 2: The "Bad Photo" (Blurry Data Override)
    elif cnn_max_conf < 0.35:
        w_cnn, w_tab = 0.20, 0.80
        logic_flag = "Low visual confidence detected (potential blur/noise). Shifted focus to agronomic questionnaire."

    # Gate 3: Biological Veto (Yellow Leaf vs Red Rot Overlap)
    elif cnn_top_class in [IDX_YELLOW, IDX_REDROT] and cnn_probs[IDX_REDROT] > 0.20:
        if user_answers.get('does_split_cane_smell_sour') == 'Yes' or user_answers.get('is_internal_tissue_red_with_white_bands') == 'Yes':
            tab_probs[IDX_REDROT] *= 2.0 
            w_cnn, w_tab = 0.30, 0.70
            logic_flag = "CNN color-bias detected. TabNet confirmed internal Red Rot symptoms. Veto executed."

    # Gate 4: Biological Verification (Healthy vs Mosaic Stunting)
    elif tab_top_class == IDX_MOSAIC and user_answers.get('is_plant_severely_stunted') == 'Yes':
        if cnn_probs[IDX_MOSAIC] < 0.30 and cnn_top_class == IDX_HEALTHY:
            tab_probs[IDX_MOSAIC] = 0.0 
            w_cnn, w_tab = 0.90, 0.10
            logic_flag = "TabNet Stunting False-Alarm prevented. CNN verified no viral textures present. Prioritized Healthy."

    # Gate 5: Drought False-Alarm Prevention (Healthy vs Stress Mimics)
    elif tab_top_class in [IDX_MOSAIC, IDX_RUST] and user_answers.get('is_soil_currently_dry_or_cracked') == 'Yes':
        if cnn_top_class == IDX_HEALTHY and cnn_probs[IDX_HEALTHY] > 0.60:
            tab_probs[tab_top_class] *= 0.5 
            w_cnn, w_tab = 0.90, 0.10
            logic_flag = "Environmental stress mimic detected. TabNet penalized for dry-soil confusion. Prioritized CNN Healthy."

    # Gate 6: Bacterial Blight Weather & Structure Catalyst
    elif cnn_top_class == IDX_BLIGHT or tab_top_class == IDX_BLIGHT:
        is_blight_weather = (user_answers.get('has_it_rained_heavily_recently') == 'Yes' and user_answers.get('is_there_sticky_ooze_morning') == 'Yes')
        has_split_veins = (user_answers.get('do_leaves_split_along_veins') == 'Yes')
        if is_blight_weather or has_split_veins:
            tab_probs[IDX_BLIGHT] *= 1.5 
            w_cnn, w_tab = 0.40, 0.60
            logic_flag = "Strong biological catalyst (Weather/Split Veins) detected. Amplified TabNet Blight probability."

    # Gate 7: Mosaic Age-Stunting Catalyst
    elif cnn_top_class == IDX_MOSAIC or tab_top_class == IDX_MOSAIC:
        if user_answers.get('is_plant_severely_stunted') == 'Yes' and user_answers.get('is_plant_under_4_months') == 'Yes':
            tab_probs[IDX_MOSAIC] *= 1.5
            w_cnn, w_tab = 0.40, 0.60
            logic_flag = "Strong biological catalyst (Early Stunting) detected. Amplified TabNet Mosaic probability."

    # Gate 8: Rust Location/Texture Catalyst
    elif cnn_top_class == IDX_RUST or tab_top_class == IDX_RUST:
        if user_answers.get('are_symptoms_on_older_leaves') == 'Yes' and user_answers.get('does_leaf_leave_powdery_residue') == 'Yes':
            tab_probs[IDX_RUST] *= 1.5
            w_cnn, w_tab = 0.40, 0.60
            logic_flag = "Strong biological catalyst (Powdery Older Leaves) detected. Amplified TabNet Rust probability."

    # Gate 9: Yellow Leaf Structural Catalyst
    elif cnn_top_class == IDX_YELLOW or tab_top_class == IDX_YELLOW:
        if user_answers.get('is_yellowing_on_midrib') == 'Yes' and user_answers.get('are_top_leaves_bunched') == 'Yes':
            tab_probs[IDX_YELLOW] *= 1.5
            w_cnn, w_tab = 0.40, 0.60
            logic_flag = "Strong biological catalyst (Yellow Midrib + Bunched Top) detected. Amplified TabNet Yellow probability."

    # Gate 10: Perfect Health Verification (Absence of Evidence)
    elif cnn_top_class != IDX_HEALTHY and tab_top_class == IDX_HEALTHY:
        no_count = sum(1 for v in user_answers.values() if v == 'No')
        if no_count >= 10: 
            tab_probs[IDX_HEALTHY] *= 2.0
            w_cnn, w_tab = 0.20, 0.80
            logic_flag = "Farmer explicitly ruled out physical symptoms. TabNet verified healthy state. Overrode CNN visual noise."

    # Final Math
    tab_probs = tab_probs / np.sum(tab_probs) 
    fused_probs = (cnn_probs * w_cnn) + (tab_probs * w_tab)
    
    final_class_idx = np.argmax(fused_probs)
    
    return {
        "diagnosis": CLASSES[final_class_idx],
        "confidence": fused_probs[final_class_idx] * 100,
        "ai_reasoning": logic_flag,
        "raw_cnn_conf": cnn_max_conf * 100,
        "raw_cnn_class": CLASSES[cnn_top_class],
        "raw_tab_conf": tab_probs[tab_top_class] * 100,
        "raw_tab_class": CLASSES[tab_top_class],
        "w_cnn": w_cnn,
        "w_tab": w_tab
    }

# ==========================================
# 5. STREAMLIT USER INTERFACE
# ==========================================
st.title("🌾 Multi-Modal Sugarcane Diagnostic Expert System")
st.markdown("Upload a leaf image and complete the agronomic questionnaire to receive an AI-fused diagnosis.")

col1, col2 = st.columns([1, 1.2])

with col1:
    st.header("1. Visual Data")
    uploaded_file = st.file_uploader("Upload Sugarcane Leaf Image", type=['jpg', 'jpeg', 'png'])
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

with col2:
    st.header("2. Agronomic Questionnaire")
    
    questions = list(label_encoders.keys())
    user_inputs = {}
    
    q_col1, q_col2 = st.columns(2)
    for i, q in enumerate(questions):
        clean_label = q.replace('_', ' ').title()
        if i % 2 == 0:
            user_inputs[q] = q_col1.selectbox(clean_label, options=["Unknown", "Yes", "No"], key=q)
        else:
            user_inputs[q] = q_col2.selectbox(clean_label, options=["Unknown", "Yes", "No"], key=q)

st.markdown("---")

# ==========================================
# 6. EXECUTION & RESULTS DISPLAY
# ==========================================
if st.button("🔍 Run Multi-Modal Diagnosis", use_container_width=True):
    if uploaded_file is None:
        st.error("Please upload an image first.")
    else:
        with st.spinner("Executing Dynamic Fusion Algorithm..."):
            res = execute_dynamic_fusion(uploaded_file, user_inputs)
            
            st.success("Diagnosis Complete!")
            
            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.metric(label="Final Fused Diagnosis", value=res['diagnosis'])
            with res_col2:
                st.metric(label="Confidence Score", value=f"{res['confidence']:.2f}%")
                
            st.info(f"**Expert System Logic Applied:** {res['ai_reasoning']}")
            
            with st.expander("View Raw Model Metrics (Under the Hood)"):
                st.write(f"**CNN Prediction:** {res['raw_cnn_class']} ({res['raw_cnn_conf']:.2f}%)")
                st.write(f"**TabNet Prediction:** {res['raw_tab_class']} ({res['raw_tab_conf']:.2f}%)")
                st.write(f"**Final Applied Weights:** CNN ({res['w_cnn']}), TabNet ({res['w_tab']})")