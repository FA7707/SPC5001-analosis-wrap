"""Streamlit app for testing the trained CNN on a fresh set of simulated images.
Generates new images with different seeds from training, loads the saved weights and shows the results.
Run with: python -m streamlit run evaluation.py"""

import streamlit as st
import sys
sys.path.append('../') # so the analosis package can be imported from inside the analosis folder
import CNN
from image_settings import generate
import export
import torch
import os
import json

run = 'Test' # used in the file names so testing files don't overwrite the training ones
st.markdown("<h1 style='text-align: center;'>Testing model</h1>", unsafe_allow_html=True)

st.subheader("Model")
os.makedirs("evaluation", exist_ok=True)
names = [f for f in os.listdir("evaluation") if os.path.exists(f"evaluation/{f}/settings.json")]

if not names:
    st.warning("No models yet, make one first")
    st.stop()
    
choice = st.selectbox("Model", names, label_visibility="collapsed")

with open(f"evaluation/{choice}/settings.json", "r") as file:
    settings = json.load(file)

telescope = settings["Telescope"]
band = settings["Band"]
file_name = choice + "/"
st.divider()

# number of images and seed for each class
# seeds are different from the ones in Training.py so the model is tested on images it hasn't seen
st.subheader("Dataset")
ring_col, arc_col, multiple_col, non_col = st.columns(4)
with ring_col:
    st.markdown("**Ring**")
    ring = st.number_input("Images", key="Ring1", min_value=20, max_value=10000, value=20)
    ring_seed= st.number_input("Seed", key="Ring2", value=50)
    
with arc_col:
    st.markdown("**Arc**")
    arc_lens= st.number_input("Images", key="Arc1", min_value=20, max_value=10000, value=20)
    arc_lens_seed= st.number_input("Seed", key="Arc2", value=60)
    
with multiple_col:
    st.markdown("**Multiple**")
    multiple_lens = st.number_input("Images", key="Multiple1", min_value=20, max_value=10000, value=20)
    multiple_lens_seed = st.number_input("Seed", key="Multiple2", value=70)

with non_col:
    st.markdown("**Non lens**")
    non_lens= st.number_input("Images", key="Non lens1", min_value=20, max_value=10000, value=20)
    non_lens_seed= st.number_input("Seed", key="Non lens2", value=80)

# everything below only runs when the Test button is pressed
if st.button("Test", type="primary", width="stretch"):
    os.makedirs(f"evaluation/{choice}/Testing_results", exist_ok=True)
    # 1. generate the test images for each class
    with st.spinner("Generating Einstein rings"):
        generate('Ring', ring, ring_seed, telescope, run, band)
    with st.spinner("Generating Arc lenses"):
        generate('Arc', arc_lens, arc_lens_seed, telescope, run, band)
    with st.spinner("Generating Multiple lenses"):
        generate('Multiple', multiple_lens, multiple_lens_seed, telescope, run, band)
    with st.spinner("Generating non lenses"):
        generate('Non lens', non_lens, non_lens_seed, telescope, run, band)
    st.success("Testing images generated")
    # 2. save them as .npy files and a labels CSV
    with st.spinner("Exporting images"):
        export.export(run)
    st.success("Images exported")
    # 3. load the images and the trained model
    with st.spinner("Testing images"):
        # use the GPU if there is one (cuda = Nvidia, xpu = Intel, mps = Apple), otherwise the CPU
        device = CNN.hardware()
        X_prescaled, y = CNN.load_files(run)
        noise = CNN.measuring_noise(X_prescaled) # use the noise from training so the test images are scaled the same way
        X = CNN.preprocessing(X_prescaled, noise)
        X_test = torch.tensor(X, dtype=torch.float32).to(device) # move to the same device as the model
        cnn = CNN.build_model(X.shape[1])
        load = torch.load(f"evaluation/{file_name}weights.pt", map_location=(device), weights_only=True,) # weights saved by the last training run
        cnn.load_state_dict(load)
        cnn.to(device)
        cnn.eval() # evaluation mode, the model isn't being trained here

    # 4. confusion matrix on the test images
    matrix_fig, actual, preds = CNN.matrix(X_test, y, cnn, "Testing", file_name + "Testing_results/")
    st.pyplot(matrix_fig)
    
    # accuracy for the whole test set, then precision, recall and F1 for each class (as %)
    accuracy, result = CNN.result_metrics(actual, preds)
    st.subheader("Testing")
    st.markdown(f"Accuracy: {round((accuracy * 100),1)} %")
    st.dataframe(result)

    # grid of example images, one row per class (Ring, Arc, Multiple, Non lens), 10 images each
    fig = CNN.image_examples(X, y)
    st.pyplot(fig)