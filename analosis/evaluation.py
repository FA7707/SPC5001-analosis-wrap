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
import matplotlib.pyplot as plt
from sklearn import metrics
import pandas as pd

run = 'Test' # used in the file names so testing files don't overwrite the training ones
st.markdown("<h1 style='text-align: center;'>Testing model</h1>", unsafe_allow_html=True)

# telescope choice, should be the same one the model was trained on
st.subheader("Telescope")
telescope = st.segmented_control("", ["Roman", "JWST", "HST"], default="Roman", required=True, label_visibility="collapsed")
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
    # 1. generate the test images for each class
    with st.spinner("Generating Einstein rings"):
        generate('Ring', ring, ring_seed, telescope, run)
    with st.spinner("Generating Arc lenses"):
        generate('Arc', arc_lens, arc_lens_seed, telescope, run)
    with st.spinner("Generating Multiple lenses"):
        generate('Multiple', multiple_lens, multiple_lens_seed, telescope, run)
    with st.spinner("Generating non lenses"):
        generate('Non lens', non_lens, non_lens_seed, telescope, run)
    st.success("Testing images generated")
    # 2. save them as .npy files and a labels CSV
    with st.spinner("Exporting images"):
        export.export(run)
    st.success("Images exported")
    # 3. load the images and the trained model
    with st.spinner("Testing images"):
        # use the GPU if there is one (cuda = Nvidia, mps = Apple), otherwise the CPU
        if torch.cuda.is_available():
            device = torch.device("cuda")  
        elif torch.backends.mps.is_available():
            device = torch.device("mps")       
        else:
            device = torch.device("cpu")

        X_prescaled, y = CNN.load_files(run)
        noise = CNN.load_noise() # use the noise from training so the test images are scaled the same way
        X = CNN.preprocessing(X_prescaled, noise)
        X_test = torch.tensor(X[:, None], dtype=torch.float32).to(device) # add the channel dimension and move to the device
        cnn = CNN.build_model()
        load = torch.load("evaluation/Model_weights.pt", map_location=(device), weights_only=True,) # weights saved by the last training run
        cnn.load_state_dict(load)
        cnn.to(device)
        cnn.eval() # evaluation mode, the model isn't being trained here

    # 4. confusion matrix on the test images
    matrix_fig, actual, preds = CNN.matrix(X_test, y, cnn, "Testing")
    st.pyplot(matrix_fig)

    # grid of example images, one row per class (Ring, Arc, Multiple, Non lens), 10 images each
    fig, axs = plt.subplots(4, 10, figsize=(15, 6))
    for row in range(4):
        chosen = X[y == row][:10] # first 10 images of this class
        for col in range(10):
            axs[row, col].imshow(chosen[col], cmap="bone", origin="lower", vmin=-1, vmax=5)
            axs[row, col].axis("off")
    st.pyplot(fig)
    st.divider()
    
    # accuracy for the whole test set, then precision, recall and F1 for each class (as %)
    accuracy = metrics.accuracy_score(actual, preds)
    precision = metrics.precision_score(actual, preds, average=None)
    recall = metrics.recall_score(actual, preds, average=None)
    f1 = metrics.f1_score(actual, preds, average=None)
    st.markdown(f"**Accuracy:** {accuracy * 100:.1f}%")
    results = pd.DataFrame({"Precision": precision, "Recall": recall, "F1 score": f1}, index=["Ring", "Arc_lens", "Multi_lens", "Non_lens"])
    st.dataframe((results * 100).round(1))