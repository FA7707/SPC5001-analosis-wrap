"""Streamlit app for training the CNN.
Pick a telescope, how many images per class and the training settings, then it generates the images,
exports them, trains the model and shows the results.
Run with: python -m streamlit run Training.py"""

import streamlit as st
import sys
sys.path.append('../') # so the analosis package can be imported from inside the analosis folder
import CNN
from image_settings import generate
import export
import matplotlib.pyplot as plt
from sklearn import metrics
import pandas as pd

run = 'Train' # used in the file names so training files don't overwrite the testing ones
st.markdown("<h1 style='text-align: center;'>Training model</h1>", unsafe_allow_html=True)

# telescope choice
st.subheader("Telescope")
telescope = st.segmented_control("", ["Roman", "JWST", "HST"], default="Roman", required=True, label_visibility="collapsed")
st.divider()

# number of images and seed for each class, side by side
# seeds are different from the ones in evaluation.py so the test images are new
st.subheader("Dataset")
ring_col, arc_col, multiple_col, non_col = st.columns(4)
with ring_col:
    st.markdown("**Ring**")
    ring = st.number_input("Images", key="Ring1", min_value=20, max_value=10000, value=20)
    ring_seed= st.number_input("Seed", key="Ring2", value=10)
    
with arc_col:
    st.markdown("**Arc**")
    arc_lens= st.number_input("Images", key="Arc1", min_value=20, max_value=10000, value=20)
    arc_lens_seed= st.number_input("Seed", key="Arc2", value=20)
    
with multiple_col:
    st.markdown("**Multiple**")
    multiple_lens = st.number_input("Images", key="Multiple1", min_value=20, max_value=10000, value=20)
    multiple_lens_seed = st.number_input("Seed", key="Multiple2", value=30)

with non_col:
    st.markdown("**Non lens**")
    non_lens= st.number_input("Images", key="Non lens1", min_value=20, max_value=10000, value=20)
    non_lens_seed= st.number_input("Seed", key="Non lens2", value=40)
st.divider()

# training settings
st.subheader("Training")
learning_rate, epochs = st.columns(2)
with learning_rate:
    st.markdown("**Learning rate**")
    lr = st.number_input("Learning rate", key="Learning rate", min_value=0.0, max_value=1.0, value=0.002, label_visibility="collapsed",format="%.4f")

with epochs:
    st.markdown("**Epochs**")
    n_epochs= st.number_input("Number of Epochs", key="Epochs", min_value=1, max_value=10000, value=100, label_visibility="collapsed")

# everything below only runs when the Train button is pressed
if st.button("Train", type="primary", width="stretch"):
    # 1. generate the images for each class
    with st.spinner("Generating Einstein rings"):
        generate('Ring', ring, ring_seed, telescope, run)
    with st.spinner("Generating Arc lenses"):
        generate('Arc', arc_lens, arc_lens_seed, telescope, run)
    with st.spinner("Generating Multiple lenses"):
        generate('Multiple', multiple_lens, multiple_lens_seed, telescope, run)
    with st.spinner("Generating non lenses"):
        generate('Non lens', non_lens, non_lens_seed, telescope, run)
    st.success("Training images generated")
    # 2. save them as .npy files and a labels CSV
    with st.spinner("Exporting images"):
        export.export(run)
    st.success("Images exported")
    # 3. load, preprocess, split and train
    with st.spinner("Training images"):
        X_prescaled, y = CNN.load_files(run)
        noise = CNN.measuring_noise(X_prescaled) # measured on the training images and saved for evaluation.py
        X = CNN.preprocessing(X_prescaled, noise)
        X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t, y_val = CNN.tensors(X, y)
        cnn = CNN.build_model()
        cnn, J_train, J_val, acc_train, acc_val = CNN.train(cnn, X_train_t, y_train_t, X_val_t, y_val_t, n_epochs, lr)
        # 4. show the cost/accuracy curves and the confusion matrix on the validation and test set
        matrix_fig_val, actual_val, pred_val = CNN.matrix(X_val_t, y_val, cnn, "Validation")
        curve_fig_val = CNN.plot_curves(J_train, J_val, acc_train, acc_val, f"CNN ({CNN.count_parameters(cnn)} parameters)")
        matrix_fig_test, actual_test, pred_test = CNN.matrix(X_test_t, y_test_t.numpy(), cnn, "Test")
        
        st.divider()
        st.pyplot(curve_fig_val)
        st.divider()
        st.pyplot(matrix_fig_val)
        st.divider()
        st.pyplot(matrix_fig_test)
        st.divider()
        
    # accuracy for the whole validation set, then precision, recall and F1 for each class (as %)
    accuracy_val, result_val = CNN.result_metrics(actual_val, pred_val)
    accuracy_test, result_test = CNN.result_metrics(actual_test, pred_test)
    st.subheader("Validation")
    st.markdown(f"Accuracy: {round((accuracy_val * 100),1)} %")
    st.dataframe(result_val)
    st.subheader("Test")
    st.markdown(f"Accuracy: {round((accuracy_test * 100),1)} %")
    st.dataframe(result_test)
    st.divider()
        
    # grid of example images, one row per class (Ring, Arc, Multiple, Non lens), 10 images each
    fig, axs = plt.subplots(4, 10, figsize=(15, 6))
    for row in range(4):
        chosen = X[y == row][:10] # first 10 images of this class
        for col in range(10):
            axs[row, col].imshow(chosen[col], cmap="bone", origin="lower", vmin=-1, vmax=5)
            axs[row, col].axis("off")
    st.pyplot(fig)