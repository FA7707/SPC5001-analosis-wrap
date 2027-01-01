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
import os
import json

run = 'Train' # used in the file names so training files don't overwrite the testing ones
st.markdown("<h1 style='text-align: center;'>Training model</h1>", unsafe_allow_html=True)

survey_list = {"Wide area" : ["F158", "F129", "F106"],
           "Time domain wide" : ["F158", "F129", "F106", "F087", "F062"],
           "Time domain deep" : ["F184", "F158", "F129", "F106", "F087"],
           "Custom" : ["F184", "F158", "F129", "F106", "F087", "F062"]}

euclid_band = ['H', 'J', 'Y', 'VIS']

# telescope choice
st.subheader("Telescope")
telescope = st.segmented_control("", ["Roman", "HST", "Euclid"], default="Roman", required=True, label_visibility="collapsed")

if telescope == "Roman":
    st.subheader("Band")
    survey = st.segmented_control("", list(survey_list),default="Wide area", required=True, label_visibility="collapsed")
    band = survey_list[survey]
    file_name = "Roman_" + survey.replace(" " , "_") + "_" 
    band_ready = True
    
    if survey == "Custom":
        custom_band = st.segmented_control("", survey_list["Custom"], selection_mode="multi", default="F184", label_visibility="collapsed")
        band = [i for i in survey_list["Custom"] if i in custom_band]
        band_ready = True
        file_name = "Roman_Custom_"
        for i in band:
            file_name += i + "_"
        
        if not custom_band:
            st.warning("Select at least one band")
            band_ready = False
        elif "F062" in custom_band and "F184" in custom_band:
            st.warning("F062 and F184 cannot be used together")
            band_ready = False
            
elif telescope == "Euclid":
    st.subheader("Band")
    euclid_survey = st.segmented_control("", euclid_band, default="H", selection_mode="multi", label_visibility="collapsed")
    band = [i for i in euclid_band if i in euclid_survey]
    band_ready = True
    survey = None
    file_name = "Euclid_" 
    for i in band:
        file_name += i + "_"
        
    if not euclid_survey:
        st.warning("Select at least one band")
        band_ready = False
            
else: 
    band = None
    survey = None
    file_name = telescope + "_"
    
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

st.divider()
st.markdown("**Enter file name**")
user_input = st.text_input("**Enter file name**", key="file_name", label_visibility="collapsed")

if not user_input:
    file_ready = False
    st.warning("Enter a file name")

elif os.path.exists(f"evaluation/{file_name}{user_input}/weights.pt"):
    file_ready = False
    st.warning(f"{user_input} already exists please use a different name")
    
else: 
    file_name = file_name + user_input + "/"
    st.markdown(file_name.replace("/", " "))
    file_ready = True

ready = file_ready and band_ready

st.divider()

# everything below only runs when the Train button is pressed
if st.button("Train", type="primary", width="stretch", disabled=not ready): 
    os.makedirs(f"evaluation/{file_name}Training_results", exist_ok=True)
    # 1. generate the images for each class
    with st.spinner("Generating Einstein rings"):
        generate('Ring', ring, ring_seed, telescope, run, band)
    with st.spinner("Generating Arc lenses"):
        generate('Arc', arc_lens, arc_lens_seed, telescope, run, band)
    with st.spinner("Generating Multiple lenses"):
        generate('Multiple', multiple_lens, multiple_lens_seed, telescope, run, band)
    with st.spinner("Generating non lenses"):
        generate('Non lens', non_lens, non_lens_seed, telescope, run, band)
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
        cnn = CNN.build_model(X.shape[1])
        cnn, J_train, J_val, acc_train, acc_val, best_cost, best_epoch = CNN.train(cnn, X_train_t, y_train_t, X_val_t, y_val_t, file_name, n_epochs, lr)

    settings = {"Telescope": telescope,
                "Survey" : survey,
                "Band": band,
                "Ring" : [ring, ring_seed],
                "Arc" : [arc_lens, arc_lens_seed],
                "Multiple" : [multiple_lens, multiple_lens_seed],
                "Non lens" : [non_lens, non_lens_seed],
                "Epochs" : n_epochs,
                "Learning rate" : lr,
                "File name" : file_name,
                "Best epoch": best_epoch}
    
    with open(f"evaluation/{file_name}settings.json", "w") as file:
        json.dump(settings, file, indent=4)
        
    # 4. show the cost/accuracy curves and the confusion matrix on the validation and test set
    matrix_fig_val, actual_val, pred_val = CNN.matrix(X_val_t, y_val, cnn, "Validation", file_name + "Training_results/")
    curve_fig_val = CNN.plot_curves(J_train, J_val, acc_train, acc_val, file_name + "Training_results/", f"CNN ({CNN.count_parameters(cnn)} parameters)")
    matrix_fig_test, actual_test, pred_test = CNN.matrix(X_test_t, y_test_t.cpu().numpy(), cnn, "Test", file_name + "Training_results/")
    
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
    fig = CNN.image_examples(X, y)
    st.pyplot(fig)
 