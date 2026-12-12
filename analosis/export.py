"""Turns the analosis output for each class into a dataset the CNN can load.
Saves every image as its own .npy file and writes one labels CSV with the filename, class, u value and Einstein radius."""

import pandas as pd
import pickle 
import numpy as np
import os

def export(run):
    """Export the generated images and labels for a run ('Train' or 'Test').
    Reads the analosis files in results/datasets/, saves each image to results/images/<run>/
    and writes results/Cleaned_datasets/labels_<run>.csv."""
    # the input parameters (csv) and images (pickle) analosis saved for each class
    csv = [f"results/datasets/Arc_lens_{run}_input_kwargs.csv", f"results/datasets/Non_lens_{run}_input_kwargs.csv", f"results/datasets/Ring_{run}_input_kwargs.csv", f"results/datasets/Multi_lens_{run}_input_kwargs.csv"]
    path = [f"results/datasets/Arc_lens_{run}_image_list.pickle", f"results/datasets/Non_lens_{run}_image_list.pickle", f"results/datasets/Ring_{run}_image_list.pickle", f"results/datasets/Multi_lens_{run}_image_list.pickle"]
    
    # load the parameters for each class into a dictionary, with the class name as the key (e.g. 'Arc_lens')
    data = {}
    stored_key = []
    for i in csv:
        key = i.replace("results/datasets/", "").replace(f"_{run}_input_kwargs.csv", "") # strip the path so only the class name is left
        stored_key.append(key)
        with open(i) as f:
            data[key] = pd.read_csv(f)                         
    
    # load the images for each class the same way
    images = {}
    for i in path:
        key = i.replace("results/datasets/", "").replace(f"_{run}_image_list.pickle", "")
        with open (i,'rb') as f:
            images[key] = pickle.load(f)
    
    def u(mass_bar, x_bar, virial_mass_nfw, x_nfw, y_nfw, y_bar, x_sl, y_sl, theta_E):
        """u = distance between the source and the lens centre, divided by the Einstein radius."""
        # lens centre = centre of mass of the galaxy (baryons) and its dark matter halo (NFW)
        x_cm = (mass_bar * x_bar + virial_mass_nfw * x_nfw) / (mass_bar + virial_mass_nfw)
        y_cm = (mass_bar * y_bar + virial_mass_nfw * y_nfw) / (mass_bar + virial_mass_nfw)
        distance = np.sqrt(np.square(x_sl - x_cm) + np.square(y_sl - y_cm)) # x_sl, y_sl = source position
        u = distance / theta_E
    
        return u
        
    # work out u for every image and add it as a column
    for i in stored_key:
        df = data[i][['mass_bar', 'x_bar', 'virial_mass_nfw', 'x_nfw', 'y_nfw', 'y_bar', 'x_sl', 'y_sl', 'theta_E']]
        u_result = u(*df.to_numpy().T) # .T so each column is passed in as its own argument
        data[i]['u_value'] = u_result
    
    def save_each(arrays, folder, prefix):
        """Save each image as its own .npy file (e.g. Ring_0001.npy) and return the list of filenames."""
        os.makedirs(folder, exist_ok=True)          
        filenames = []                              
    
        for n, arr in enumerate(arrays, start=1):   
            name = f"{prefix}_{n:04d}.npy" # 04d pads the number to 4 digits
            file_path = os.path.join(folder, name)        
            np.save(file_path, arr)                       
            filenames.append(name)                   
        return filenames
    
    def filename():
        """Save the images for every class and add the filenames as a column."""
        for i in stored_key:
            names = save_each(images[i], f"results/images/{run}", i)
            data[i]['Filename'] = names
        return names
    filename()
    
    def class_ ():
        """Add the class name as the label column."""
        for i in stored_key:
            data[i]['Class'] = i
        return 
    class_()
    
    # keep only the columns needed for training and combine all classes into one table
    ring_df = data['Ring'][['Filename', 'Class', 'u_value', 'theta_E']]
    arc_df = data['Arc_lens'][['Filename', 'Class', 'u_value', 'theta_E']]
    non_lens_df = data['Non_lens'][['Filename', 'Class', 'u_value', 'theta_E']].copy()
    multi_df = data['Multi_lens'][['Filename', 'Class', 'u_value', 'theta_E']]
    non_lens_df[['u_value','theta_E']] = np.nan # no source, so u and the Einstein radius don't mean anything
    all_classes = [ring_df, arc_df, non_lens_df, multi_df]
    labels = pd.concat(all_classes, ignore_index=True)
    os.makedirs("results/Cleaned_datasets", exist_ok=True)
    labels.to_csv(f"results/Cleaned_datasets/labels_{run}.csv", index=False)