"""CNN for classifying simulated lens images into Ring, Arc_lens, Multi_lens or Non_lens.
Loads the exported .npy images, preprocesses them, trains the model and saves the results to evaluation/.
Works with any number of bands: images always have the shape (images, bands, height, width)."""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import pandas as pd
from sklearn import metrics
import copy
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#52514e" # plot colours
path = "evaluation" # folder where the weights, noise value, CSVs and plots are saved

def load_files(run):
    """Load the images and labels for a run ('Train' or 'Test') from what export.py saved.
    Returns the raw images as one array and the class labels as numbers 0-3."""
    df = pd.read_csv(f"results/Cleaned_datasets/labels_{run}.csv")
    images = []
    class_ = {'Ring': 0, 'Arc_lens' : 1, 'Multi_lens' : 2, 'Non_lens' : 3} # class name -> label number
    for i in df['Filename']:
        file = f"results/images/{run}/" + i
        loaded_image = np.load(file)
        if loaded_image.ndim == 2: # one-band images (HST) are saved without a band dimension
            loaded_image = loaded_image[None] # add it: (height, width) -> (1, height, width)
        images.append(loaded_image)
    y = np.array(df.Class.map(class_))
    X_prescaled = np.stack(images) # stack into one array of shape (number of images, bands, height, width)
    return X_prescaled, y

def measuring_noise(X_prescaled, file_name):
    """Estimate the background noise from the training images and save it to <file_name>noise.csv,
    so the test images can be scaled by the same value later. One value is used for all the bands."""
    os.makedirs(path, exist_ok=True)
    noise = np.std(X_prescaled[:, :, :10, : 10]) # top left 10x10 corner of every image and band, which should be empty sky
    df_noise = pd.DataFrame()
    df_noise['Noise'] = [noise]
    df_noise.to_csv(os.path.join(path, file_name + 'noise.csv'), index=False)
    return noise
    
def preprocessing(X_prescaled, noise):
    """Scale the images by the noise, stretch them with arcsinh, then normalise each image.
    The bands in an image are normalised together, so the colour (brightness between bands) is kept."""
    scaled = X_prescaled / noise # brightness in units of the noise
    stretched = np.arcsinh(scaled) # squashes the bright lens centre so the faint arcs/rings still show up
    m = stretched.mean(axis=(1, 2, 3), keepdims=True) # mean of each image, over its bands, height and width
    s = stretched.std(axis=(1, 2, 3), keepdims=True) # standard deviation of each image
    normed = (stretched - m) / s # each image now has mean 0 and std 1
    X = normed
    return X

def split_data(X, y, frac_train=0.6, frac_val=0.2, seed=343):
    """Shuffle the examples, then split them into training, validation and test sets (60/20/20 by default)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_train, n_val = int(frac_train * n), int(frac_val * n)
    train_idx, val_idx, test_idx = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx]


def tensors(X, y):
    """Split the data, turn each set into PyTorch tensors and move them to the GPU if there is one.
    Also returns y_val as a numpy array for the confusion matrix."""
    device = hardware()
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device) # already (n, bands, height, width), which is what the CNN expects
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device) # CrossEntropyLoss needs the labels as integers
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(device)

    return X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t, y_val

def accuracy(model, X_t, y_t):
    """Fraction of images classified correctly (predicted class = the one with the highest score)."""
    with torch.no_grad():
        y_pred = (model(X_t).cpu().numpy().argmax(axis = 1)) # .cpu() because numpy can't read from the GPU
    return np.mean(y_pred == y_t.cpu().numpy())

def train_model(model, X_train_t, y_train_t, X_val_t, y_val_t, optimiser, loss_fn, n_epochs, batch_size=32):
    """Mini-batch training on the training and validation tensors passed in.
    The model finishes with the weights from its best epoch (lowest validation cost), not the last one.
    Returns lists of the training cost, validation cost, training accuracy and validation accuracy after each epoch,
    plus the best validation cost and the epoch it came from."""
    J_train, J_val, acc_train, acc_val = [], [], [], []
    best_cost = float('inf') # starts at infinity so the first epoch always beats it
    best_epoch = 0
    n = len(X_train_t)
    for epoch in range(n_epochs):
        perm = torch.randperm(n)                      # a new random order of the training images each epoch
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]      # the indices of the images in this mini-batch
            X_batch, y_batch = X_train_t[idx], y_train_t[idx]
            # augmentation: random rotation by 0/90/180/270 degrees and a random flip, since a lens looks the same either way
            k = torch.randint(0,4, (1,)).item()
            X_batch = (torch.rot90(X_batch, k, dims=(2, 3)))
            flip = torch.randint(0,2, (1,)).item()
            if flip == 1:
                X_batch = torch.flip(X_batch, dims=(3,))
            y_hat = model(X_batch)     
            J = loss_fn(y_hat, y_batch)          
            optimiser.zero_grad() # clear the gradients from the last batch
            J.backward() # work out the gradients
            optimiser.step() # update the weights
        with torch.no_grad():                         # record the cost and accuracy on the full sets at the end of each epoch
            J_train.append(loss_fn(model(X_train_t), y_train_t).item())
            J_val.append(loss_fn(model(X_val_t), y_val_t).item())
        acc_train.append(accuracy(model, X_train_t, y_train_t))
        acc_val.append(accuracy(model, X_val_t, y_val_t))
        
        # keep a copy of the weights whenever the validation cost reaches a new low
        if J_val[-1] < best_cost:
            best_cost = J_val[-1]
            best_epoch = epoch + 1 # epoch counts from 0
            best_weights = copy.deepcopy(model.state_dict()) # deepcopy, otherwise it would keep changing as training carries on
    model.load_state_dict(best_weights) # go back to the best epoch
            
            
    return J_train, J_val, acc_train, acc_val, best_cost, best_epoch

def plot_curves(J_train, J_val, acc_train, acc_val, file_name, title=""):
    """Plot the cost and accuracy curves for training and validation, and save them as <file_name>Cost curve.png."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    # left: cost
    axs[0].plot(J_train, color=BLUE, lw=2, label="training")
    axs[0].plot(J_val, color=ORANGE, lw=2, label="validation")
    axs[0].set_xlabel("epoch"); axs[0].set_ylabel("cost $J$"); axs[0].set_ylim(bottom=0); axs[0].legend()
    # right: accuracy, with a line at 25% (random guessing between 4 classes)
    axs[1].plot(100 * np.array(acc_train), color=BLUE, lw=2, label="training")
    axs[1].plot(100 * np.array(acc_val), color=ORANGE, lw=2, label="validation")
    axs[1].axhline(25, color=GREY, ls=":", lw=1); axs[1].text(len(acc_val) - 1, 30, "guessing", ha="right", va="top", color=GREY)
    axs[1].set_xlabel("epoch"); axs[1].set_ylabel("accuracy (%)"); axs[1].set_ylim(20, 102); axs[1].legend()
    fig.suptitle(title); plt.tight_layout()
    plt.savefig(os.path.join(path, file_name + 'Cost curve.png'), dpi=300)
    return fig

def count_parameters(model):
    """Total number of weights and biases in the model."""
    return sum(p.numel() for p in model.parameters())

def build_model(n_bands):
    """Build the CNN: 3 conv blocks (8 -> 16 -> 32 filters), then 2 linear layers giving a score for each of the 4 classes.
    n_bands is the number of bands in each image (1 for HST, 3 for Roman)."""
    device = hardware()
    torch.manual_seed(0) # set the random number generator to a known state, so that the convolutional filters are the same each time
    # each block: 3x3 convolution, ReLU, then max pooling to halve the image size
    block1 = nn.Sequential(
        nn.Conv2d(n_bands, 8, kernel_size=3, padding=1), # the only layer that depends on the number of bands
        nn.ReLU(),
        nn.MaxPool2d(2))
    
    block2 = nn.Sequential(
        nn.Conv2d(8, 16, kernel_size=3, padding=1),  
        nn.ReLU(),
        nn.MaxPool2d(2))
    
    block3 = nn.Sequential(
        nn.Conv2d(16, 32, kernel_size=3, padding=1),  
        nn.ReLU(),
        nn.MaxPool2d(2))
    # AdaptiveMaxPool2d(3) shrinks the output to 3x3 whatever the image size, so 32 x 3 x 3 = 288 inputs to the first linear layer
    cnn = nn.Sequential(block1, block2, block3, nn.AdaptiveMaxPool2d(3), nn.Flatten(), nn.Linear(288,32), nn.ReLU(), nn.Linear(32,4))
    cnn = cnn.to(device) # the model has to be on the same device as the images
    return(cnn)
    
def train(cnn, X_train_t, y_train_t, X_val_t, y_val_t, file_name, n_epochs = 100, lr = 0.002):
    """Train the CNN with Adam and cross entropy loss.
    Saves the cost/accuracy per epoch to <file_name>values.csv and the best epoch's weights to <file_name>weights.pt.
    file_name is the start of every file saved for this model, e.g. 'Roman_Wide_area_'."""
    optimiser = torch.optim.Adam(cnn.parameters(), lr)
    J_train, J_val, acc_train, acc_val, best_cost, best_epoch = train_model(cnn, X_train_t, y_train_t, X_val_t, y_val_t, optimiser, nn.CrossEntropyLoss(), n_epochs)
    df_values = pd.DataFrame()
    df_values['J_train'] = J_train
    df_values['J_val'] = J_val
    df_values['acc_train'] = acc_train
    df_values['acc_val'] = acc_val
    df_values.to_csv(os.path.join(path, file_name + 'values.csv'), index=False)
    
    # these are from the final epoch, not the best one
    print(f"final training cost {J_train[-1]:.3f},  final validation cost {J_val[-1]:.3f}")
    print(f"final training accuracy {acc_train[-1]:.3f},  final validation accuracy {acc_val[-1]:.3f}")
    torch.save(cnn.state_dict(), os.path.join(path, file_name + 'weights.pt')) # evaluation.py loads these weights
    return(cnn, J_train, J_val, acc_train, acc_val, best_cost, best_epoch)

def matrix(X_val_t, y_val, cnn, title, file_name):
    """Predict the classes for a set of images and plot the confusion matrix.
    title is the name of the set (e.g. 'Validation', 'Testing') and is used in the plot and file names.
    Saves the actual vs predicted labels to a CSV and the plot to a PNG."""
    with torch.no_grad():
        y_pred = (cnn(X_val_t).cpu().numpy().argmax(axis = 1)) # predicted class = highest score
    actual = y_val
    predicted = y_pred
    confusion_matrix = metrics.confusion_matrix(actual, predicted)

    df_matrix_values = pd.DataFrame()
    df_matrix_values['Actual'] = actual
    df_matrix_values['Predicted'] = predicted
    df_matrix_values.to_csv(os.path.join(path,f'{file_name}Matrix_values_{title}.csv'), index=False)
    
    fig, ax = plt.subplots(figsize=(6, 5)) 
    cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = ['Ring', 'Arc_lens', 'Multi_lens', 'Non_lens'])
    cm_display.plot(ax=ax)
    ax.set_title(f"CNN confusion matrix ({title} set)", fontsize=14, pad=12)
    ax.set_xlabel("Predicted label", labelpad=10)
    ax.set_ylabel("True label", labelpad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(path,f'{file_name}CNN_Confusion_Matrix_{title}.png'), dpi=300)
    return (fig, actual, predicted)

def load_noise(file_name):
    """Load the noise value saved during training, so test images are scaled the same way."""
    df = pd.read_csv(os.path.join(path, file_name + 'noise.csv'))
    saved_noise = df['Noise'][0]
    return saved_noise 
    
def result_metrics(actual, preds):
    """Work out the overall accuracy, and the precision, recall and F1 score for each class.
    Returns the accuracy and a table of the class scores, rounded to 3 decimal places."""
    accuracy = metrics.accuracy_score(actual, preds)
    precision = metrics.precision_score(actual, preds, average=None) # average=None gives one score per class
    recall = metrics.recall_score(actual, preds, average=None)
    f1 = metrics.f1_score(actual, preds, average=None)
    results = pd.DataFrame({"Precision": precision, "Recall": recall, "F1 score": f1}, index=["Ring", "Arc_lens", "Multi_lens", "Non_lens"])
    results = results.round(3)
    return(accuracy, results)

def image_examples(X, y):
    """Plot the first 10 images from each class, one row per class.
    Three-band images are shown in colour, anything else shows its first band in greyscale."""
    fig, axs = plt.subplots(4, 10, figsize=(15, 6))
    for row in range(4):
        chosen = X[y == row][:10] # first 10 images of this class
        for col in range(10):
            image = chosen[col] # one image, shape (bands, height, width)
            if image.shape[0] == 3:
                image = np.moveaxis(image, 0, -1) # imshow needs the bands last: (height, width, bands)
                image = np.clip((image + 1) / 6, 0, 1) # imshow needs colours between 0 and 1, so -1 becomes 0 and 5 becomes 1
                axs[row, col].imshow(image, origin="lower") # the bands are saved in red, green, blue order
            else:
                axs[row, col].imshow(image[0], cmap="bone", origin="lower", vmin=-1, vmax=5) # same -1 to 5 range as the colour images
            axs[row, col].axis("off")
    return(fig)
    
def hardware():
    """Pick the best device available for the model: a GPU if PyTorch can find one, otherwise the CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")   # Nvidia GPU
    elif torch.xpu.is_available():
        device = torch.device("xpu")    # Intel GPU
    elif torch.backends.mps.is_available():
        device = torch.device("mps")    # Apple GPU
    else:
        device = torch.device("cpu")    # no GPU found
    return device
    
# running this file directly trains the model without the Streamlit app
if __name__ == "__main__":
    X_prescaled, y = load_files("Train")
    noise = measuring_noise(X_prescaled, "Name_")
    X = preprocessing(X_prescaled, noise)
    X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t, y_val = tensors(X, y)
    cnn = build_model(X.shape[1])

    cnn, J_train, J_val, acc_train, acc_val, best_cost, best_epoch = train(cnn, X_train_t, y_train_t, X_val_t, y_val_t, "Name_")
    
    matrix_fig_val, actual_val, pred_val = matrix(X_val_t, y_val, cnn, "Validation", "Name_")
    matrix_fig_test, actual_test, pred_test = matrix(X_test_t, y_test_t.cpu().numpy(), cnn, "Test", "Name_")

    accuracy_val, results_val = result_metrics(actual_val, pred_val) 
    accuracy_test, results_test = result_metrics(actual_test, pred_test) 
    
    curve_fig = plot_curves(J_train, J_val, acc_train, acc_val, "Name_", f"CNN ({count_parameters(cnn)} parameters)")
    fig = image_examples(X, y)