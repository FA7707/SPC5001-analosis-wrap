"""CNN for classifying simulated lens images into Ring, Arc_lens, Multi_lens or Non_lens.
Loads the exported .npy images, preprocesses them, trains the model and saves the results to evaluation/."""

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
        images.append(np.load(file))
    y = np.array(df.Class.map(class_))
    X_prescaled = np.stack(images) # stack into one array of shape (number of images, height, width)
    return X_prescaled, y

def measuring_noise(X_prescaled):
    """Estimate the background noise from the training images and save it to noise.csv,
    so the test images can be scaled by the same value later."""
    os.makedirs(path, exist_ok=True)
    noise = np.std(X_prescaled[:, :10, : 10]) # top left 10x10 corner of every image, which should be empty sky
    df_noise = pd.DataFrame()
    df_noise['Noise'] = [noise]
    df_noise.to_csv(os.path.join(path,'noise.csv'), index=False)
    return noise
    
def preprocessing(X_prescaled, noise):
    """Scale the images by the noise, stretch them with arcsinh, then normalise each image."""
    scaled = X_prescaled / noise # brightness in units of the noise
    stretched = np.arcsinh(scaled) # squashes the bright lens centre so the faint arcs/rings still show up
    m = stretched.mean(axis=(1, 2), keepdims=True) # mean of each image
    s = stretched.std(axis=(1, 2), keepdims=True) # standard deviation of each image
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
    """Split the data and turn each set into PyTorch tensors.
    Also returns y_val as a numpy array for the confusion matrix."""
    device = hardware()
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)
    X_train_t = torch.tensor(X_train[:, None], dtype=torch.float32).to(device) # [:, None] adds the channel dimension -> (n, 1, height, width)
    X_val_t = torch.tensor(X_val[:, None], dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test[:, None], dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device) # CrossEntropyLoss needs the labels as integers
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(device)

    return X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t, y_val

def accuracy(model, X_t, y_t):
    """Fraction of images classified correctly (predicted class = the one with the highest score)."""
    with torch.no_grad():
        y_pred = (model(X_t).cpu().numpy().argmax(axis = 1))
    return np.mean(y_pred == y_t.cpu().numpy())

def train_model(model, X_train_t, y_train_t, X_val_t, y_val_t, optimiser, loss_fn, n_epochs, batch_size=32):
    """Mini-batch training on the training and validation tensors passed in.
    Returns lists of the training cost, validation cost, training accuracy and validation accuracy after each epoch."""
    J_train, J_val, acc_train, acc_val = [], [], [], []
    best_cost = float('inf')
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
        
        if J_val[-1] < best_cost:
            best_cost = J_val[-1]
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
            
            
    return J_train, J_val, acc_train, acc_val, best_cost, best_epoch

def plot_curves(J_train, J_val, acc_train, acc_val, title=""):
    """Plot the cost and accuracy curves for training and validation, and save them as 'Cost curve.png'."""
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
    plt.savefig(os.path.join(path,'Cost curve.png'), dpi=300)
    return fig

def count_parameters(model):
    """Total number of weights and biases in the model."""
    return sum(p.numel() for p in model.parameters())

def build_model():
    """Build the CNN: 3 conv blocks (8 -> 16 -> 32 filters), then 2 linear layers giving a score for each of the 4 classes."""
    device = hardware()
    torch.manual_seed(0) # set the random number generator to a known state, so that the convolutional filters are the same each time
    # each block: 3x3 convolution, ReLU, then max pooling to halve the image size
    block1 = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),  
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
    cnn = cnn.to(device)
    return(cnn)
    
def train(cnn, X_train_t, y_train_t, X_val_t, y_val_t, n_epochs = 100, lr = 0.002):
    """Train the CNN with Adam and cross entropy loss.
    Saves the cost/accuracy per epoch to Model_values.csv and the weights to Model_weights.pt."""
    optimiser = torch.optim.Adam(cnn.parameters(), lr)
    J_train, J_val, acc_train, acc_val, best_cost, best_epoch = train_model(cnn, X_train_t, y_train_t, X_val_t, y_val_t, optimiser, nn.CrossEntropyLoss(), n_epochs)
    df_values = pd.DataFrame()
    df_values['J_train'] = J_train
    df_values['J_val'] = J_val
    df_values['acc_train'] = acc_train
    df_values['acc_val'] = acc_val
    df_values.to_csv(os.path.join(path,'Model_values.csv'), index=False)
    
    print(f"final training cost {J_train[-1]:.3f},  final validation cost {J_val[-1]:.3f}")
    print(f"final training accuracy {acc_train[-1]:.3f},  final validation accuracy {acc_val[-1]:.3f}")
    torch.save(cnn.state_dict(), os.path.join(path,'Model_weights.pt')) # evaluation.py loads these weights
    return(cnn, J_train, J_val, acc_train, acc_val, best_cost, best_epoch)

def matrix(X_val_t, y_val, cnn, title):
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
    df_matrix_values.to_csv(os.path.join(path,f'Matrix_values_{title}.csv'), index=False)
    
    fig, ax = plt.subplots(figsize=(6, 5)) 
    cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = ['Ring', 'Arc_lens', 'Multi_lens', 'Non_lens'])
    cm_display.plot(ax=ax)
    ax.set_title(f"CNN confusion matrix ({title} set)", fontsize=14, pad=12)
    ax.set_xlabel("Predicted label", labelpad=10)
    ax.set_ylabel("True label", labelpad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(path,f'CNN Confusion Matrix {title}.png'), dpi=300)
    return (fig, actual, predicted)

def load_noise():
    """Load the noise value saved during training, so test images are scaled the same way."""
    df = pd.read_csv(os.path.join(path,'noise.csv'))
    saved_noise = df['Noise'][0]
    return saved_noise 
    
def result_metrics(actual, preds):
    '''Outputs the metrics of the model including overall accuracy and precision, recall and F1 based on each class'''
    accuracy = metrics.accuracy_score(actual, preds)
    precision = metrics.precision_score(actual, preds, average=None)
    recall = metrics.recall_score(actual, preds, average=None)
    f1 = metrics.f1_score(actual, preds, average=None)
    results = pd.DataFrame({"Precision": precision, "Recall": recall, "F1 score": f1}, index=["Ring", "Arc_lens", "Multi_lens", "Non_lens"])
    results = results.round(3)
    return(accuracy, results)

def image_examples(X, y):
    '''Plots the first 10 images from each class'''
    fig, axs = plt.subplots(4, 10, figsize=(15, 6))
    for row in range(4):
        chosen = X[y == row][:10] # first 10 images of this class
        for col in range(10):
            axs[row, col].imshow(chosen[col], cmap="bone", origin="lower", vmin=-1, vmax=5)
            axs[row, col].axis("off")
    return(fig)
    
def hardware():
    ''' Selects the hardware the model is going to be trained on'''
    if torch.cuda.is_available():
        device = torch.device("cuda")   # Runs the model on an Nvidia GPU
    elif torch.xpu.is_available():
        device = torch.device("xpu")    # Runs the model on an Intel GPU                
    elif torch.backends.mps.is_available():
        device = torch.device("mps")    # Runs the model on a Mac GPU
    else:
        device = torch.device("cpu")    # Runs the model on a CPU
    return device
    
# running this file directly trains the model without the Streamlit app
if __name__ == "__main__":
    X_prescaled, y = load_files("Train")
    noise = measuring_noise(X_prescaled)
    X = preprocessing(X_prescaled, noise)
    X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t, y_val = tensors(X, y)
    cnn = build_model()

    cnn, J_train, J_val, acc_train, acc_val, best_cost, best_epoch = train(cnn, X_train_t, y_train_t, X_val_t, y_val_t)
    
    matrix_fig_val, actual_val, pred_val = matrix(X_val_t, y_val, cnn, "Validation")
    matrix_fig_test, actual_test, pred_test = matrix(X_test_t, y_test_t.cpu().numpy(), cnn, "Test")

    accuracy_val, results_val = result_metrics(actual_val, pred_val) 
    accuracy_test, results_test = result_metrics(actual_test, pred_test) 
    
    curve_fig = plot_curves(J_train, J_val, acc_train, acc_val, f"CNN ({count_parameters(cnn)} parameters)")
    fig = image_examples(X, y)