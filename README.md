# SPC5001: Using Computer Vision to Classify Strong Gravitational Lensing

**Author:** Fahim Ahmed (Queen Mary University of London)
**Supervisors:** Natalie Hogg, Ed Macaulay

This repository contains my SPC5001 project. The aim is to compare a convolutional neural network (CNN) and a vision transformer (ViT) on images of strong gravitational lenses:

1. **Classification (current stage):** predict whether an image is a non-lens, an Einstein ring, an arc, or multiple images. Evaluated with accuracy, precision, recall and F1 score.
2. **Parameter estimation (later stage):** predict physical lens parameters, such as the Einstein radius, directly from the image. Evaluated with RMSE against the true values.

Training time and computational cost will also be compared between the models.

**So far**, the repository has a complete pipeline that simulates the images, exports them as a labelled dataset, trains a CNN, saves it and tests it on new images. It works for HST images, for Roman images in any valid combination of six bands, and for Euclid images in any combination of four bands. It all runs from two Streamlit apps, so other researchers can use it without writing code. The ViT has not been added yet.

Bug fixes and changes are recorded in [Changelog.md](Changelog.md).

---

## Where this code comes from

This repository is a fork of **analosis**, written by **Natalie B. Hogg and Pierre Fleury**.

analosis is a wrapper for [lenstronomy](https://github.com/lenstronomy/lenstronomy). It simulates large numbers of strong lensing images and fits them with an MCMC parameter inference, which the original authors used to measure line-of-sight shear. This project uses only the **image simulation** side, and adds the dataset export, the CNN and the Streamlit apps on top. The MCMC fitting isn't part of my pipeline.

The CNN training code in `CNN.py` started from a lab exercise in SPC5003, the machine learning module at Queen Mary University of London. I adapted it for this project, including support for images with any number of bands, GPU training, and keeping the weights from the best epoch.

The original licence is kept in `LICENSE`.

---

## How the pipeline works

1. **Generate:** `image_settings.py` runs analosis to simulate images for each of the four classes, using the chosen telescope and bands.
2. **Export:** `export.py` saves each image as a `.npy` file and writes one labels CSV.
3. **Preprocess:** `CNN.py` divides each band by its own noise, applies an arcsinh stretch to bring out faint arcs and rings, then normalises each image. All the bands in an image are normalised together, so the differences in brightness between them are kept.
4. **Train:** `Training.py` trains the CNN and keeps the weights from the epoch with the lowest validation cost. It shows the cost curves, confusion matrices and metrics for the validation and test sets, and saves the model in its own folder.
5. **Test:** `evaluation.py` lets you pick a saved model, generates new images for the same telescope and bands, and tests the model on them.

The CNN reads the number of bands from the images, so the same code works for any telescope.

It runs on a GPU if PyTorch can find one (Nvidia, Intel or Apple), and on the CPU if not. Image generation always runs on the CPU, because lenstronomy is based on numpy.

### How the noise is measured

The noise is measured separately for every band of every image, from the top 10 rows of pixels, which should be empty sky. This matters most for Euclid, where H, J and Y are about five times noisier than VIS. It also means that real images with different noise levels can each be scaled by their own values.

### How the lens types are set

The lens type is controlled by `u` = source offset ÷ Einstein radius:

| Class | Range of `u` |
|---|---|
| Einstein ring | 0 to 0.15 |
| Arc | 0.25 to 0.35 |
| Multiple images | 0.5 to 0.7 |
| Non-lens | No background source |

These boundaries are approximate, because the shape also depends on the lens ellipticity and the source size. Some images near a boundary can look like the neighbouring class.

### Telescopes

| Telescope | Image generation | CNN training and testing |
|---|---|---|
| HST | Working, one band (F160W) | Working |
| Roman | Working, any valid combination of six bands | Working |
| Euclid | Working, any combination of four bands (VIS, Y, J, H) | Working |
| JWST | Not working, it needs a catalogue file that isn't in the repository | Not yet |

### Roman bands

The training app has three surveys to choose from, or a custom option for picking your own bands:

| Option | Bands |
|---|---|
| Wide area | F158, F129, F106 |
| Time domain wide | F158, F129, F106, F087, F062 |
| Time domain deep | F184, F158, F129, F106, F087 |
| Custom | Any of the six, except F062 and F184 together |

For custom bands, the survey is worked out from the bands picked:

| Bands picked | Survey used |
|---|---|
| Only F158, F129 or F106 | Wide area |
| Includes F062 | Time domain wide |
| Includes F184 or F087, but not F062 | Time domain deep |
| F062 and F184 together | Not allowed, as no Roman survey uses both |

The survey sets the exposure time, so the same band can look noisier in one survey than in another. Keep to the same survey when comparing different numbers of bands.

### Euclid bands

Any combination of Euclid's four bands can be picked in the training app. There is no survey to choose, because Euclid's surveys use the same four bands.

| Band | Pixel size | Blur (seeing) |
|---|---|---|
| VIS | 0.1" | 0.16" |
| Y | 0.3" | 0.48" |
| J | 0.3" | 0.49" |
| H | 0.3" | 0.50" |

Y, J and H have pixels three times larger than VIS, so they are simulated at 34x34 pixels and then resized to 100x100. All four bands then cover the same area of sky and line up with each other. Euclid's own pipeline also resamples these bands to match VIS.

### Colour offsets

analosis gives each galaxy one brightness, so for Roman and Euclid an offset is added for each band to make the lens redder and the source bluer. These offsets are simple assumptions, not measured galaxy colours, and the source is probably bluer than in real life. The Euclid offsets are based on the Roman bands closest in colour.

### How images are shown in the apps

Images with three or more bands are shown in colour: red is the reddest band, blue is the bluest, and green is the average of the bands in between. Images with one or two bands are shown in greyscale. This is only for display, as the CNN is always given every band separately.

Euclid colour images look blurry because three of the four bands are much less sharp than VIS.

---

## Results so far

The same CNN design was trained separately on each dataset, using 1,000 images per class split 60/20/20 into training, validation and test sets, for 100 epochs.

| Telescope | Bands | Parameters | Validation accuracy | Test accuracy | New images accuracy |
|---|---|---|---|---|---|
| Roman | F158, F129, F106 | 15,412 | 98.1% | 97.5% | 97.4% |
| HST | F160W | 15,268 | 95.1% | 94.8% | 95.2% |
| Roman | F158 only | 15,268 | 82.9% | 84.2% | 83.9% |

Each set has 800 images. The new images were generated with different seeds from the training images.

F1 score for each class on the new images (200 per class):

| Class | Roman, three bands | HST | Roman, F158 only |
|---|---|---|---|
| Ring | 0.977 | 0.960 | 0.876 |
| Arc | 0.950 | 0.909 | 0.697 |
| Multiple images | 0.970 | 0.944 | 0.814 |
| Non-lens | 0.998 | 0.998 | 0.954 |

- **Three Roman bands do best**, even though Roman's pixels are larger than HST's.
- **With one band each, HST does much better than Roman's F158.** HST's sharper images are a likely reason.
- **F158 is a hard test for a single band.** Its colour offset makes the lens brighter and the source fainter, and it is the blurriest of the three. Its validation cost was also still falling at epoch 100, so it may improve with more training.
- **Arcs are the hardest class every time**, as they can be mistaken for both rings and multiple images.

**These are early results, and the models are being retrained.** They used one noise value for the whole dataset, before the noise was measured for each band of each image. A second HST run with the same settings also reached 93.9% on its test set, so differences of around one percentage point may only be down to chance. The new runs use more epochs, and include Euclid and Roman's F129 and F106 on their own.

### Limitations

- All of these results are on simulated images. The model has not been tested on real data yet.
- In the images with several bands, every lens and source has the same colour difference, and non-lenses never contain anything blue. The CNN may be partly learning that blue means a lens, which would not work as well on real images. Comparing these models with the single-band ones helps to show how much they rely on colour.

---

## Changes made to analosis

| File | Change | Why |
|---|---|---|
| `analosis/image/source.py` | Removed the cap that limited the source offset to the source's half-light radius | The cap stopped the source from being placed far enough from the lens to produce arcs or multiple images |
| `analosis/image/source.py` | Source offset is now drawn uniformly in radius instead of uniformly in area | Spreads the `u` values evenly across each class's range |
| `analosis/image/source.py`, `mock_generator.py`, `analosis/run.py` | Added a `minimum_source_offset_factor` setting | Each class can have its own range of `u` values |
| `analosis/image/image_generator.py` | Added a `'source'` option to `image_settings` (`False` = no background galaxy) | Generates the non-lens class: the lens galaxy alone, with no lensed source |
| `analosis/image/image_generator.py` | Lens light is only passed in when `lens_light` is `True` | Setting `lens_light: False` previously crashed |
| `analosis/image/image_generator.py` | Added the Roman telescope, with one image per band stacked together and a brightness offset for each band | Allows colour images, with a redder lens and a bluer source |
| `analosis/image/image_generator.py` | Added the Euclid telescope, with Y, J and H resized to match VIS and a brightness offset for each band | Allows Euclid images in any combination of its four bands |
| `analosis/image/image_generator.py` | Added a `'bands'` option to `image_settings`, and the Roman survey is chosen from the bands | Lets the user pick which bands to simulate |
| `analosis/image/image_generator.py` | Images are saved once per class instead of after every image | Makes generating large datasets much faster (2,000 images dropped from 150 to 31 seconds) |
| `analosis/image/image_generator.py`, `analosis/utilities/useful_functions.py` | Renamed `SimAPI`'s `numpix` argument to `num_pix` | Needed for lenstronomy 1.14.1 and newer, which added Euclid's Y, J and H bands |
| `analosis/image/baryons.py` | Lowered the mean baryonic mass from 2e11 to 1e11 | Keeps the lensed images inside the 100x100 pixel cutout |
| `analosis/analysis/plots.py` | Replaced `matplotlib.cm.get_cmap` with `matplotlib.colormaps[...]`, and turned off `usetex` | Compatibility with current matplotlib, and no LaTeX install needed |
| `analosis/analysis/__init__.py` | Added a compatibility fix for chainconsumer | Old versions of chainconsumer import functions that have been removed from scipy |

---

## New files added to the repository

| File | What it does | Why |
|---|---|---|
| `analosis/image_settings.py` | Sets the image settings for each class and runs analosis, using the telescope, bands, seed and number of images chosen in the Streamlit apps. | Keeps the settings in one place instead of hardcoding them into each app, and makes it easier to add more telescopes. |
| `analosis/export.py` | Calculates `u` for each image, saves the images with clear filenames, and writes the filename, class, `u` value and Einstein radius to one labels CSV. | Turns the raw analosis output into a clean, organised dataset that the rest of the pipeline can load. |
| `analosis/CNN.py` | Loads the images, preprocesses them using the noise measured in each band, splits them into training, validation and test sets, and converts them to PyTorch tensors on the best available device. It then trains a CNN with three convolutional layers (kernel size 3, padding 1) on images with any number of bands, using random rotations and flips as augmentation. It also produces the cost curves, confusion matrices, metrics and example images. | Contains the main model of the project so far. It is split into functions so that both apps use the same code. |
| `analosis/Training.py` | A Streamlit app that generates a training set, exports it, trains the CNN and saves the model. The user chooses the telescope, bands, number of images, seeds, learning rate, number of epochs and a name for the model. | Trains the model that will act as the benchmark for this project, and lets researchers try their own settings and train a CNN for their own use case. |
| `analosis/evaluation.py` | A Streamlit app that tests a saved model on a new set of images. The user picks a model, and its telescope and bands are read from its settings. It shows the accuracy, precision, recall, F1 score and a confusion matrix. | Tests the model on images it hasn't seen. It will eventually accept uploaded images, so researchers can find out whether their image contains a lens and what type it is. |

---

## Setup (Windows / PowerShell)

**1.** Run these from the top folder of the repository:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install streamlit scikit-learn
New-Item -ItemType Directory -Force analosis\results\datasets
```

The last line creates the folder where analosis saves its images.

**2.** Install PyTorch using the command from the [PyTorch install page](https://pytorch.org/get-started/locally/). Choose your operating system, Pip, and the CUDA version for your Nvidia GPU, or CPU if you don't have one. A plain `pip install torch` may install a version that can't use your GPU.

**3.** Check which device the CNN will use:

```powershell
cd analosis
python -c "import CNN; print(CNN.hardware())"
```

This prints `cuda` for an Nvidia GPU, `xpu` for an Intel GPU, `mps` for an Apple GPU, or `cpu`.

**Version note:** lenstronomy is pinned to 1.14.3. Versions before 1.14.1 don't have Euclid's Y, J and H bands, and use the old `numpix` name, so they won't work with this code. If you set up the repository before 1 January 2027, run `pip install -r requirements.txt` again.

---

## Running the apps

Both apps need to be run from inside the `analosis` folder:

```powershell
cd analosis
```

### Train a model

```powershell
python -m streamlit run Training.py
```

1. Pick a telescope, then a survey or custom bands for Roman, or the bands for Euclid.
2. Set the number of images and the seed for each class, the learning rate and the number of epochs.
3. Give the model a name, then press **Train**.

### Test a model on new images

```powershell
python -m streamlit run evaluation.py
```

1. Pick a saved model. The app reads its telescope and bands, so the new images always match the ones it was trained on.
2. Set the number of images and the seed for each class, then press **Test**.

### Where models are saved

Each model has its own folder in `analosis/evaluation/`. The folder's name is made from the telescope, the survey or bands, and the name typed into the app. For example, a wide area model named `1000`:

```
evaluation/
    Roman_Wide_area_1000/
        weights.pt            the trained CNN
        settings.json         the telescope, bands, images, seeds, epochs and learning rate used
        values.csv            cost and accuracy after each epoch
        Training_results/     cost curve, and the validation and test confusion matrices
        Testing_results/      confusion matrix from the evaluation app
```

The training app won't use a name that is already taken, so saved models can't be overwritten by accident. Testing a model again replaces its previous testing results.

### Things to know

- Keep the test seeds different from the training seeds, so the model is tested on new images.
- With only 20 images per class, the CNN barely trains and may put every image in one class. Use around 1,000 images per class for real results.
- If the best epoch in `settings.json` is close to the last one, the model was probably still improving, so try more epochs.
- After editing any `.py` file that the apps import, or updating a package, restart Streamlit so it loads the new version.

---

## Notebooks

These were used to explore the settings before the Streamlit apps were built:

- `analosis/notebooks/Experiment.ipynb`: exploring how `image_settings` affect the generated lenses
- `analosis/notebooks/Full_Einstein_ring.ipynb`: generating Einstein ring examples
- `analosis/notebooks/Arc_lens.ipynb`: generating arc examples
- `analosis/notebooks/Non_lens.ipynb`: generating non-lens examples (`'source': False`)
- `analosis/SPC5001 dataset/`: one notebook per class, used for the early datasets
- The other notebooks are from the original analosis repository.

`analosis/Image_generation/` and `analosis/Model/` contain earlier versions of the pipeline, which the Streamlit apps have replaced.

After editing any `.py` file in `analosis`, **restart the notebook kernel**, because Python caches imported modules.

---

## Status

**Done**

- [x] Simulation pipeline running locally
- [x] Control over lens type via source offset (`u`)
- [x] Non-lens class generation
- [x] Class labelling for rings, arcs, multiple images and non-lenses
- [x] Balanced dataset generation and export
- [x] CNN training and evaluation on simulated HST images
- [x] Streamlit apps for training and testing
- [x] Three-band Roman image generation
- [x] GPU support for training and testing
- [x] Reduce the overlap between the arc and multiple-image classes
- [x] CNN accepts images with any number of bands
- [x] CNN training and evaluation on simulated Roman images
- [x] All six Roman bands, with surveys or custom bands in the training app
- [x] Each model saved in its own folder, with its settings and results
- [x] Pick a saved model to test in the evaluation app
- [x] Measure the noise for each band of each image
- [x] Simulated Euclid images in any combination of VIS, Y, J and H

**Next**

- [ ] Train the CNN on Euclid images, with all four bands and with VIS only
- [ ] Retrain the HST and Roman models with more epochs, including F129 and F106 on their own
- [ ] Use realistic galaxy colours for the lens and source
- [ ] Fine-tune a pretrained ViT, with a pretrained ResNet as a second baseline
- [ ] Compare the CNN, ResNet and ViT
- [ ] Test on real Euclid data
- [ ] Simulated LSST images
- [ ] Lens parameter estimation