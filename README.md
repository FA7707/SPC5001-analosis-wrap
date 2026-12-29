# SPC5001: Using Computer Vision to Classify Strong Gravitational Lensing

**Author:** Fahim Ahmed (Queen Mary University of London)
**Supervisors:** Natalie Hogg, Ed Macaulay

This repository contains my SPC5001 project. The aim is to compare a convolutional neural network (CNN) and a vision transformer (ViT) on images of strong gravitational lenses:

1. **Classification (current stage):** predict whether an image is a non-lens, an Einstein ring, an arc, or multiple images. Evaluated with accuracy, precision, recall and F1 score.
2. **Parameter estimation (later stage):** predict physical lens parameters, such as the Einstein radius, directly from the image. Evaluated with RMSE against the true values.

Training time and computational cost will also be compared between the models.

**So far**, the repository has a working pipeline that simulates the images, exports them as a labelled dataset, trains a CNN and tests it on new images. It works for one-band HST images and three-band Roman images, and it all runs from two Streamlit apps, so other researchers can use it without writing code. The ViT has not been added yet.

Bug fixes and changes are recorded in [Changelog.md](Changelog.md).

---

## Where this code comes from

This repository is a fork of **analosis**, written by **Natalie B. Hogg and Pierre Fleury**.

analosis is a wrapper for [lenstronomy](https://github.com/lenstronomy/lenstronomy). It simulates large numbers of strong lensing images and fits them with an MCMC parameter inference, which the original authors used to measure line-of-sight shear. This project uses only the **image simulation** side, and adds the dataset export, the CNN and the Streamlit apps on top. The MCMC fitting isn't part of my pipeline.

The original licence is kept in `LICENSE`.

---

## How the pipeline works

1. **Generate:** `image_settings.py` runs analosis to simulate images for each of the four classes.
2. **Export:** `export.py` saves each image as a `.npy` file and writes one labels CSV.
3. **Preprocess:** `CNN.py` divides the images by the measured noise, applies an arcsinh stretch to bring out faint arcs and rings, then normalises each image. All the bands in an image are normalised together, so the colour is kept.
4. **Train:** `Training.py` trains the CNN, keeps the weights from the epoch with the lowest validation cost, and shows the cost curves, confusion matrices and metrics for the validation and test sets.
5. **Test:** `evaluation.py` generates new images with different seeds and tests the saved model on them.

The CNN reads the number of bands from the images, so the same code works for any telescope.

It runs on a GPU if PyTorch can find one (Nvidia, Intel or Apple), and on the CPU if not. Image generation always runs on the CPU, because lenstronomy is based on numpy.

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
| Roman | Working, three bands (F158, F129, F106) stacked into one image | Working |
| JWST | Not working, it needs a catalogue file that isn't in the repository | Not yet |
| Euclid | Planned | Planned |

---

## Results so far

The same CNN design was trained separately on simulated HST and Roman images, using 1,000 images per class split 60/20/20 into training, validation and test sets. It has 15,268 parameters for HST (one band) and 15,412 for Roman (three bands).

| Dataset | Images | HST accuracy | Roman accuracy |
|---|---|---|---|
| Validation set | 800 | 95.1% | 98.1% |
| Test set | 800 | 94.8% | 97.5% |
| New images generated with different seeds | 800 | 95.2% | 97.4% |

F1 score for each class on the new images (200 per class):

| Class | HST | Roman |
|---|---|---|
| Ring | 0.960 | 0.977 |
| Arc | 0.909 | 0.950 |
| Multiple images | 0.944 | 0.970 |
| Non-lens | 0.998 | 0.998 |

Roman does better even though its pixels are larger. This may be because the bluer source stands out from the redder lens, but three bands also give the CNN more information about each lens. Comparing one-band and three-band Roman images will show how much is due to the extra bands.

Arcs are the hardest class for both telescopes, as they can be mistaken for both rings and multiple images. The classes are set by the source offset, so some images near a boundary look like the neighbouring class.

All of these results are on simulated images, where every lens and source has the same colour difference. Real galaxies vary more, and the model has not been tested on real data yet.

The files in `analosis/evaluation/` are overwritten on every run, so they may not match the results above.

---

## Changes made to analosis

| File | Change | Why |
|---|---|---|
| `analosis/image/source.py` | Removed the cap that limited the source offset to the source's half-light radius | The cap stopped the source from being placed far enough from the lens to produce arcs or multiple images |
| `analosis/image/source.py` | Source offset is now drawn uniformly in radius instead of uniformly in area | Spreads the `u` values evenly across each class's range |
| `analosis/image/source.py`, `mock_generator.py`, `analosis/run.py` | Added a `minimum_source_offset_factor` setting | Each class can have its own range of `u` values |
| `analosis/image/image_generator.py` | Added a `'source'` option to `image_settings` (`False` = no background galaxy) | Generates the non-lens class: the lens galaxy alone, with no lensed source |
| `analosis/image/image_generator.py` | Lens light is only passed in when `lens_light` is `True` | Setting `lens_light: False` previously crashed |
| `analosis/image/image_generator.py` | Added the Roman telescope, with three bands stacked into one image and a brightness offset for each band | Allows colour images, with a redder lens and a bluer source |
| `analosis/image/image_generator.py` | Images are saved once per class instead of after every image | Makes generating large datasets much faster (2,000 images dropped from 150 to 31 seconds) |
| `analosis/image/baryons.py` | Lowered the mean baryonic mass from 2e11 to 1e11 | Keeps the lensed images inside the 100x100 pixel cutout |
| `analosis/analysis/plots.py` | Replaced `matplotlib.cm.get_cmap` with `matplotlib.colormaps[...]`, and turned off `usetex` | Compatibility with current matplotlib, and no LaTeX install needed |
| `analosis/analysis/__init__.py` | Added a compatibility fix for chainconsumer | Old versions of chainconsumer import functions that have been removed from scipy |

---

## New files added to the repository

| File | What it does | Why |
|---|---|---|
| `analosis/image_settings.py` | Sets the image settings for each class and runs analosis, using the telescope, seed and number of images chosen in the Streamlit apps. | Keeps the settings in one place instead of hardcoding them into each app, and makes it easier to add more telescopes. |
| `analosis/export.py` | Calculates `u` for each image, saves the images with clear filenames, and writes the filename, class, `u` value and Einstein radius to one labels CSV. | Turns the raw analosis output into a clean, organised dataset that the rest of the pipeline can load. |
| `analosis/CNN.py` | Loads the images, preprocesses them using the measured noise, splits them into training, validation and test sets, and converts them to PyTorch tensors on the best available device. It then trains a CNN with three convolutional layers (kernel size 3, padding 1) on images with any number of bands, using random rotations and flips as augmentation. It also produces the cost curves, confusion matrices, metrics and example images. | Contains the main model of the project so far. It is split into functions so that both apps use the same code. |
| `analosis/Training.py` | A Streamlit app that generates a training set, exports it and trains the CNN. The user chooses the telescope, number of images, seeds, learning rate and number of epochs. | Trains the model that will act as the benchmark for this project, and lets researchers try their own settings and train a CNN for their own use case. |
| `analosis/evaluation.py` | A Streamlit app that generates a new test set and runs the CNN weights saved by `Training.py` on it. It shows the accuracy, precision, recall, F1 score and a confusion matrix. | Tests the model on images it hasn't seen. It will eventually accept uploaded images, so researchers can find out whether their image contains a lens and what type it is. |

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

**Version note:** lenstronomy is pinned to 1.14.0. Version 1.14.1 renamed `SimAPI`'s `numpix` argument to `num_pix`, which breaks analosis.

---

## Running the apps

Both apps need to be run from inside the `analosis` folder:

```powershell
cd analosis
```

**Train the CNN:**

```powershell
python -m streamlit run Training.py
```

**Test the trained CNN on new images:**

```powershell
python -m streamlit run evaluation.py
```

Things to know before running them:

- **Select HST or Roman.** JWST doesn't work yet.
- Test on the same telescope the model was trained on.
- Keep the test seeds different from the training seeds, so the model is tested on new images.
- Each training run overwrites the saved weights in `analosis/evaluation/`.
- After editing any `.py` file that the apps import, restart Streamlit so it loads the new version.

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

**Next**

- [ ] Choose the bands in the Streamlit apps
- [ ] Compare single-band and three-band Roman images
- [ ] Simulated Euclid images
- [ ] Fine-tune a pretrained ViT, with a pretrained ResNet as a second baseline
- [ ] Compare the CNN, ResNet and ViT
- [ ] Test on real Euclid data
- [ ] Simulated LSST images
- [ ] Lens parameter estimation