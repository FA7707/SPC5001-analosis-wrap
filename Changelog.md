# Changelog

Changes made to this fork of analosis, newest first. Commit hashes are in brackets.

## 1 January 2027

### Added
- **Euclid images in any combination of VIS, Y, J and H.** Each band has its own settings and colour offset. Y, J and H have pixels three times larger than VIS, so they are simulated at 34x34 pixels and resized to 100x100 to line up with it. (`7450cb8`, `966a179`)
- **Euclid band selection in the training app.** Training is blocked if no bands are picked. (`0cda150`)
- Images with more than three bands are now shown in colour, using the average of the middle bands for green. They used to show only their first band in greyscale. (`96978cb`)

### Changed
- **The noise is now measured for each band of each image**, instead of using one value for the whole dataset. Euclid's Y, J and H bands are about five times noisier than VIS, so a shared value would have hidden detail in VIS. (`3db4b60`, `96978cb`)
- The noise is no longer saved with each model, as it is measured from the images every time. This removes `noise.csv`. (`3db4b60`)
- **Upgraded lenstronomy from 1.14.0 to 1.14.3**, which adds Euclid's Y, J and H bands and updates its VIS settings. `SimAPI`'s `numpix` argument is now called `num_pix`. The HST and Roman settings have not changed. (`f5e55a3`)
- Removed the old HST model and its results, as all the models are being retrained. Also deleted two unused files, `Untitled.ipynb` and `view_images.py`. (`3db4b60`)

### Fixed
- **Euclid VIS images were too faint**, because lenstronomy 1.14.0 used an out-of-date brightness setting. Fixed by the upgrade. (`f5e55a3`)
- **Noise values were unreliable for Euclid's Y, J and H bands.** They were measured from a 10x10 corner, which is too small once those bands have been resized. This gave images a random colour tint. The noise now comes from the top 10 rows, which cut the typical error from about 19% to 6%. (`96978cb`)

## 31 December 2026

### Added
- **Band selection in the training app.** Choose the wide area, time domain wide or time domain deep survey, or pick custom bands. Training is blocked if no bands are picked, or if F062 and F184 are picked together. (`964bf84`)
- **All six Roman bands now work.** The survey is chosen from the bands, so F062, F087 and F184 can be used as well. (`ff92b98`)
- **Each model has its own folder**, holding its weights, noise value, settings, and training and testing results. (`69b4aa6`)
- **The training settings are saved with each model** in `settings.json`: telescope, bands, images, seeds, epochs, learning rate and best epoch. (`d0777a6`)
- **The evaluation app lets you pick a saved model.** It reads the telescope and bands from the model's settings, so the test images always match the ones it was trained on. (`287da0e`)
- **First single-band Roman result.** With 1,000 images per class, F158 on its own reached 84.2% on the test set, compared with 97.5% for F158, F129 and F106 together.

### Changed
- Custom bands are always put in the same order (reddest to bluest), whatever order they are clicked in. The CNN only knows the bands by their position, so the order has to match between training and testing. (`964bf84`)
- Removed JWST from both apps, as it needs a catalogue file that isn't in the repository. (`964bf84`, `287da0e`)
- Cleared out the old results, which were all saved in one folder. The models are being retrained. (`69b4aa6`)

### Fixed
- **Every training run overwrote the last model.** Models are now saved under the name the user gives them, and training is blocked if that name is already taken. (`964bf84`)
- **Older models could be tested with the wrong noise value**, as there was only one noise file and it was replaced on every run. Each model now keeps its own. (`964bf84`)
- **Git was ignoring the noise and results files in the new model folders**, so anyone cloning the repository could not have tested the models. Updated `.gitignore`. (`69b4aa6`)
- The evaluation app no longer crashes if there are no saved models, or if a training run was stopped before it finished. (`287da0e`, `b9a5647`)

## 30 December 2026

### Added
- The image generator can simulate any list of Roman bands, instead of always using the same three. (`567e3fd`)

### Fixed
- **Colour offsets were set by a band's position in the list, not by the band itself.** Picking fewer than three bands would have given some of them the wrong colour. Each band now has its own offset. The three-band images are unchanged (matching file hashes). (`567e3fd`)

## 29 December 2026

### Fixed
- **Training always ran on the CPU.** The model and images were never moved to the GPU. Added `hardware()` to `CNN.py`, which picks the best available device, and predictions are copied back to the CPU before being used with numpy. Training times recorded before this are CPU times. (`f58ffcf`)
- **Image generation was slow for large datasets.** `image_generator.py` rewrote the full image file after every image. It now saves once per class. The images are identical (matching file hashes for 1,000 images). (`5d41353`)

  | HST ring images | Before | After | Speed-up |
  |---|---|---|---|
  | 1,000 | 48.3 s | 18.6 s | 2.6 times faster |
  | 2,000 | 150.1 s | 31.2 s | 4.8 times faster |

- **Running `CNN.py` directly crashed after training.** `train()` returned two new values that the `__main__` block did not expect. (`460cef4`)
- **Precision, recall and F1 were rounded too much.** They were shown to 1 decimal place, which hid small differences. They now use 3. (`460cef4`)

### Added
- **The CNN now accepts images with any number of bands.** It reads the number of bands from the images, so it can train on Roman's three-band images as well as HST. With 1,000 images per class, Roman reached 97.5% on the test set, compared with 94.8% for HST. (`1e502e9`)
- Three-band images are shown in colour in both apps. (`1e502e9`)
- Training now keeps the weights from the epoch with the lowest validation cost, instead of the last epoch. (`f58ffcf`)
- This changelog. (`460cef4`)

### Changed
- **Raised the minimum source offset for multiple images from 0.45 to 0.5**, as offsets below this often look like arcs. With 1,000 images per class, arc and multiple mix-ups on the test set dropped from 42 to 25, and accuracy rose from 92.0% to 94.8%. The test set uses the new range too, so part of this is from the classes being easier to separate. (`a150e05`)
- `evaluation.py` now uses the shared `hardware()` function, which also adds Intel GPU support. (`460cef4`)
- Updated the README with the new results, GPU setup and offset range. (`a82b5e8`)

## 21 December 2026

### Fixed
- **The test split was never used.** 20% of the images were held out but not evaluated. Both the validation and test sets now get a confusion matrix and metrics. (`76a1a85`)
- **The validation confusion matrix was labelled "Test"** when running `CNN.py` directly. (`76a1a85`)

### Changed
- Moved the metrics and example image grid into `CNN.py`, so both apps share the same code. (`76a1a85`, `c0404aa`)

## 12 to 18 December 2026

### Changed
- Added comments and docstrings to the pipeline files. (`e813b07`)
- Rewrote the README. (`d466751`)

## 25 to 26 November 2026

### Added
- Roman telescope support, with three bands stacked into one image and a brightness offset for each band. (`ead36cd`)
- Training app that generates images, exports them and trains the CNN, with inputs for the learning rate and number of epochs. (`675785f`, `473d3ca`, `8a8e11c`)
- Telescope choice in the evaluation app. (`ead36cd`)

### Changed
- Split `CNN.py` into functions that can be imported. (`6dec91f`)
- Both apps now share the same image generation, export and model code, instead of each having its own copy. (`675785f`, `e20779e`)
- Training and testing files are saved separately, so they no longer overwrite each other. (`473d3ca`)

## 18 November 2026

### Fixed
- **chainconsumer crashed with current scipy**, because it imports functions that scipy has removed. Added a compatibility fix in `analysis/__init__.py`. (`46a9e72`)
- **Lensed images did not fit inside the 100x100 cutout.** Lowered the mean baryonic mass from 2e11 to 1e11. (`46a9e72`)
- **Export failed if the labels folder did not exist.** `export.py` now creates it. (`650084b`)

### Added
- `requirements.txt`, with lenstronomy pinned to 1.14.0. (`a5dd00d`)
- Image generation scripts for each class, with the dark matter halo centred on the lens galaxy. (`9d3269b`)
- `export.py`, which saves each image with its class, `u` value and Einstein radius. (`46a9e72`, `f6c8665`)
- First CNN, saving its weights, noise value and results. (`6737052`, `7a293f5`)
- First version of the evaluation app. (`077f96d`)

## 11 November 2026

### Fixed
- **Setting `lens_light` to `False` crashed.** Lens light is now only passed in when it is switched on. (`52da1a7`)
- **Plotting failed with current matplotlib.** Replaced the removed `get_cmap` function and turned off LaTeX text. (`52da1a7`)
- **The source could not be placed far enough from the lens** to make arcs or multiple images. Removed the cap based on the size of the source. (`52da1a7`)

### Added
- Option to remove the background source, used for the non-lens class. (`52da1a7`)
- Minimum source offset setting, so each class has its own range of `u` values. (`d52a2dc`)