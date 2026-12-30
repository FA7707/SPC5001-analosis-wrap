"""Generates the simulated lens images for each class (Ring, Arc, Multiple, Non lens) using analosis.
Each class uses the same settings apart from the source offset, which decides what type of lens it becomes."""

import numpy as np
from analosis.run import Run
import random

cosmology = {'id': 'planck18', 'H0': 67.4, 'Om': 0.315} 

def generate (lens, number_of_images, seed, telescope, run, bands=None):
    """Generate a set of images for one class and save them to results/datasets/.

    lens:             'Ring', 'Arc', 'Multiple' or 'Non lens'
    number_of_images: how many images to generate
    seed:             random seed, so the same images come out each time
    telescope:        'Roman', 'JWST' or 'HST'
    run:              'Train' or 'Test', added to the file names so the two sets don't overwrite each other
    Saves: <class>_<run>_image_list.pickle and <class>_<run>_input_kwargs.csv, which export.py reads
    """
    np.random.seed(seed)
    random.seed(seed)

    if lens == 'Ring':
       image_settings = {'generate_image': True,
                  'number_of_images': number_of_images,
                  'image_name': f"Ring_{run}",
                  'lens_light': True, # include the light from the lens galaxy
                  'source': True, # False = no background galaxy (non-lens images)
                  'truth_model': 'boxydisky', # lens galaxy light can be slightly boxy or disky instead of a perfect ellipse
                  'a4_max': 0.1, # how boxy/disky it can be
                  'telescope': telescope,
                  'band': None, # only used to pick the JWST source catalogue, the simulated bands are set in image_generator.py
                  'bands':bands,    
                  'maximum_shear': 0.025, # any larger means gamma_LOS > 0.05 which is challenging for the MCMC (MCMC isn't used here, kept from analosis)
                  'Einstein_radius_min': 0.5, # arcsec, lenses smaller than this are redrawn
                  'min_aspect_ratio_source': 0.6, # how stretched the source, lens light and dark matter halo can be (1 = circle)
                  'min_aspect_ratio_baryons': 0.6,
                  'min_aspect_ratio_nfw': 0.6,
                  # the source offset (in units of Einstein radius) decides the lens type, see the README for the ranges
                  'minimum_source_offset_factor': 0.0, # in units of Einstein radius
                  'maximum_source_offset_factor': 0.15, # 0 - 0.15 gives full/clear rings
                  'max_source_perturbations': 5, # adds 1-5 small extra Sersic blobs to the source so it isn't perfectly smooth
                  'fixed_numpix': True, # every image is 100x100 pixels
                  'sigma_halo_offset': 0} # pc, dark matter halo is centred on the lens galaxy
    # the other classes use the same settings as Ring apart from the lines commented below
    elif lens == 'Arc':
        image_settings = {'generate_image': True,
                  'number_of_images': number_of_images,
                  'image_name': f"Arc_lens_{run}",
                  'lens_light': True,
                  'source': True,
                  'truth_model': 'boxydisky',
                  'a4_max': 0.1,
                  'telescope': telescope,
                  'band': None,
                  'bands':bands,
                  'maximum_shear': 0.025,
                  'Einstein_radius_min': 0.5,
                  'min_aspect_ratio_source': 0.6,
                  'min_aspect_ratio_baryons': 0.6,
                  'min_aspect_ratio_nfw': 0.6,
                  'minimum_source_offset_factor': 0.25, # 0.25 - 0.35 gives half rings or long arcs
                  'maximum_source_offset_factor': 0.35,
                  'max_source_perturbations': 5,
                  'fixed_numpix': True,
                  'sigma_halo_offset': 0}
    elif lens == 'Multiple':
        image_settings = {'generate_image': True,
                  'number_of_images': number_of_images,
                  'image_name': f"Multi_lens_{run}",
                  'lens_light': True,
                  'source': True,
                  'truth_model': 'boxydisky',
                  'a4_max': 0.1,
                  'telescope': telescope,
                  'band': None,
                  'bands':bands,
                  'maximum_shear': 0.025,
                  'Einstein_radius_min': 0.5,
                  'min_aspect_ratio_source': 0.6,
                  'min_aspect_ratio_baryons': 0.6,
                  'min_aspect_ratio_nfw': 0.6,
                  'minimum_source_offset_factor': 0.5, # 0.5 - 0.7 gives separate multiple images
                  'maximum_source_offset_factor': 0.7,
                  'max_source_perturbations': 5,
                  'fixed_numpix': True,
                  'sigma_halo_offset': 0}
    elif lens == 'Non lens':
        image_settings = {'generate_image': True,
                  'number_of_images': number_of_images,
                  'image_name': f"Non_lens_{run}",
                  'lens_light': True,
                  'source': False, # no background galaxy, so it's just the lens galaxy on its own
                  'truth_model': 'boxydisky',
                  'a4_max': 0.1,
                  'telescope': telescope,
                  'band': None,
                  'bands':bands,
                  'maximum_shear': 0.025,
                  'Einstein_radius_min': 0.5,
                  'min_aspect_ratio_source': 0.6,
                  'min_aspect_ratio_baryons': 0.6,
                  'min_aspect_ratio_nfw': 0.6,
                  'minimum_source_offset_factor': 0.0, # offsets don't matter here since there's no source
                  'maximum_source_offset_factor': 0.15,
                  'max_source_perturbations': 5,
                  'fixed_numpix': True,
                  'sigma_halo_offset': 0}
    
    # MCMC fitting is turned off, only the image generation side of analosis is used
    mcmc_settings = {'MCMC': False, 
                     'complexity': 'composite',
                     'number_of_runs': 3, 
                     'starting_index': 0, 
                     'sampler': 'EMCEE', 
                     'job_name': 'my_job_boxydisky', 
                     'n_burn': 500, 
                     'n_run': 500} 

    result = Run(cosmology, image_settings, mcmc_settings) # runs analosis and saves the images