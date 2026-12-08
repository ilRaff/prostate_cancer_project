import os 
import numpy as np
import cv2
import pyvips
import logging
import openslide
import glob
import xml.etree.ElementTree as ET

from log_and_parsing_annotations_module import log_setup, log, parse_annotations
from extract_patches_module import extract_NC_patches, extract_cribriform_patches, get_crop_offset
from feature_extraction_module import extract_patch_feature

#PATH DECLARATIONS:


BASE_OUT_DIR = f"/mnt/dmif-nas/MITEL/raffin/cribriform_patches"
COORDS_FILE = "/mnt/dmif-nas/MITEL/hafsa/cribriform/script/process.txt" #file to extract x0, y0 as offsets

SLIDE_ANNOTATION_PATH = "/mnt/dmif-nas/MITEL/hafsa/cribriform/annotations_Alessia"

SLIDE_WSI_PATH = "/mnt/dmif-nas/MITEL/challenges/AGGC22/ProMaL/slides"
SLIDE_WSI_CROPPED_PATH = "/mnt/dmif-nas/MITEL/hafsa/cribriform/G4_regions"
G4_MASKS_PATH = "/mnt/dmif-nas/MITEL/challenges/AGGC22/ProMaL/resized-masks/train"

#This function exists because the G4_mask is contained in a different directory than the others
def extraction_slide_subset1_train_16(xml_path:str, slide_wsi_path:str, slide_wsi_cropped_path:str, mask_path:str):

    slide_id = "Subset1_Train_16"
    log_dir = f"/mnt/dmif-nas/MITEL/raffin/cribriform_patches/{slide_id}/log"
    logger = log_setup(log_dir, f"Extraction_Slide_{slide_id}.txt")

    out_dir_crib = f"/mnt/dmif-nas/MITEL/raffin/cribriform_patches/{slide_id}/patches_crib"
    out_dir_no_crib = f"/mnt/dmif-nas/MITEL/raffin/cribriform_patches/{slide_id}/patches_NC"

    offset_x0, offset_y0 = get_crop_offset(COORDS_FILE, slide_id, logger)
    polygons = parse_annotations(xml_path, logger)

    if not polygons:
        msg = f"Annotations not found in {xml_path}"
        log(logger, msg)
        extract_NC_patches(slide_wsi_path, polygons, mask_path, out_dir_no_crib, 224, 0.50, 2, 0.50, 0.0, logger, slide_id, offset_x0, offset_y0)

    extract_cribriform_patches(slide_wsi_cropped_path, polygons, out_dir_crib, 224, 0.5, 10, 0.50, logger, slide_id)
    extract_NC_patches(slide_wsi_path, polygons, mask_path, out_dir_no_crib, 224, 0.50, 2, 0.50, 0.0, logger, slide_id, offset_x0, offset_y0)

    

if __name__ == "__main__":


    """extraction_slide_subset1_train_16("/mnt/dmif-nas/MITEL/hafsa/cribriform/annotations_Alessia/Subset1_Train_16_G4crop_pyramid.xml",
                                      "/mnt/dmif-nas/MITEL/challenges/AGGC22/ProMaL/slides/Subset1_Train_16.tiff",
                                      "/mnt/dmif-nas/MITEL/hafsa/cribriform/G4_regions/Subset1_Train_16_G4crop_pyramid.tiff",
                                      "/mnt/dmif-nas/MITEL/challenges/AGGC22/ProMaL/resized-masks/valid/Subset1_Train_16/G4_Mask.tif"
                                      ) 
    # Gathering of all annotation files
    xml_files = sorted(glob.glob(os.path.join(SLIDE_ANNOTATION_PATH, "*.xml")))

    if not xml_files:
        print(f"Xml files not found in {SLIDE_ANNOTATION_PATH}")
        exit()

    print(f"{len(xml_files)} xml file to elaborate")

    processed_files = 0 # Complete extraction
    skipped_files = 0
    partially_processed_files = 0 # Partial extraction: cribriform patches are not extracted because there aren't annotations

    for annotation_file in xml_files:

        # Log setup, paths creation, checks on missing files 
        crop_id = os.path.splitext(os.path.basename(annotation_file))[0]
        slide_id = crop_id.replace("_G4crop_pyramid", "")

        OUT_DIR_SLIDE = os.path.join(BASE_OUT_DIR, slide_id)
        LOG_DIR  = os.path.join(OUT_DIR_SLIDE, "log")

        logger = log_setup(LOG_DIR, f"Extraction_Slide_{slide_id}.txt")
        
        logger.info("=====================================")
        logger.info(f"START EXTRACTION: {slide_id}")
        logger.info("=====================================")

        OUT_DIR_CRIB = os.path.join(OUT_DIR_SLIDE, "patches_crib")
        OUT_DIR_NO_CRIB = os.path.join(OUT_DIR_SLIDE, "patches_NC")

        full_tiff_path = os.path.join(SLIDE_WSI_PATH, f"{slide_id}.tiff")
        masks_path = os.path.join(G4_MASKS_PATH, slide_id, "G4_Mask.tif")
        cropped_tiff_path = os.path.join(SLIDE_WSI_CROPPED_PATH, f"{crop_id}.tiff")

        missing_files = []

        if not os.path.exists(full_tiff_path):
            missing_files.append(full_tiff_path)
            
        if not os.path.exists(masks_path):
            missing_files.append(masks_path)

        if not os.path.exists(cropped_tiff_path):
            missing_files.append(cropped_tiff_path)

        if missing_files:
            msg = f"Slide {slide_id} has been skipped. Missing files\n" + "\n ".join(missing_files)
            log(logger, msg)
            skipped_files +=1
            continue

        feature_file = os.path.join(OUT_DIR_SLIDE, f"patch_features_{slide_id}.pt")

        try:

            # Gathering offsets
            offset_x0, offset_y0 = get_crop_offset(COORDS_FILE, slide_id, logger)

            polygons = parse_annotations(annotation_file, logger)

            # If there isn't cribriform tissue, we still want to extract G4 tissue
            if not polygons:
                msg = f"Annotations not found in {annotation_file}"
                log(logger, msg)
                extract_NC_patches(full_tiff_path, polygons, masks_path, OUT_DIR_NO_CRIB, 224, 0.50, 2, 0.50, 0.0, logger, slide_id, offset_x0, offset_y0) 
                partially_processed_files +=1            
                continue

            extract_cribriform_patches(cropped_tiff_path, polygons, OUT_DIR_CRIB, 224, 0.5, 10, 0.50, logger, slide_id)

            extract_NC_patches(full_tiff_path, polygons, masks_path, OUT_DIR_NO_CRIB, 224, 0.50, 2, 0.50, 0.0, logger, slide_id, offset_x0, offset_y0)

            # Feature extraction
            extract_patch_feature(OUT_DIR_CRIB, OUT_DIR_NO_CRIB, feature_file, "all", 32, "cuda") 
               
            processed_files +=1

        except Exception as e:
            msg = f"Critical error in {slide_id}: {str(e)}"
            log(logger, msg)
            skipped_files +=1


    print(f"Number of processed slides: {processed_files}")
    print(f"Number of partially processed (only NC patches) slides: {partially_processed_files}")
    print(f"Number of skipped slides: {skipped_files}") """


    #Feature Extraction phase: 

    # Gathering of all annotation files
    xml_files = sorted(glob.glob(os.path.join(SLIDE_ANNOTATION_PATH, "*.xml")))
    
    if not xml_files:
        print(f"Xml files not found in {SLIDE_ANNOTATION_PATH}")
        exit()

    for annotation_file in xml_files:
    
        # Log setup, paths creation, checks on missing files 
        crop_id = os.path.splitext(os.path.basename(annotation_file))[0]
        slide_id = crop_id.replace("_G4crop_pyramid", "")
        
        OUT_DIR_SLIDE = os.path.join(BASE_OUT_DIR, slide_id)
        LOG_DIR  = os.path.join(OUT_DIR_SLIDE, "log")
        
        logger = log_setup(LOG_DIR, f"Feature_Extraction_Slide_{slide_id}.txt")
                
        logger.info("=====================================")
        logger.info(f"START FEATURE EXTRACTION: {slide_id}")
        logger.info("=====================================")
        
        OUT_DIR_CRIB = os.path.join(OUT_DIR_SLIDE, "patches_crib")
        OUT_DIR_NO_CRIB = os.path.join(OUT_DIR_SLIDE, "patches_NC")

        feature_file = os.path.join(OUT_DIR_SLIDE, f"patch_features_{slide_id}.pt")

        try:
            # Feature extraction
            extract_patch_feature(OUT_DIR_CRIB, OUT_DIR_NO_CRIB, feature_file, "all", 32, "cuda", logger) 
        except Exception as e:
            msg = f"Critical error in {slide_id}: {str(e)}"
            log(logger, msg)


 
    

















    
   
    
    



"""

PROSSIMI STEP:

- Devo estrarre delle patch di tessuto G4 ma non cribriforme, quindi devo utilizzare la maschera G4 relativa ad ogni
WSI e ritagliare le patch al di fuori delle annotazioni cribriformi. 

- Devo creare un sanity check per controllare prima di estrarre patch da un'annotazione il numero che ne uscirebbe:
se devo estrarre un unica patch (perchè più piccola della dimensione della patch stessa) allora chiama 
una procedura specializzata che fa solo quello -> fai come ultima cosa

- quando il tutto funzionerà per un'intera WSI allora posso applicare a tutte le WSI a mia disposizione


"""
                

        
    


