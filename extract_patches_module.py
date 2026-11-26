import os 
import numpy as np
import cv2
import pyvips
import logging
import openslide
import xml.etree.ElementTree as ET
import re

from log_and_parsing_annotations_module import log_setup, log, parse_annotations

from check_extracted_patches_module import generate_extraction_map, extraction_statistics

#out_dir_heatmap = "/mnt/dmif-nas/MITEL/raffin/cribriform_patches/subset1_train13"


# -----------------------------------------------------------------
# extract_cribriform_patches: it takes the list of polygons from one WSI and for every polygon it extracts 
# a number of patches that depends from some parameters using a sliding window method; we discard patches with less pattern than a treshold   
# - patch size
# - overlap_ratio: from one patch to another how much of overlap we want: it defines stride
# - margin_px: number of pixel to add to the bounding box in order to have a small margin from the polygon perimeter
# - min_coverage: treshold used to choose if we will discard a patch 
# -----------------------------------------------------------------

def extract_cribriform_patches(slide_path:str, polygons:list, out_path:str, patch_size: int, overlap_ratio:int, margin_px:int, min_coverage:float, logger, slide_id: str):

    os.makedirs(out_path, exist_ok=True)

    # The annotation file is built on a cropped slide, so not on an entire WSI
    if not os.path.exists(slide_path):
        msg = f"[SKIP] Slide not found for {slide_path}\n"
        log(logger, msg)           
        return
        

    slide = openslide.OpenSlide(slide_path)
    slide_w, slide_h = slide.dimensions
    
    stride = int(patch_size * (1 - overlap_ratio))
    
    msg = (
        f"\n\nEXTRACTION CRIBRIFORM PATCHES \n"
        f"Slide: {slide_path}\n"
        f"Total polygons: {len(polygons)}\n"
        f"Patch size: {patch_size}\n"
        f"Output directory: {out_path}\n"
    )
    log(logger, msg)
    
    poly_count = 0
    total_patches = 0

    for poly in polygons:
        poly_patches = 0 

        min_x, min_y, max_x, max_y = poly["bbox"]

        # Coords of BB with margin
        min_x_w_margin = max(0, min_x - margin_px)
        min_y_w_margin = max(0, min_y - margin_px)
        max_x_w_margin = min(slide_w, max_x + margin_px)
        max_y_w_margin = min(slide_h, max_y + margin_px)

        # BB dimensions
        bbox_w = max_x_w_margin - min_x_w_margin
        bbox_h = max_y_w_margin - min_y_w_margin


        # If BB is smaller than patch_size I have to extract only ONE patch
        if bbox_w < patch_size or bbox_h < patch_size:
            # Compute center of patch
            patch_center_x = min_x_w_margin + (bbox_w - patch_size) // 2
            patch_center_y = min_y_w_margin + (bbox_h - patch_size) // 2

            # I read the region and save it as a png image
            patch = slide.read_region((patch_center_x, patch_center_y), 0, (patch_size, patch_size)).convert("RGB")
            patch_filename = f"patch_{slide_id}_{poly['name']}_x{patch_center_x}_y{patch_center_y}.png"
            patch.save(os.path.join(out_path, patch_filename))
            poly_patches += 1 
            total_patches += 1

            msg= f"[POLYGON] - {slide_id} - {poly['name']} - number of cribriform patches extracted: {poly_patches}\n"
            log(logger, msg)
            continue

        
        # Mask of the single polygon
        local_mask = np.zeros((bbox_h, bbox_w), dtype=np.uint8)
        
        # Projection of coords to the local mask 
        local_coords = poly["coords"] - np.array([min_x_w_margin, min_y_w_margin])
        pts = np.int32([local_coords])
        cv2.fillPoly(local_mask, pts, 1)

        # Sliding window of the BB that contains the polygon
        for y in range(0, bbox_h - patch_size + 1, stride):
            for x in range(0, bbox_w - patch_size + 1, stride):
                # Cropping of the mask polygon
                patch_mask = local_mask[y:y + patch_size, x:x + patch_size]
                # Compute of coverage of the patch
                coverage = np.mean(patch_mask) 

                if coverage >= min_coverage:
                    # Starting point
                    wsi_x = min_x_w_margin + x
                    wsi_y = min_y_w_margin + y

                    # Patch extraction from WSI 
                    patch = slide.read_region((wsi_x, wsi_y), 0, (patch_size, patch_size)).convert("RGB")

                    # Saving patch
                    patch_filename = f"patch_{slide_id}_{poly['name']}_x{wsi_x}_y{wsi_y}.png"
                    patch.save(os.path.join(out_path, patch_filename))

                    poly_patches += 1
                    total_patches += 1
        msg= f"[POLYGON] - {slide_id} - {poly['name']} - number of cribriform patches extracted: {poly_patches}\n"
        log(logger, msg)
        poly_count += 1

    msg = (
        f"Total number of cribriform patches extracted: {total_patches}\n\n"
        "-------------------------------------------------------------------------------------\n"
    )
    log(logger, msg)

# ----------------------------------------------
# get_crop_offset: it extracts the offset to sum up with the coordinates of polygons
# to have polygon coordinates at the WSI scale 
# ----------------------------------------------

def get_crop_offset(file_path:str, slide_id: str, logger):
    if not os.path.exists(file_path):
        msg = f"File {file_path} not found\n"
        log(logger, msg)
        return 0, 0

    x0, y0 = 0.0, 0.0
    current_case = None
    found = False 

    with open(file_path, 'r') as f:
        for line in f:
            if "=== Processing case:" in line:
                #from the line it extracts the text in ()
                match_case = re.search(r"=== Processing case:\s*([^\s=]+)", line)
                if match_case:
                    current_case=match_case.group(1).strip()

            if current_case == slide_id and "[CROP BOX]" in line:
                #from the line it extracts the text in ()
                match_coords = re.search(r"x0=(\d+),\s*y0=(\d+)", line)
                if match_coords:
                    x0 = int(match_coords.group(1))
                    y0 = int(match_coords.group(2))
                    found = True
                    break

    if found: 
        msg = f"[CROP OFFSET] {slide_id}: x0={int(x0)}, y0={int(y0)}\n"
        log(logger, msg)
    else: 
        msg = f"[CROP OFFSET] {slide_id}: NOT FOUND, using 0.0, 0.0\n"
        log(logger, msg)
    
    return x0, y0



# ---------------------------------------------
# cribriform_mask_on_mask_scale: it creates a binary mask of all polygons
# in the same dimension of G4_mask. 
# - polygons: list of all polygons taken from annotations
# - G4_mask_dim: dimensions of G4_mask
# - scale_x, scale_y: scale for conversion from WSI space to G4_mask space 
# - margin_px: number of pixel to add to the bounding box in order to have a small margin from the polygon perimeter 
# --------------------------------------------

def cribriform_mask_on_mask_scale(polygons:list, G4_mask_dim: tuple, scale_x: float, scale_y:float, margin_px:int, offset_x0: int, offset_y0: int):

    mask_h, mask_w = G4_mask_dim

    cribriform_mask = np.zeros((mask_h,mask_w), dtype=np.uint8) 

    for poly in polygons:

        coords = poly["coords"] if isinstance(poly, dict) else poly

        # Conversion of coordinates from WSI scale to mask scale
        poly_mask_scale = coords.copy()
        poly_mask_scale[:,0] += offset_x0
        poly_mask_scale[:,1] += offset_y0
        poly_mask_scale[:,0] /= scale_x
        poly_mask_scale[:,1] /= scale_y

        # Creation of binary mask 
        pts = np.int32([poly_mask_scale])
        cv2.fillPoly(cribriform_mask, pts, 1) 
        
    # Extention of the polygon area to avoid the extraction of cribriform pixel in next steps 
    if margin_px > 0:
        kernel_size = 2*margin_px+1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        cribriform_mask = cv2.dilate(cribriform_mask, kernel, iterations=1)

    return cribriform_mask

# ---------------------------------------------
# extract_NC_patches: to extract G4 tissue (but not cribriform) it performs 
# a subtraction between the G4 mask and the cribriform mask (that are downscaled).
# Then using the target mask it extracts patches from the WSI.
# Some parameters are the same from the function extract_cribriform_patches
# - max_cribriform_allowed: coverage of cribriform area accepted to be present in a patch
# --------------------------------------------

def extract_NC_patches(slide_path:str, polygons:list, mask_path:str, out_path:str, patch_size: int, overlap_ratio:int, buffer_px_mask:int, min_coverage:float, max_cribriform_allowed: float, logger, slide_id: str, offset_x0:int, offset_y0:int):

    os.makedirs(out_path, exist_ok=True)

    if not os.path.exists(slide_path):
        msg = f"Slide WSI not found: {slide_path}\n"
        log(logger, msg)
    if not os.path.exists(mask_path):
        msg = f"Mask G4 not found: {mask_path}\n"
        log(logger, msg) 
    
    slide = openslide.OpenSlide(slide_path)
    slide_w, slide_h = slide.dimensions

    # Reading of G4_mask
    mask_G4_grey_scale = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    G4_mask = (mask_G4_grey_scale == 0).astype(np.uint8)
    mask_h, mask_w = G4_mask.shape

    # Scale factors
    scale_x = slide_w / mask_w
    scale_y = slide_h / mask_h

    crib_mask = cribriform_mask_on_mask_scale(polygons, (mask_h, mask_w), scale_x, scale_y, buffer_px_mask, offset_x0, offset_y0)

    # Creation of target mask
    target_G4_mask = np.logical_and(G4_mask == 1, crib_mask == 0).astype(np.uint8)

    # Compute BB for target mask
    ys, xs = np.where(target_G4_mask == 1)
    if len(xs) == 0 or len(ys) == 0: 
        msg = f"Cribriform tissue not found\n"
        log(logger, msg)

    min_x_mask, max_x_mask = xs.min(), xs.max()
    min_y_mask, max_y_mask = ys.min(), ys.max()

    # Conversion BB from mask scale to WSI scale 
    min_x_wsi, max_x_wsi = int(min_x_mask * scale_x), int(max_x_mask * scale_x)
    min_y_wsi, max_y_wsi = int(min_y_mask * scale_y), int(max_y_mask * scale_y)

    stride_wsi = int(patch_size * (1.0-overlap_ratio))

    msg = (
        f"\n EXTRACTION NON-CRIBRIFORM PATCHES\n"
        f"Slide: {slide_path}\n"
        f"Patch size: {patch_size}\n"
        f"Output directory: {out_path}\n"
    )
    log(logger, msg)

    extraction_statistics(G4_mask, polygons, scale_x,scale_y, buffer_px_mask, logger, offset_x0, offset_y0)

    patches_extracted = 0
    extracted_coords = []

    # Sliding window
    for y_wsi in range(min_y_wsi, max_y_wsi - patch_size +1, stride_wsi):
        for x_wsi in range(min_x_wsi, max_x_wsi - patch_size + 1, stride_wsi):

            # BB coordinates on target mask scale
            mx0 = int(x_wsi/scale_x)
            my0 = int(y_wsi/scale_y)
            mx1 = int((x_wsi + patch_size) / scale_x)
            my1 = int((y_wsi + patch_size) / scale_y)

            # I make sure BB's bounds doesn't go outside the mask
            mx1 = min(mx1, mask_w)
            my1 = min(my1, mask_h)

            # Patches from target mask and cribriform mask
            patch_target_region = target_G4_mask[my0:my1, mx0:mx1]
            patch_crib_region = crib_mask[my0:my1, mx0:mx1]

            # Compute percentage of coverage
            g4_coverage = np.mean(patch_target_region) if patch_target_region.size > 0 else 0.0
            crib_coverage = np.mean(patch_crib_region) if patch_crib_region.size > 0 else 0.0

            # Validation filter and saving of the patch
            if g4_coverage >= min_coverage and crib_coverage <= max_cribriform_allowed:
                patch = slide.read_region((x_wsi,y_wsi), 0, (patch_size,patch_size)).convert("RGB")

                filename = f"patch_g4_nocrib_{slide_id}_x{x_wsi}_y{y_wsi}.png"
                patch.save(os.path.join(out_path, filename))
                extracted_coords.append((x_wsi,y_wsi))
                patches_extracted +=1
    msg = f"{slide_id}: Number of NC patches extracted: {patches_extracted}\n"
    log(logger, msg)

    # Check of non-cribriform patches extracted on a heatmap 
    generate_extraction_map(mask_path, polygons, extracted_coords, slide.dimensions, out_path, 224, logger, slide_id, offset_x0, offset_y0)

    

# ----------------------------
# Estrazione patch singola per singola annotazione: il poligono sta tutto nella bb di una singola patch
# ----------------------------