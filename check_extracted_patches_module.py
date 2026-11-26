import os 
import numpy as np
import cv2
import pyvips
import logging
import openslide
import xml.etree.ElementTree as ET

from log_and_parsing_annotations_module import log_setup, log, parse_annotations

# -----------------------------
# extraction_statistics: It gives some statistics about how much pixels 
# of non_cribriform tissue were extracted and if some pixel of G4 were discarded
# because they were part of an annotation. 
# (The reason why this function exists is more described in Word file)
# -----------------------------

def extraction_statistics(G4_mask:np.ndarray, polygons: list, scale_x: float, scale_y:float, margin_px: int, logger, offset_x0: int, offset_y0:int):

    mash_h, mask_w = G4_mask.shape
    
    # Raw cribriform mask
    raw_crib_mask = np.zeros((mash_h,mask_w), dtype=np.uint8)
    for poly in polygons:
        coords = poly["coords"] if isinstance(poly, dict) else poly

        # Conversion of coords from WSI scale to mask scale
        p_scaled = coords.copy()
        p_scaled[:,0] += offset_x0
        p_scaled[:,1] += offset_y0
        p_scaled[:,0] /= scale_x
        p_scaled[:,1] /= scale_y
        # Building mask    
        pts = np.int32([p_scaled])
        cv2.fillPoly(raw_crib_mask, pts, 1)

    # Extention of mask with margin 
    crib_mask_w_margin = raw_crib_mask.copy()
    if margin_px > 0:
        kernel_size = 2* margin_px+1
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size,kernel_size))
        crib_mask_w_margin=cv2.dilate(crib_mask_w_margin, kernel,iterations=1)

    # Compute of ideal mask (G4 tissue without polygons) and target mask (G4 tissue without polygons and margin)
    ideal_g4_nocrib=np.logical_and(G4_mask==1, raw_crib_mask==0).astype(np.uint8)
    target_g4_nocrib=np.logical_and(G4_mask==1,crib_mask_w_margin==0).astype(np.uint8)

    # Pixel counting
    total_g4_pixls=np.sum(G4_mask==1)
    raw_crib_mask_pixels=np.sum(raw_crib_mask==1)
    ideal_nocrib_pixels=np.sum(ideal_g4_nocrib==1)
    target_nocrib_pixels=np.sum(target_g4_nocrib==1)

    # Compute of discared pixel due to the margin  
    discarded_pixels = ideal_nocrib_pixels - target_nocrib_pixels
    discarded_perc = (discarded_pixels/ideal_nocrib_pixels*100) if ideal_nocrib_pixels > 0 else 0.0

    # Cribriform tissue inside and outside G4 tissue -> maybe i can keep only this check?
    crib_inside_g4 = np.sum((G4_mask==1) & (raw_crib_mask==1))
    crib_outside_g4 = np.sum((G4_mask==0) & (raw_crib_mask==1))    

    stats_msg = (
        f"[MASK STATISTIC: G4 AND CRIBRIFORM]\n"
        f"Number of G4 pixels: {total_g4_pixls}\n"
        f"Number of cribriform pixels: {raw_crib_mask_pixels}\n"
        f"Number of ideal G4 NC pixels: {ideal_nocrib_pixels}\n"
        f"Number of target G4 NC pixels: {target_nocrib_pixels}, ({100.0-discarded_perc:.2f}%)\n"
        f"Pixel discarded: {discarded_pixels}, {discarded_perc:.2f}%\n"
        f"Cribriform pixels inside G4 mask: {crib_inside_g4} px\n"
        f"Cribriform pixels outside G4 mask: {crib_outside_g4} px\n"
    )

    log(logger, stats_msg)


# ------------------------------------------------------------------------
# generate_extraction_map: it creates a heatmap for the non_cribriform patches
# extracted (represented with green squares), the cribriform polygons (in red)
# and the G4 tissue in grey 
# (The reason why this function exists is more described in Word file)
# ------------------------------------------------------------------------

def generate_extraction_map(mask_path:str, polygons:list, extracted_patches_coords:list, slide_dim:tuple, out_dir:str, patch_size:int, logger, slide_id: str, offset_x0:int, offset_y0:int):

    
    if not os.path.exists(mask_path):
        msg = f"G4 mask not found: {mask_path}\n"
        log(logger, msg)

    mask_G4_grey_scale = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_G4_grey_scale is None:
        msg = f"Impossible to load the mask {mask_path}\n"
        log(logger, msg)

    G4_mask = (mask_G4_grey_scale==0).astype(np.uint8)
    mask_h, mask_w = G4_mask.shape

    # Compute scale from WSI scale to mask scale
    slide_w, slide_h = slide_dim
    scale_x = slide_w / mask_w
    scale_y = slide_h / mask_h

    # Creation of the canvas with 3 channels
    canvas = np.zeros((mask_h, mask_w, 3), dtype=np.uint8) 
    # Coloring g4 pixels in grey
    canvas[G4_mask==1] = [160,160,160] 

    #polygons = parse_annotations(xml_path)
    for poly in polygons:
        coords = poly["coords"] if isinstance(poly, dict) else poly
        poly_scaled = coords.copy()
        poly_scaled[:,0] += offset_x0
        poly_scaled[:,1] += offset_y0
        poly_scaled[:,0] /= scale_x
        poly_scaled[:,1] /= scale_y
        pts=np.int32([poly_scaled])

        # Coloring cribriform polygons in red
        cv2.fillPoly(canvas, pts, (0,0,230)) 
        cv2.polylines(canvas, pts, isClosed=True, color=(0,0,140))

    for (x_wsi, y_wsi) in extracted_patches_coords:
        mx0 = int(x_wsi/scale_x)
        my0 = int(y_wsi/scale_y)
        mx1 = int((x_wsi + patch_size)/scale_x)
        my1 = int((y_wsi + patch_size)/scale_y)

        # Drawing the extracted patches over the tissue extracted
        cv2.rectangle(canvas, (mx0,my0), (mx1,my1), (0,255,0), thickness=1)

    # Legenda at top-left of the heatmap
    cv2.rectangle(canvas, (10, 10), (240, 80), (20, 20, 20), -1)
    cv2.rectangle(canvas, (10, 10), (240, 80), (200, 200, 200), 1)
    cv2.putText(canvas, "G4 Tissue", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
    cv2.putText(canvas, "Cribriform (XML)", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cv2.putText(canvas, "NC Patch Saved", (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    # Saving map
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    map_path = os.path.join(out_dir, f"{slide_id}_heatmap_extraction.png")
    cv2.imwrite(map_path, canvas)
    msg = (f"Map has been saved in {map_path}\n"
           f"-------------------------------------------------------------------------------------\n")
    log(logger, msg)

    

    



        