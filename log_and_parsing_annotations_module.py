import os
import logging
import numpy as np
import xml.etree.ElementTree as ET

# -----------------------------
# Logging setup
# -----------------------------

def log_setup(log_directory:str, log_filename:str):
    
    os.makedirs(log_directory, exist_ok=True) # If the directory doesn't exists, it creates 
    log_path = os.path.join(log_directory, log_filename)
    logger = logging.getLogger("WSI_Extraction")
    logger.setLevel(logging.INFO)

    # If the function is called by another WSI it will clear existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    # File handler in append mode on disk 
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)

    # Console Handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # Simple format: timestamp + message -> structure of every log line
    formatter = logging.Formatter("%(asctime)s - [%(levelname)s] - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    # Formatter applications and handler linking
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


# Helper to write in log and optionally in terminal
def log(logger, msg: str):
    """Helper to log a message (and optionally also print it)."""
    if logger:
        logger.info(msg)
        print(msg)
    else:
        print(msg)
    # If you also want to see messages in terminal, uncomment:
    # print(msg)

# ----------------------------
# parse_annotations: annotations are extracted and polygons are created and appended to a list
# ----------------------------

def parse_annotations(xml_path:str, logger):

    if not os.path.exists(xml_path):
        msg = f"[SKIP] Annotations file not found: {xml_path}\n"
        log(logger, msg)
        return


    tree = ET.parse(xml_path)
    root = tree.getroot()

    polygons = []

    for annotation in root.findall(".//Annotation"):
        annotation_type = annotation.get("Type")
        if annotation_type != "Polygon":
            continue

        annotation_name = annotation.get("Name")
        annotation_group = annotation.get("PartOfGroup")
        coords = []

        for coordinate in annotation.findall(".//Coordinate"):
            x = float(coordinate.get("X"))
            y = float(coordinate.get("Y"))
            coords.append((x, y))
        coords = np.array(coords, dtype=np.float32)

        # Computation bounding box (BB) of polygon
        min_x, max_x = coords[:, 0].min(), coords[:, 0].max()
        min_y, max_y = coords[:, 1].min(), coords[:, 1].max()

        # Polygons constructor
        polygons.append({
            "name": annotation_name,
            "group": annotation_group,
            "coords": coords,
            "bbox": (int(min_x), int(min_y), int(max_x), int(max_y)),
            "width" : int(max_x - min_x),
            "height" : int(max_y - min_y)
        })

    return polygons