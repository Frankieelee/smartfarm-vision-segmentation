"""Mask export utilities: mask-to-polygon conversion and Pascal VOC XML generation."""
import cv2
import numpy as np
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom
from scipy import ndimage


def refine_mask_morphology(mask, kernel_size=3):
    """Refine mask boundaries using morphological operations."""
    mask_uint8 = (mask > 0).astype(np.uint8)
    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size * 2, kernel_size * 2))
    mask_closed = cv2.morphologyEx(
        mask_uint8, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    kernel_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask_opened = cv2.morphologyEx(
        mask_closed, cv2.MORPH_OPEN, kernel_open, iterations=1)
    return mask_opened


def smooth_mask_gaussian(mask, sigma=1.0):
    """Smooth mask boundaries using Gaussian filter."""
    mask_float = mask.astype(np.float32)
    smoothed = ndimage.gaussian_filter(mask_float, sigma=sigma)
    return (smoothed > 0.5).astype(np.uint8)


def extract_individual_objects(mask, min_area=100, refinement=True):
    """Extract multiple independent objects from a binary mask.

    Returns:
        individual_masks: list of single-object masks
        individual_info: list of dicts with area, centroid, bbox
    """
    mask_binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask_binary, connectivity=8)

    individual_masks = []
    individual_info = []

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        single_mask = (labels == i).astype(np.uint8)
        if refinement:
            single_mask = refine_mask_morphology(single_mask, kernel_size=3)
            single_mask = smooth_mask_gaussian(single_mask, sigma=0.5)
        individual_masks.append(single_mask)
        individual_info.append({
            'area': area,
            'centroid': centroids[i],
            'bbox': stats[i],
        })

    return individual_masks, individual_info


def mask_to_polygon(mask, epsilon_factor=0.008, min_points=5, max_points=500):
    """Convert a binary mask to a polygon via contour approximation.

    Args:
        mask: binary mask containing a single object
        epsilon_factor: simplification coefficient (0.001-0.02)
        min_points: minimum polygon points
        max_points: maximum polygon points

    Returns:
        list of (x, y) tuples, or None if extraction fails
    """
    mask_uint8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < 50:
        return None

    perimeter = cv2.arcLength(largest_contour, True)
    epsilon = epsilon_factor * perimeter
    approx = cv2.approxPolyDP(largest_contour, epsilon, True)

    if len(approx) < min_points:
        approx = cv2.approxPolyDP(largest_contour, epsilon * 0.5, True)
    if len(approx) > max_points:
        approx = cv2.approxPolyDP(largest_contour, epsilon * 2.0, True)

    return [(int(p[0][0]), int(p[0][1])) for p in approx]


def mask_to_polygon_detailed(mask, target_points=100):
    """Extract a detailed polygon by uniform sampling of contour points."""
    mask_uint8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < 50:
        return None

    n = len(largest_contour)
    if n <= target_points * 1.2:
        return [(int(p[0][0]), int(p[0][1])) for p in largest_contour]

    step = max(1, n // target_points)
    sampled = largest_contour[::step]
    return [(int(p[0][0]), int(p[0][1])) for p in sampled]


def polygon_to_bbox(polygon_points):
    """Compute bounding box from polygon points."""
    if not polygon_points:
        return None
    xs = [p[0] for p in polygon_points]
    ys = [p[1] for p in polygon_points]
    return {'xmin': min(xs), 'xmax': max(xs), 'ymin': min(ys), 'ymax': max(ys)}


def get_largest_component(mask):
    """Extract the largest connected component (useful for tray masks)."""
    mask_binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_binary, connectivity=8)
    if num_labels <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = np.argmax(areas) + 1
    return (labels == largest_label).astype(np.uint8)


def create_voc_xml(image_filename, image_shape, objects, output_path):
    """Create a Pascal VOC format XML annotation file.

    Args:
        image_filename: name of the source image
        image_shape: (height, width, depth)
        objects: list of dicts with 'name', 'polygon', and optional 'bbox'
        output_path: path to write the XML file
    """
    height, width, depth = image_shape

    annotation = Element('annotation')
    SubElement(annotation, 'folder')
    SubElement(annotation, 'filename').text = image_filename
    SubElement(annotation, 'path').text = image_filename

    source = SubElement(annotation, 'source')
    SubElement(source, 'database').text = 'roboflow.com'

    size = SubElement(annotation, 'size')
    SubElement(size, 'width').text = str(width)
    SubElement(size, 'height').text = str(height)
    SubElement(size, 'depth').text = str(depth)

    SubElement(annotation, 'segmented').text = '0'

    for obj in objects:
        obj_elem = SubElement(annotation, 'object')
        SubElement(obj_elem, 'name').text = obj['name']
        SubElement(obj_elem, 'pose').text = 'Unspecified'
        SubElement(obj_elem, 'truncated').text = '0'
        SubElement(obj_elem, 'difficult').text = '0'
        SubElement(obj_elem, 'occluded').text = '0'

        if 'bbox' in obj:
            bndbox = SubElement(obj_elem, 'bndbox')
            for key in ('xmin', 'xmax', 'ymin', 'ymax'):
                SubElement(bndbox, key).text = str(obj['bbox'][key])

        polygon_elem = SubElement(obj_elem, 'polygon')
        for i, (x, y) in enumerate(obj['polygon'], 1):
            SubElement(polygon_elem, f'x{i}').text = str(x)
            SubElement(polygon_elem, f'y{i}').text = str(y)

    SubElement(annotation, 'metadata')

    xml_str = minidom.parseString(
        tostring(annotation, encoding='utf-8')
    ).toprettyxml(indent="\t")

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)
