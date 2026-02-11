"""Unified mask generation tools for VOC and COCO annotation formats."""
import os
import numpy as np
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw


# Label name mappings for each target type
TARGET_LABELS = {
    'leaf': ['leaf', 'lead', 'plant'],
    'tray': ['tray'],
    'side': ['height'],
}


def _parse_voc_polygons(xml_path, target_labels):
    """Parse Pascal VOC XML and extract polygons matching target labels."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    polygons = []

    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in target_labels:
            continue
        polygon_el = obj.find('polygon')
        if polygon_el is None:
            continue
        points = []
        for i in range(1, 999999):
            try:
                x = float(polygon_el.find(f'x{i}').text)
                y = float(polygon_el.find(f'y{i}').text)
                points.append((x, y))
            except Exception:
                break
        if points:
            polygons.append(points)

    width = int(root.find('size/width').text)
    height = int(root.find('size/height').text)
    return polygons, width, height


def voc_polygon_to_mask(xml_path, save_path, target="leaf", pixel_value=1):
    """Convert a single VOC XML annotation to a grayscale mask."""
    labels = TARGET_LABELS.get(target, [target])
    polygons, w, h = _parse_voc_polygons(xml_path, labels)

    mask = Image.new('L', (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for pts in polygons:
        int_pts = [(int(x), int(y)) for x, y in pts]
        draw.polygon(int_pts, outline=pixel_value, fill=pixel_value)
    mask.save(save_path)


def generate_voc_masks(annotation_dir, output_dir, target="leaf"):
    """Batch convert all VOC XML annotations in a directory to masks."""
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(annotation_dir):
        if not fname.endswith('.xml'):
            continue
        xml_path = os.path.join(annotation_dir, fname)
        save_path = os.path.join(output_dir, fname.replace('.xml', '.png'))
        voc_polygon_to_mask(xml_path, save_path, target=target)
        print(f"Generated mask: {save_path}")


def generate_coco_masks(coco_json, output_dir):
    """Convert COCO JSON annotations to grayscale mask PNGs."""
    from pycocotools.coco import COCO

    os.makedirs(output_dir, exist_ok=True)
    coco = COCO(coco_json)
    cat_ids = coco.getCatIds()
    img_ids = coco.getImgIds()

    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        file_name = img_info['file_name']
        h, w = img_info['height'], img_info['width']

        ann_ids = coco.getAnnIds(imgIds=img_id, catIds=cat_ids)
        anns = coco.loadAnns(ann_ids)

        mask = np.zeros((h, w), dtype=np.uint8)
        for ann in anns:
            m = coco.annToMask(ann)
            mask[m == 1] = ann['category_id']

        mask_img = Image.fromarray(mask)
        mask_img.save(os.path.join(output_dir, file_name.replace('.jpg', '.png')))
        print(f"Generated mask: {file_name}")
