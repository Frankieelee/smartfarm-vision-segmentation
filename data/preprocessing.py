"""VOC mask generation tools."""
import os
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


def main():
    """Run VOC mask generation directly from this file."""
    # Edit these paths once, then run: python data/preprocessing.py
    annotation_dir = "/Users/frankielee/my-opencode-project/smartfarm-vision/segmentation/SF-Shangiku-top.v17i.voc/train"
    leaf_output_dir = "/Users/frankielee/my-opencode-project/smartfarm-vision/segmentation/SF-Shangiku-top.v17i.voc/leaf_mask"
    tray_output_dir = "/Users/frankielee/my-opencode-project/smartfarm-vision/segmentation/SF-Shangiku-top.v17i.voc/tray_mask"

    if annotation_dir.startswith("/path/to"):
        raise ValueError("Please set annotation_dir/leaf_output_dir/tray_output_dir in data/preprocessing.py")

    generate_voc_masks(
        annotation_dir=annotation_dir,
        output_dir=leaf_output_dir,
        target="leaf",
    )
    generate_voc_masks(
        annotation_dir=annotation_dir,
        output_dir=tray_output_dir,
        target="tray",
    )


if __name__ == "__main__":
    main()
