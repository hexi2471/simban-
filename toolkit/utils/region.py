"""Pure Python fallback for toolkit.utils.region."""
import math

def _rect_to_corners(rect):
    x, y, w, h = rect
    return [x, y, x+w, y, x+w, y+h, x, y+h]

def _polygon_to_rect(poly):
    xs = poly[0::2]
    ys = poly[1::2]
    x, y = min(xs), min(ys)
    w, h = max(xs)-x, max(ys)-y
    return [x, y, w, h]

def _compute_iou(poly1, poly2):
    r1 = _polygon_to_rect(poly1)
    r2 = _polygon_to_rect(poly2)
    x1 = max(r1[0], r2[0])
    y1 = max(r1[1], r2[1])
    x2 = min(r1[0]+r1[2], r2[0]+r2[2])
    y2 = min(r1[1]+r1[3], r2[1]+r2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area1 = r1[2]*r1[3]
    area2 = r2[2]*r2[3]
    union = area1+area2-inter
    return inter/union if union > 0 else 0.0

def vot_overlap(polygon1, polygon2, bounds=None):
    if len(polygon1) <= 2 or len(polygon2) <= 2:
        return float(nan)
    p1 = _rect_to_corners(polygon1) if len(polygon1)==4 else list(polygon1)
    p2 = _rect_to_corners(polygon2) if len(polygon2)==4 else list(polygon2)
    return _compute_iou(p1, p2)

def vot_float2str(template, value):
    return template % value
