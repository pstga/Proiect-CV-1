import cv2
import numpy as np
from pathlib import Path
import sys

WARPED_BOARD_SIZE = 1024
def order_corners(pts):
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],   # top-left
        pts[np.argmin(d)],   # top-right
        pts[np.argmax(s)],   # bottom-right
        pts[np.argmax(d)],   # bottom-left
    ], dtype=np.float32)

# preprocesez imaginile ca sa gasesc direct board-ul si sa nu mai am trb cu wooden bg
def find_board_corners(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    # blurez a little si iau dp b/w, se vede cek mai usor acolo; aplic binarizare, iau dimensiunea & gasesc cel mai mare contur
    _, dark = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV)
    h, w = dark.shape
    seal_k = cv2.getStructuringElement(cv2.MORPH_RECT, (101, 101))
    dark_closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, seal_k)
    contours, _ = cv2.findContours(dark_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    candidates = [c for c in contours if cv2.contourArea(c) > 0.05 * h * w]
    if not candidates:
        return None
    cnt = max(candidates, key=cv2.contourArea)

    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    return order_corners(box)

def warp_to_square(img, corners, size=WARPED_BOARD_SIZE):
    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1],
    ], dtype=np.float32)
    m = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, m, (size, size))

def extract_board(img_path, size=WARPED_BOARD_SIZE):
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"problema la citire: {img_path}")
    corners = find_board_corners(img)
    if corners is None:
        raise RuntimeError(f"nu a detectat board la: {img_path}")
    return warp_to_square(img, corners, size)

if __name__ == "__main__":
    input_dir = Path("../antrenare/table-joc")
    output_dir = Path("../output/boards")
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(input_dir.glob("*.jpg"))
    if not images:
        print(f"No .jpg images found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    ok = fail = 0
    for path in images:
        try:
            board = extract_board(path)
            out_path = output_dir / path.name
            cv2.imwrite(str(out_path), board)
            print(f"OK   {path.name}")
            ok += 1
        except Exception as e:
            print(f"FAIL {path.name}: {e}", file=sys.stderr)
            fail += 1

    print(f"\n{ok} OK, {fail} failed")