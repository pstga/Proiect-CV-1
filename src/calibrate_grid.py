"""
calibrarea tablei de joc - maparea celulelor in pseudo-matrice (unde vom pune piesele numerotate 1-85)
"""
import cv2
import numpy as np
import json
import sys
from pathlib import Path
from get_board import find_board_corners, warp_to_square

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent

# constante
BOARD_CENTER_X = 510.0
BOARD_CENTER_Y = 508.0
CELL_SPACING_X = 55.2   # distanta orizontala intre doua celule vecine din acelasi rand
ROW_SPACING_Y = 48.0   # distanta verticala intre doua randuri vecine
CELLS_PER_ROW = [6, 7, 8, 9, 10, 11, 10, 9, 8, 7, 6]
NUMBER_OF_ROWS = len(CELLS_PER_ROW)
# celulele helper de start
COLORED_START_CELLS = {
    (0, 0): "R", (0, 5): "G",
    (5, 0): "P", (5, 10): "B",
    (10, 0): "Y", (10, 5): "O",
}

def make_empty_warp(out_path):
    src = ROOT / "imagini_auxiliare" / "tabla_joc_1.jpg"
    img = cv2.imread(str(src))
    if img is None:
        raise SystemExit(f"lipseste {src}")
    scale = 1024.0 / img.shape[1]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    board = warp_to_square(small, find_board_corners(small))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), board)
    return board

# construim matricea; stim cat de mari sunt celulele, stim cate sunt si stim care sunt deja printate
def build_grid(center_x=BOARD_CENTER_X, center_y=BOARD_CENTER_Y,
               cell_spacing_x=CELL_SPACING_X, row_spacing_y=ROW_SPACING_Y):
    cells = []
    index_xy = {}
    colored_xy = {}
    next_idx = 1
    r_mid = (NUMBER_OF_ROWS - 1) / 2.0
    for row, n in enumerate(CELLS_PER_ROW):
        y = center_y + (row - r_mid) * row_spacing_y
        c_mid = (n - 1) / 2.0
        for col in range(n):
            x = center_x + (col - c_mid) * cell_spacing_x
            if (row, col) in COLORED_START_CELLS:
                letter = COLORED_START_CELLS[(row, col)]
                cells.append({"row": row, "col": col, "x": x, "y": y,
                              "kind": "color", "label": letter})
                colored_xy[letter] = (x, y)
            else:
                cells.append({"row": row, "col": col, "x": x, "y": y,
                              "kind": "play", "label": next_idx})
                index_xy[next_idx] = (x, y)
                next_idx += 1
    return cells, index_xy, colored_xy

# aici salvam configuratia efectiva a hartii/tablei de joc pentru move detection si ce facem mai departe
def save_grid_map(index_xy, colored_xy, path=None):
    path = path or ROOT / "output" / "grid_map.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "params": {"center_x": BOARD_CENTER_X, "center_y": BOARD_CENTER_Y,
                   "pitch_x": CELL_SPACING_X, "pitch_y": ROW_SPACING_Y,
                   "row_counts": CELLS_PER_ROW},
        "index_xy": {str(k): [round(v[0], 2), round(v[1], 2)] for k, v in index_xy.items()},
        "colored_xy": {k: [round(v[0], 2), round(v[1], 2)] for k, v in colored_xy.items()},
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"mapare scrisa: {path}")
