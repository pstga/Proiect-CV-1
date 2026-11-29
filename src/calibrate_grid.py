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

# incercuim pe centrul celulei (stim si ala in teorie unde e ca stim unde e celula si cat de mare e; e mostly for sanity check
def draw_overlay(board, cells):
    vis = board.copy()
    for c in cells:
        p = (int(round(c["x"])), int(round(c["y"])))
        if c["kind"] == "color":
            cv2.circle(vis, p, 16, (0, 255, 255), 2)
            txt = str(c["label"])
            color = (0, 255, 255)
        else:
            cv2.circle(vis, p, 2, (0, 0, 255), -1)
            txt = str(c["label"])
            color = (0, 0, 255)
        cv2.putText(vis, txt, (p[0] - 11, p[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (p[0] - 11, p[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return vis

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


if __name__ == "__main__":
    dbg = ROOT / "output" / "calib_debug"
    empty = dbg / "empty_warp.png"
    board = cv2.imread(str(empty))
    if board is None:
        print("generez tabla goala warp-uita ...")
        board = make_empty_warp(empty)

    cells, index_xy, colored_xy = build_grid()
    assert len(index_xy) == 85, f"asteptam 85 celule de joc, avem {len(index_xy)}"
    assert len(colored_xy) == 6, f"asteptam 6 celule colorate, avem {len(colored_xy)}"
    print(f"celule: {len(cells)} total | {len(index_xy)} de joc | {len(colored_xy)} colorate")

    vis = draw_overlay(board, cells)
    out = dbg / "grid_overlay.png"
    cv2.imwrite(str(out), vis)
    print(f"overlay scris: {out}")

    save_grid_map(index_xy, colored_xy)
