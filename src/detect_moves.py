'''
detectarea mutarilor; ne folosim de diff dintre mutarea k-1 si mutarea k (stiu ca voi avea mutari consecutive din joc
asa ca imi permit sa fac asta)
'''
import cv2
import numpy as np
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WARPED_BOARDS_DIR = ROOT / "output" / "boards"
EMPTY_BOARD_IMAGE = ROOT / "output" / "calib_debug" / "empty_warp.png"
GRID_MAP_FILE = ROOT / "output" / "grid_map.json"
GROUND_TRUTH_DIR = ROOT / "antrenare" / "table-joc"
PATCH_HALF_SIZE = 14
NUMBER_OF_GAMES = 5
NUMBER_OF_MOVES = 20

# aducem in lista sortata (idx, x, y)
def load_cells():
    data = json.loads(GRID_MAP_FILE.read_text())
    cells = []
    for k, (x, y) in data["index_xy"].items():
        cells.append((int(k), float(x), float(y)))
    cells.sort()
    return cells

# calculez mean ul patch ului ca sa vad daca e celula ocupata sau nu
def patch_mean(img, x, y, r=PATCH_HALF_SIZE):
    h, w = img.shape[:2]
    x0, x1 = max(0, int(x) - r), min(w, int(x) + r + 1)
    y0, y1 = max(0, int(y) - r), min(h, int(y) + r + 1)
    patch = img[y0:y1, x0:x1]
    return patch.reshape(-1, patch.shape[-1]).mean(axis=0)  # BGR mediu

# aici se face diff ul la celule sa vdm care exact sunt cele acum ocupate
def cell_diffs(cur, prev, cells):
    cur = cv2.GaussianBlur(cur, (5, 5), 0).astype(np.float32)
    prev = cv2.GaussianBlur(prev, (5, 5), 0).astype(np.float32)
    diffs = []
    for idx, x, y in cells:
        d = np.linalg.norm(patch_mean(cur, x, y) - patch_mean(prev, x, y))
        diffs.append((idx, d))
    med = np.median([d for _, d in diffs])
    return [(idx, d - med) for idx, d in diffs]
