'''
detectarea mutarilor; ne folosim de diff dintre mutarea k-1 si mutarea k (stiu ca voi avea mutari consecutive din joc
asa ca imi permit sa fac asta)
'''
import cv2
import numpy as np
import json
import argparse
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

# label uim mutarea
def detect_move(game, move, cells):
    cur_path = WARPED_BOARDS_DIR / f"{game}_{move:02d}.jpg"
    cur = cv2.imread(str(cur_path))
    if cur is None:
        raise SystemExit(f"lipseste {cur_path}")
    if move == 1:
        prev = cv2.imread(str(EMPTY_BOARD_IMAGE))
        if prev is None:
            raise SystemExit(f"lipseste {EMPTY_BOARD_IMAGE} (ruleaza calibrate_grid.py)")
    else:
        prev = cv2.imread(str(WARPED_BOARDS_DIR / f"{game}_{move - 1:02d}.jpg"))
    diffs = cell_diffs(cur, prev, cells)
    diffs.sort(key=lambda t: t[1], reverse=True)
    top2 = sorted(idx for idx, _ in diffs[:2])
    return top2, diffs

def truth_cells(game, move):
    txt = GROUND_TRUTH_DIR / f"{game}_{move:02d}.txt"
    lines = [ln.strip() for ln in txt.read_text().splitlines() if ln.strip()]
    out = []
    for ln in lines[:2]:
        out.append(int(ln.split()[0]))
    return sorted(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", type=int, default=None, help="doar acest joc, verbose")
    args = ap.parse_args()

    cells = load_cells()
    games = [args.game] if args.game else range(1, NUMBER_OF_GAMES + 1)

    tot_moves = tot_cells = 0
    hit_moves = hit_cells = 0
    for g in games:
        for m in range(1, NUMBER_OF_MOVES + 1):
            pred, diffs = detect_move(g, m, cells)
            truth = truth_cells(g, m)
            inter = len(set(pred) & set(truth))
            tot_moves += 1
            tot_cells += 2
            hit_cells += inter
            if set(pred) == set(truth):
                hit_moves += 1
            if args.game:
                mark = "OK " if set(pred) == set(truth) else "XX "
                margin = diffs[1][1] - diffs[2][1]  # cat de clar e al 2-lea fata de al 3-lea
                print(f"{mark}{g}_{m:02d}  pred={pred}  truth={truth}  "
                      f"(+{inter}/2)  margin={margin:5.1f}")

    print(f"\ncelule corecte: {hit_cells}/{tot_cells} = {hit_cells / tot_cells:.1%}")
    print(f"mutari complet corecte: {hit_moves}/{tot_moves} = {hit_moves / tot_moves:.1%}")


if __name__ == "__main__":
    main()
