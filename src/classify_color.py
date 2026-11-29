import cv2
import numpy as np
import json
import argparse
from pathlib import Path

from detect_moves import (ROOT, WARPED_BOARDS_DIR, EMPTY_BOARD_IMAGE, GROUND_TRUTH_DIR,
                          load_cells, detect_move, NUMBER_OF_GAMES, NUMBER_OF_MOVES)

COLOR_REFERENCE_FILE = ROOT / "output" / "color_ref.json"
COLOR_LETTERS = ["R", "G", "O", "B", "Y", "P"]
HUE_DISK_RADIUS = 22    # raza discului
MIN_BRIGHTNESS = 120   # elimina piesa neagra si tendinta de lumina albastruie (ugh)
MIN_SATURATION = 50    # param pt white balance
SYMBOL_WINDOW_SIZES = (36, 42, 30)
SYMBOL_BRIGHTNESS_THRESHOLD = 100   # thresh
SYMBOL_MIN_AREA = 150
DISK_OFFSETS_Y, DISK_OFFSETS_X = np.mgrid[-HUE_DISK_RADIUS:HUE_DISK_RADIUS + 1,
                                          -HUE_DISK_RADIUS:HUE_DISK_RADIUS + 1]
DISK_MASK = (DISK_OFFSETS_X ** 2 + DISK_OFFSETS_Y ** 2) <= HUE_DISK_RADIUS * HUE_DISK_RADIUS
HUE_SMOOTHING_KERNEL = np.exp(-0.5 * (np.arange(-8, 9) / 3.0) ** 2)
WHITE_BALANCE_REFERENCE_COLOR = None

def hue_dist(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)

# caut hue dominant ca sa vad unde se afla celula mea (care din cele 6 culori)
def dominant_hue(hsv_px):
    sel = hsv_px[(hsv_px[:, 2] > MIN_BRIGHTNESS) & (hsv_px[:, 1] > MIN_SATURATION)]
    if len(sel) == 0:
        return None
    hist = np.bincount(sel[:, 0].astype(int), weights=sel[:, 1] ** 2,
                       minlength=180)[:180]
    k = len(HUE_SMOOTHING_KERNEL) // 2
    sm = np.convolve(np.concatenate([hist[-k:], hist, hist[:k]]), HUE_SMOOTHING_KERNEL, "valid")
    return float(np.argmax(sm))

# schimbam in hsv - e mai usor de citit si detectat corect
def window_to_hsv(img, x, y, r):
    pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    return cv2.cvtColor(pad[y:y + 2 * r + 1, x:x + 2 * r + 1], cv2.COLOR_BGR2HSV)


def symbol_mask(hsv, min_area=SYMBOL_MIN_AREA):
    n = hsv.shape[0]
    mask = (hsv[:, :, 2] > SYMBOL_BRIGHTNESS_THRESHOLD).astype(np.uint8)
    cnt, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best, bestd = None, 1e18
    for i in range(1, cnt):
        x0, y0, w, h, area = st[i]
        if x0 == 0 or y0 == 0 or x0 + w >= n or y0 + h >= n or area < min_area:
            continue
        d = np.hypot(cen[i][0] - n // 2, cen[i][1] - n // 2)
        if d < bestd:
            best, bestd = i, d
    return None if best is None else (lab == best)

# labeluiesc culoarea
def sample_hue(img, x, y):
    x, y = int(round(x)), int(round(y))
    for w in SYMBOL_WINDOW_SIZES:
        hsv = window_to_hsv(img, x, y, w)
        m = symbol_mask(hsv)
        if m is not None:
            h = dominant_hue(hsv[m].astype(np.float64))
            if h is not None:
                return h
    hsv = window_to_hsv(img, x, y, HUE_DISK_RADIUS)[DISK_MASK].astype(np.float64)
    h = dominant_hue(hsv)
    return h if h is not None else 0.0

# mediana (ca sa nu iau in considerare bucati irelevante
def board_background_median(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 90)
    return np.median(img[m], axis=0).astype(np.float64)

# ne jucam cu white balance
def white_balance(img):
    global WHITE_BALANCE_REFERENCE_COLOR
    if WHITE_BALANCE_REFERENCE_COLOR is None:
        WHITE_BALANCE_REFERENCE_COLOR = board_background_median(cv2.imread(str(EMPTY_BOARD_IMAGE)))
    med = board_background_median(img)
    gain = WHITE_BALANCE_REFERENCE_COLOR / np.maximum(med, 1.0)
    clip = med >= 245
    if clip.any() and (~clip).any():
        gain[clip] = np.minimum(gain[clip], gain[~clip].mean())
    return np.clip(img * gain, 0, 255).astype(np.uint8)


#preprocesare
def load_board(path):
    return white_balance(cv2.imread(str(path)))
def board_path(game, move):
    return WARPED_BOARDS_DIR / f"{game}_{move:02d}.jpg"


def truth_placements(game, move):
    txt = GROUND_TRUTH_DIR / f"{game}_{move:02d}.txt"
    lines = [ln.strip() for ln in txt.read_text().splitlines() if ln.strip()]
    out = []
    for ln in lines[:2]:
        parts = ln.split()
        out.append((int(parts[0]), parts[1]))
    return out

def cell_xy(cells):
    return {idx: (x, y) for idx, x, y in cells}

def circ_mean(hues):
    ang = np.asarray(hues) * np.pi / 90.0  # 0..180 -> 0..2pi
    m = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    return float((m * 90.0 / np.pi) % 180)

# clasificarea: unde se afla hue ul mediu pt fiecare din cele 6 piese
def calibrate(cells, games):
    xy = cell_xy(cells)
    acc = {c: [] for c in COLOR_LETTERS}
    for g in games:
        for m in range(1, NUMBER_OF_MOVES + 1):
            img = load_board(board_path(g, m))
            for idx, letter in truth_placements(g, m):
                x, y = xy[idx]
                acc[letter].append(sample_hue(img, x, y))
    refs = {}
    for c, vals in acc.items():
        if vals:
            refs[c] = circ_mean(vals)
    return refs


def save_refs(refs):
    COLOR_REFERENCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"space": "HSV-hue", "disk_r": HUE_DISK_RADIUS,
               "v_min": MIN_BRIGHTNESS, "s_min": MIN_SATURATION,
               "centroids": {c: round(refs[c], 2) for c in refs}}
    COLOR_REFERENCE_FILE.write_text(json.dumps(payload, indent=2))

def load_refs():
    data = json.loads(COLOR_REFERENCE_FILE.read_text())
    return {c: float(v) for c, v in data["centroids"].items()}

def classify(hue, refs):
    best, bestd = None, 1e18
    for c, ref in refs.items():
        d = hue_dist(hue, ref)
        if d < bestd:
            best, bestd = c, d
    return best

def margin(hue, refs, truth):
    other = min(hue_dist(hue, r) for c, r in refs.items() if c != truth)
    return other - hue_dist(hue, refs[truth])

def evaluate(cells, train_games, test_games, verbose=False):
    refs = calibrate(cells, train_games)
    xy = cell_xy(cells)
    tot = hit = 0
    margins = []
    for g in test_games:
        for m in range(1, NUMBER_OF_MOVES + 1):
            img = load_board(board_path(g, m))
            for idx, letter in truth_placements(g, m):
                x, y = xy[idx]
                hue = sample_hue(img, x, y)
                pred = classify(hue, refs)
                margins.append(margin(hue, refs, letter))
                tot += 1
                if pred == letter:
                    hit += 1
                elif verbose:
                    print(f"  MISS {g}_{m:02d} cell {idx}: pred={pred} truth={letter}")
    if margins:
        print(f"  marja minima (hue): {min(margins):.1f}")
    return hit, tot, refs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loo", action="store_true", help="leave-one-game-out")
    args = ap.parse_args()

    cells = load_cells()
    all_games = list(range(1, NUMBER_OF_GAMES + 1))

    if args.loo:
        tot = hit = 0
        for test_g in all_games:
            train = [g for g in all_games if g != test_g]
            h, t, _ = evaluate(cells, train, [test_g], verbose=True)
            print(f"joc {test_g} (antrenat pe restul): {h}/{t} = {h / t:.1%}")
            hit += h
            tot += t
        print(f"\nLOO total: {hit}/{tot} = {hit / tot:.1%}")
        return

    # calibrare pe tot + evaluare pe tot; salvam centroizii pt reutilizare
    hit, tot, refs = evaluate(cells, all_games, all_games, verbose=True)
    save_refs(refs)
    print(f"\nculori corecte: {hit}/{tot} = {hit / tot:.1%}")
    print(f"centroizi salvati: {COLOR_REFERENCE_FILE}")


if __name__ == "__main__":
    main()
