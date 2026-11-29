from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COLOR_ORDER = ["R", "G", "O", "B", "Y", "P"]
MAX_SCORE = 18
FIRST_COLUMN_X, COLUMN_SPACING_X = 672.0, 119.0
FIRST_ROW_Y, ROW_SPACING_Y = 2430.0, 106.3
ZERO_ROW_EXTRA_OFFSET_Y = 12.0
RESIZE_SCALE = 0.5
PATCH_HALF_SIZE = 28

def cell_features(path):
    im = cv2.imread(str(path))
    if im is None:
        raise ValueError(f"nu pot citi {path}")
    im = cv2.resize(im, None, fx=RESIZE_SCALE, fy=RESIZE_SCALE, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0),
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    feats = np.zeros((MAX_SCORE + 1, 6, 3), np.float32)
    for r in range(MAX_SCORE + 1):
        y = (FIRST_ROW_Y - (r - 1) * ROW_SPACING_Y
             + (ZERO_ROW_EXTRA_OFFSET_Y if r == 0 else 0)) * RESIZE_SCALE
        for c in range(6):
            x = (FIRST_COLUMN_X + c * COLUMN_SPACING_X) * RESIZE_SCALE
            patch = lab[int(y - PATCH_HALF_SIZE):int(y + PATCH_HALF_SIZE),
                        int(x - PATCH_HALF_SIZE):int(x + PATCH_HALF_SIZE)]
            feats[r, c] = patch.reshape(-1, 3).mean(axis=0)
    return feats

def read_score_boards(score_dir):
    paths = sorted(Path(score_dir).glob("*.jpg"))
    if not paths:
        raise SystemExit(f"nicio imagine in {score_dir}")
    feats = np.stack([cell_features(p) for p in paths])
    bg = np.median(feats, axis=0)
    d = feats - bg
    dev = np.sqrt(d[..., 1] ** 2 + d[..., 2] ** 2)   # doar cromatica (a, b)
    rows = dev.argmax(axis=1)                        # (n, 6)
    return {p.name: tuple(int(v) for v in rows[i]) for i, p in enumerate(paths)}

def add_score(total, pts):
    out = list(total)
    for c, v in pts.items():
        k = COLOR_ORDER.index(c)
        out[k] = min(MAX_SCORE, out[k] + v)
    return out

def match_board(vector, boards):
    v = np.array(vector)
    best = min(boards.items(), key=lambda kv: (np.abs(np.array(kv[1]) - v).sum(), kv[0]))
    return best[0]

def match_game(move_points, boards):
    totals = [[0] * 6, [0] * 6]
    known = set(boards.values())
    out = []
    p = 0
    for pts in move_points:
        cand = add_score(totals[p], pts)
        other = add_score(totals[1 - p], pts)
        if tuple(cand) not in known and tuple(other) in known:
            p = 1 - p
            cand = other
        totals[p] = cand
        out.append(match_board(cand, boards))
        p = 1 - p
    return out

def parse_score(line):
    pts = {}
    for t in line.split():
        if t != "-":
            pts[t[-1]] = int(t[:-1])
    return pts

def check(truth_dir, score_dir, games):
    boards = read_score_boards(score_dir)
    hit = tot = 0
    for g in games:
        mp = Path(truth_dir) / f"{g}_mapare_table_scor.txt"
        if not mp.exists():
            continue
        truth = [ln.split()[1] for ln in mp.read_text().splitlines() if ln.strip()]
        pts = [parse_score((Path(truth_dir) / f"{g}_{m:02d}.txt").read_text().splitlines()[2])
               for m in range(1, len(truth) + 1)]
        pred = match_game(pts, boards)
        for m, (a, b) in enumerate(zip(pred, truth), 1):
            tot += 1
            hit += a == b
            if a != b:
                print(f"  MISS {g}_{m:02d}: pred={a} {boards[a]} truth={b} {boards[b]}")
    print(f"potriviri corecte: {hit}/{tot}")

if __name__ == "__main__":
    check(ROOT / "antrenare" / "table-joc", ROOT / "antrenare" / "table-scor", range(1, 6))
    check(ROOT / "evaluare" / "fisiere_solutie" / "fake-test-ground-truth",
          ROOT / "evaluare" / "fake_test" / "table-scor", [1])
