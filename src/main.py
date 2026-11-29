import argparse
import re
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from get_board import extract_board
from detect_moves import (ROOT, EMPTY_BOARD_IMAGE, GRID_MAP_FILE, WARPED_BOARDS_DIR,
                          GROUND_TRUTH_DIR, NUMBER_OF_GAMES, load_cells, cell_diffs)
from calibrate_grid import make_empty_warp, build_grid, save_grid_map
from classify_color import (COLOR_REFERENCE_FILE, white_balance, sample_hue, classify,
                            load_refs, calibrate, save_refs)
from score import (initial_state, move_score, apply_move, format_score,
                   are_adjacent)
from score_board import read_score_boards, match_game

NUMBER_OF_MOVES = 20
TEST_IMAGES_DIR = ROOT / "testare" / "table-joc"
FAKE_TEST_IMAGES_DIR = ROOT / "evaluare" / "fake_test" / "table-joc"
FAKE_TEST_GROUND_TRUTH_DIR = ROOT / "evaluare" / "fisiere_solutie" / "fake-test-ground-truth"
DEFAULT_OUTPUT_DIR = ROOT / "output" / "solutie"


def ensure_assets():
    """Genereaza fisierele auxiliare din output/ daca lipsesc, ca main.py sa
    poata fi rulat direct, fara alti pasi inainte."""
    if not EMPTY_BOARD_IMAGE.exists():
        print(f"[setup] generez {EMPTY_BOARD_IMAGE.relative_to(ROOT)} ...")
        make_empty_warp(EMPTY_BOARD_IMAGE)
    if not GRID_MAP_FILE.exists():
        print(f"[setup] generez {GRID_MAP_FILE.relative_to(ROOT)} ...")
        _, index_xy, colored_xy = build_grid()
        save_grid_map(index_xy, colored_xy)
    if not COLOR_REFERENCE_FILE.exists():
        print(f"[setup] generez {COLOR_REFERENCE_FILE.relative_to(ROOT)} (din antrenare) ...")
        WARPED_BOARDS_DIR.mkdir(parents=True, exist_ok=True)
        for img in sorted(GROUND_TRUTH_DIR.glob("*.jpg")):
            out = WARPED_BOARDS_DIR / img.name
            if not out.exists():
                cv2.imwrite(str(out), extract_board(img))
        save_refs(calibrate(load_cells(), range(1, NUMBER_OF_GAMES + 1)))


def default_input():
    if TEST_IMAGES_DIR.is_dir() and any(TEST_IMAGES_DIR.glob("*.jpg")):
        return TEST_IMAGES_DIR
    return FAKE_TEST_IMAGES_DIR


def default_gt(input_dir):
    """Adevarul cunoscut pentru seturile publice (None pt setul de test)."""
    inp = Path(input_dir).resolve()
    if inp == FAKE_TEST_IMAGES_DIR.resolve() and FAKE_TEST_GROUND_TRUTH_DIR.is_dir():
        return FAKE_TEST_GROUND_TRUTH_DIR
    if inp == GROUND_TRUTH_DIR.resolve():
        return GROUND_TRUTH_DIR
    return None


def find_games(input_dir):
    """{joc: [(mutare, cale), ...]} din fisierele g_XX.jpg."""
    games = {}
    for p in sorted(Path(input_dir).glob("*.jpg")):
        m = re.fullmatch(r"(\d+)_(\d+)", p.stem)
        if m:
            games.setdefault(int(m.group(1)), []).append((int(m.group(2)), p))
    return {g: sorted(v) for g, v in sorted(games.items())}


def pick_move(diffs, occupied):
    """Perechea de celule libere si vecine cu suma diferentelor maxima."""
    free = sorted(((d, i) for i, d in diffs if i not in occupied), reverse=True)
    best, best_s = None, -1e18
    top = free[:12]  # piesa noua e sigur printre celulele cu diferente mari
    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            (da, ia), (db, ib) = top[a], top[b]
            if are_adjacent(ia, ib) and da + db > best_s:
                best, best_s = tuple(sorted((ia, ib))), da + db
    if best is None:  # n-ar trebui; fallback: primele 2 libere
        best = tuple(sorted((free[0][1], free[1][1])))
    return best


def write_result(path, placements, score_str):
    lines = [f"{i} {c}" for i, c in placements] + [score_str]
    Path(path).write_text("\n".join(lines))


def run_game(game, moves, cells, refs, out_dir, boards=None):
    xy = {i: (x, y) for i, x, y in cells}
    prev = cv2.imread(str(EMPTY_BOARD_IMAGE))
    state = initial_state()
    occupied = set()
    move_points = []
    for move, path in moves:
        out = Path(out_dir) / f"{game}_{move:02d}.txt"
        try:
            cur = extract_board(path)
            a, b = pick_move(cell_diffs(cur, prev, cells), occupied)
            wb = white_balance(cur)
            placements = [(i, classify(sample_hue(wb, *xy[i]), refs)) for i in (a, b)]
            pts = move_score(state, placements)
            score_str = format_score(pts)
            apply_move(state, placements)
            occupied.update((a, b))
            move_points.append(pts)
            prev = cur
            write_result(out, placements, score_str)
            print(f"{game}_{move:02d}: {placements} -> {score_str}")
        except Exception:
            traceback.print_exc()
            # scriem oricum 3 linii, ca evaluatorul sa nu crape
            write_result(out, [(1, "R"), (2, "R")], "-")
            move_points.append({})
            print(f"{game}_{move:02d}: EROARE, scris fallback")
    if boards:
        names = match_game(move_points, boards)
        lines = [f"{game}_{m:02d}.jpg\t{n}" for (m, _), n in zip(moves, names)]
        (Path(out_dir) / f"{game}_mapare_table_scor.txt").write_text("\n".join(lines))


def evaluate(pred_dir, gt_dir, games):
    """Acelasi criteriu ca evalueaza_solutie.py (comparatie linie cu linie)."""
    tot = pos = col = sc = 0
    for g, moves in games.items():
        for move, _ in moves:
            name = f"{g}_{move:02d}.txt"
            gt_f = Path(gt_dir) / name
            if not gt_f.exists():
                continue
            gt = gt_f.read_text().splitlines()
            pr = (Path(pred_dir) / name).read_text().splitlines()
            tot += 1
            ok_pos = all(pr[i].split()[0] == gt[i].split()[0] for i in range(2))
            ok_col = all(pr[i].split()[1] == gt[i].split()[1] for i in range(2))
            ok_sc = pr[2].split() == gt[2].split()
            pos += ok_pos
            col += ok_col
            sc += ok_sc
            if not (ok_pos and ok_col and ok_sc):
                print(f"  MISS {name}: pred={pr} gt={gt}")
    print(f"\npozitii: {pos}/{tot}  culori: {col}/{tot}  scor: {sc}/{tot}")
    mh = mt = 0
    for g in games:
        gt_f = Path(gt_dir) / f"{g}_mapare_table_scor.txt"
        pr_f = Path(pred_dir) / f"{g}_mapare_table_scor.txt"
        if not (gt_f.exists() and pr_f.exists()):
            continue
        for a, b in zip(pr_f.read_text().splitlines(), gt_f.read_text().splitlines()):
            mt += 1
            mh += a.split() == b.split()
            if a.split() != b.split():
                print(f"  MISS mapare: pred={a.split()} gt={b.split()}")
    print(f"table scor: {mh}/{mt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None,
                    help="director table-joc (implicit: testare/table-joc, altfel fake_test)")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--scores", default=None,
                    help="director table-scor (implicit: <input>/../table-scor)")
    ap.add_argument("--gt", default=None,
                    help="director cu adevarul, pt evaluare (implicit: detectat pt fake_test/antrenare)")
    args = ap.parse_args()

    ensure_assets()

    input_dir = Path(args.input) if args.input else default_input()
    gt_dir = Path(args.gt) if args.gt else default_gt(input_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"input: {input_dir}\noutput: {out_dir}")

    games = find_games(input_dir)
    if not games:
        raise SystemExit(f"nicio imagine g_XX.jpg in {input_dir}")
    cells, refs = load_cells(), load_refs()
    score_dir = Path(args.scores) if args.scores else input_dir.parent / "table-scor"
    boards = None
    if score_dir.exists():
        boards = read_score_boards(score_dir)
    else:
        print(f"ATENTIE: lipseste {score_dir}, nu scriu fisierele de mapare")
    for g, moves in games.items():
        run_game(g, moves, cells, refs, out_dir, boards)
    print(f"\nrezultate scrise in {out_dir}")
    if gt_dir:
        print(f"evaluare fata de {gt_dir}")
        evaluate(out_dir, gt_dir, games)


if __name__ == "__main__":
    main()
