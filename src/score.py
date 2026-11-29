from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUND_TRUTH_DIR = ROOT / "antrenare" / "table-joc"

CELLS_PER_ROW = [6, 7, 8, 9, 10, 11, 10, 9, 8, 7, 6]
PRINTED_START_CELLS = {
    (0, 0): "R", (0, 5): "G",
    (5, 0): "P", (5, 10): "B",
    (10, 0): "Y", (10, 5): "O",
}
COLOR_ORDER = ["R", "G", "O", "B", "Y", "P"]
HEX_NEIGHBOR_DIRECTIONS = [(2, 0), (-2, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]


def build_hex_coordinates():
    index_to_hex, printed_hex = {}, {}
    nxt = 1
    for r, n in enumerate(CELLS_PER_ROW):
        for col in range(n):
            q = 2 * col - (n - 1)
            if (r, col) in PRINTED_START_CELLS:
                printed_hex[(q, r)] = PRINTED_START_CELLS[(r, col)]
            else:
                index_to_hex[nxt] = (q, r)
                nxt += 1
    assert nxt - 1 == 85
    return index_to_hex, printed_hex


INDEX_TO_HEX, PRINTED_HEX = build_hex_coordinates()
HEX_TO_INDEX = {qr: i for i, qr in INDEX_TO_HEX.items()}


def are_adjacent(a, b):
    (qa, ra), (qb, rb) = INDEX_TO_HEX[a], INDEX_TO_HEX[b]
    return (qb - qa, rb - ra) in HEX_NEIGHBOR_DIRECTIONS

def initial_state():
    return dict(PRINTED_HEX)

def segment_score(state, idx, color):
    q, r = INDEX_TO_HEX[idx]
    total = 0
    for dq, dr in HEX_NEIGHBOR_DIRECTIONS:
        cq, cr = q + dq, r + dr
        while state.get((cq, cr)) == color:
            total += 1
            cq, cr = cq + dq, cr + dr
    return total

def move_score(state, placements):
    pts = {}
    for idx, color in placements:
        s = segment_score(state, idx, color)
        if s:
            pts[color] = pts.get(color, 0) + s
    return pts

def apply_move(state, placements):
    for idx, color in placements:
        state[INDEX_TO_HEX[idx]] = color

def format_score(pts):
    s = " ".join(f"{pts[c]}{c}" for c in COLOR_ORDER if pts.get(c))
    return s if s else "-"

def read_truth(path):
    lines = [ln.strip() for ln in Path(path).read_text().splitlines()]
    placements = [(int(ln.split()[0]), ln.split()[1]) for ln in lines[:2]]
    score_line = lines[2] if len(lines) > 2 else ""
    return placements, score_line

def check_dir(truth_dir, games, n_moves=20, verbose=True):
    hit = tot = 0
    for g in games:
        state = initial_state()
        for m in range(1, n_moves + 1):
            f = Path(truth_dir) / f"{g}_{m:02d}.txt"
            if not f.exists():
                break
            placements, truth = read_truth(f)
            a, b = placements[0][0], placements[1][0]
            if not are_adjacent(a, b):
                print(f"  ATENTIE {g}_{m:02d}: celulele {a},{b} nu sunt vecine")
            pred = format_score(move_score(state, placements))
            apply_move(state, placements)
            tot += 1
            if pred.split() == truth.split():
                hit += 1
            elif verbose:
                print(f"  MISS {g}_{m:02d} {placements}: pred=[{pred}] truth=[{truth}]")
    return hit, tot

def main():
    h, t = check_dir(GROUND_TRUTH_DIR, range(1, 6))
    print(f"antrenare: scor corect {h}/{t} = {h / t:.1%}")
    fake = ROOT / "evaluare" / "fisiere_solutie" / "fake-test-ground-truth"
    if fake.exists():
        h, t = check_dir(fake, [1])
        print(f"fake-test: scor corect {h}/{t} = {h / t:.1%}")

if __name__ == "__main__":
    main()
