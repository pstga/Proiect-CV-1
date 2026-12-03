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
