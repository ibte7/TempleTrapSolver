from collections import namedtuple
import heapq, time

# Side labels
SIDE_I = "I"; SIDE_II = "II"; SIDE_III = "III"; SIDE_IV = "IV"
State = namedtuple("State", ["board", "board_rot", "pawn_pos", "pawn_lvl"])

# Tiles
TILES = {
    "A": {"top": {SIDE_I, SIDE_II}, "gnd": set(), "hole": False, "stair": False},
    "B": {"top": {SIDE_I, SIDE_II}, "gnd": set(), "hole": False, "stair": False},
    "C": {"top": {SIDE_II, SIDE_IV}, "gnd": set(), "hole": False, "stair": False},
    "D": {"top": {SIDE_IV}, "gnd": {SIDE_II}, "hole": True, "stair": True},
    "E": {"top": {SIDE_IV}, "gnd": {SIDE_II}, "hole": True, "stair": True},
    "F": {"top": set(), "gnd": {SIDE_I, SIDE_II}, "hole": True, "stair": False},
    "G": {"top": set(), "gnd": {SIDE_I, SIDE_II}, "hole": True, "stair": False},
    "H": {"top": set(), "gnd": {SIDE_I, SIDE_II}, "hole": True, "stair": False},
    " ": {"top": set(), "gnd": set(), "hole": False, "stair": False},
}

# rotation mapping
ROT_MAP = {
    0: {SIDE_I: SIDE_I, SIDE_II: SIDE_II, SIDE_III: SIDE_III, SIDE_IV: SIDE_IV},
    90: {SIDE_I: SIDE_II, SIDE_II: SIDE_III, SIDE_III: SIDE_IV, SIDE_IV: SIDE_I},
    180: {SIDE_I: SIDE_III, SIDE_II: SIDE_IV, SIDE_III: SIDE_I, SIDE_IV: SIDE_II},
    270: {SIDE_I: SIDE_IV, SIDE_II: SIDE_I, SIDE_III: SIDE_II, SIDE_IV: SIDE_III},
}

def rotate_sides(sides, rotation):
    if rotation == 0:
        return set(sides)
    mapping = ROT_MAP[rotation]
    return {mapping[s] for s in sides}

def tile_props(state, idx):
    tile = state.board[idx]
    if tile == " ":
        return TILES[" "]
    rot = state.board_rot[idx]
    base = TILES[tile]
    return {
        "top": rotate_sides(base["top"], rot),
        "gnd": rotate_sides(base["gnd"], rot),
        "hole": base["hole"],
        "stair": base["stair"],
    }

def manhattan(a, b):
    r1,c1 = divmod(a,3); r2,c2 = divmod(b,3)
    return abs(r1-r2) + abs(c1-c2)

def is_goal(state):
    if state.pawn_pos != 0: return False
    props = tile_props(state, 0)
    if state.pawn_lvl == "TOP":
        return SIDE_IV in props["top"]
    return SIDE_IV in props["gnd"]

def heuristic(state):
    h = manhattan(state.pawn_pos, 0) # Manhattan distance to exit
    return h 

def expand_states(state):
    out = []
    board, board_rot, pawn_pos, pawn_lvl = state
    curr_props = tile_props(state, pawn_pos)
    on_hole = curr_props["hole"]

    # Slide (only allowed if pawn is on a tile with hole)
    if on_hole:
        try:
            blank = board.index(" ")
        except ValueError:
            blank = -1
        if blank != -1:
            br, bc = divmod(blank, 3)
            neighbors = [(-1,0,"Slide down"),(1,0,"Slide up"),
                         (0,-1,"Slide right"),(0,1,"Slide left")]
            for dr, dc, desc in neighbors:
                r,c = br+dr, bc+dc
                if 0<=r<3 and 0<=c<3:
                    tile_idx = r*3 + c
                    if tile_idx == pawn_pos:
                        continue  # strict tile lock
                    nb = list(board); nr = list(board_rot)
                    nb[blank], nb[tile_idx] = nb[tile_idx], " "
                    nr[blank], nr[tile_idx] = nr[tile_idx], 0
                    out.append((State(tuple(nb), tuple(nr), pawn_pos, pawn_lvl), 1,
                                f"{desc}: tile {tile_idx} -> blank {blank}"))

    # Pawn moves (cost 1)
    lvl_key = "gnd" if pawn_lvl == "GND" else "top"
    opens = curr_props[lvl_key]
    pr,pc = divmod(pawn_pos,3)
    moves = [(-1,0,SIDE_I,SIDE_III,"Pawn Up"),(1,0,SIDE_III,SIDE_I,"Pawn Down"),
             (0,-1,SIDE_IV,SIDE_II,"Pawn Left"),(0,1,SIDE_II,SIDE_IV,"Pawn Right")]
    for dr,dc,sc,sn,desc in moves:
        nr,nc = pr+dr, pc+dc
        if 0<=nr<3 and 0<=nc<3:
            nidx = nr*3+nc
            if board[nidx] == " ": continue
            neighbor_props = tile_props(state, nidx)
            if sc in opens and sn in neighbor_props[lvl_key]:
                out.append((State(board, board_rot, nidx, pawn_lvl), 1, f"{desc} ({pawn_pos}->{nidx})"))

    # Stairs (cost 0)
    if curr_props["stair"]:
        new_lvl = "TOP" if pawn_lvl == "GND" else "GND"
        out.append((State(board, board_rot, pawn_pos, new_lvl), 0, f"Use stairs at {pawn_pos} -> {new_lvl}"))

    return out

def print_board(board, pawn_pos, board_rot=None):
    for r in range(3):
        cells = []
        for c in range(3):
            idx = r*3 + c
            tile = board[idx]
            rot = board_rot[idx] if board_rot is not None else 0
            display = tile if tile != " " else "·"
            if idx == pawn_pos:
                cells.append(f"[{display}{'' if tile==' ' else f'({rot})'}]")
            else:
                cells.append(f" {display}{'' if tile==' ' else f'({rot})'} ")
        print(" ".join(cells))
    print()

def steps_visualisation(path, initial_state):
    print("Initial board: (pawn shown in [] brackets)")
    print_board(initial_state.board, initial_state.pawn_pos, initial_state.board_rot)
    total_cost = 0
    for i,(action,cost,state) in enumerate(path, start=1):
        print(f"Step {i}: {action}  (cost {cost})")
        print_board(state.board, state.pawn_pos, state.board_rot)
        total_cost += cost
    print(f"Total cost: {total_cost}\n")

def solve(puzzle_name, bmap, rotmap, pawn_start, time_limit=30):
    print(f"\nSolving {puzzle_name}:\n")
    board = [" "]*9; rot = [0]*9
    for i,t in bmap.items(): board[i]=t
    for i,r in rotmap.items(): rot[i]=r
    start_state = State(tuple(board), tuple(rot), pawn_start, "GND")

    start_time = time.time()
    pq = [(heuristic(start_state), 0, start_state, [])]
    seen = {}
    nodes = 0

    while pq and time.time()-start_time < time_limit:
        f,g,state,path = heapq.heappop(pq)
        nodes += 1

        if is_goal(state):
            final_path = path + [("Pawn Exit at 0", 1, state)]
            steps_visualisation(final_path, start_state)
            print(f"Solved {puzzle_name} in {nodes} nodes, time {time.time()-start_time:.3f}s\n")
            return

        key = (state.board, state.board_rot, state.pawn_pos, state.pawn_lvl)
        if key in seen and seen[key] <= g:
            continue
        seen[key] = g

        for ns,c,action in expand_states(state):
            ng = g + c
            new_key = (ns.board, ns.board_rot, ns.pawn_pos, ns.pawn_lvl)
            if new_key in seen and seen[new_key] <= ng:
                continue
            heapq.heappush(pq, (ng + heuristic(ns), ng, ns, path + [(action, c, ns)]))

    print("No solution found (timeout or exhausted).")

# Main run with some examples
if __name__ == "__main__":
    # Level 6 (Fig 5)
    puzzle_1_map = {
        0: "G", 1: "H", 2: "E",
        3: "D", 4: "F",
        6: "A", 7: "B", 8: "C",
    }
    puzzle_1_rot = {
        0: 180, 1: 90, 2: 180,
        3: 0, 4: 0,
        6: 180, 7: 270, 8: 90,
    }
    puzzle_1_pawn = 2
    # Level 17 (Fig 7)
    puzzle_17_map = {
        0: "G", 1: "F", 2: "E",
        3: "A", 4: "B", 5: "C",
        6: "H",         8: "D",
    }
    puzzle_17_rot = {
        0: 180, 1: 90, 2: 270,
        3: 180, 4: 90, 5: 90,
        6: 0,         8: 90,
    }
    puzzle_17_pawn = 6 

    # Level 50 (Fig 9)
    puzzle_25_map = {
        0: "C", 1: "G", 2: "B",
        3: "E", 4: "F",
        6: "H", 7: "A", 8: "D",
    }
    puzzle_25_rot = {
        0: 90, 1: 90, 2: 180,
        3: 0, 4: 270, 
        6: 0, 7: 0, 8: 180
    }
    puzzle_25_pawn = 3


    # Level 28 (Fig 9)
    puzzle_28_map = {
        0: "B", 1: "D", 2: "F",
        3: "A", 4: "E", 5: "G",
        6: "H", 7: "C",
    }
    puzzle_28_rot = {
        0: 90, 1: 0, 2: 180,
        3: 0, 4: 0,  5:180,
        6: 0, 7: 90,
    }
    puzzle_28_pawn = 5  

    solve("Puzzle 6", puzzle_1_map, puzzle_1_rot, puzzle_1_pawn, time_limit=20)

    # Uncomment below to solve any of the following levels
    
    #solve("Puzzle 17", puzzle_17_map, puzzle_17_rot, puzzle_17_pawn, time_limit=20)
    #solve("Puzzle 50", puzzle_25_map, puzzle_25_rot, puzzle_25_pawn, time_limit=20)
    #solve("Puzzle 28", puzzle_28_map, puzzle_28_rot, puzzle_28_pawn, time_limit=20)
