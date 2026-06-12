"""
╔══════════════════════════════════════════════════════════╗
║              LIVE PUZZLE — OpenCV + MediaPipe            ║
║  Pinch to capture · Drag tiles with pinch gesture        ║
╚══════════════════════════════════════════════════════════╝
"""

import cv2
import mediapipe as mp
import numpy as np
import random
import time
import math
from collections import deque

# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
WINDOW_W, WINDOW_H = 1280, 720
GRID               = 3          # 3×3 puzzle
PUZZLE_SIZE        = 480        # puzzle board pixel size
TILE_GAP           = 4          # gap between tiles
PINCH_THRESHOLD    = 0.045      # normalised distance for pinch
ANIM_SPEED         = 0.18       # 0–1, higher = faster snap

# Colours  (BGR)
C_BG         = (15, 15, 25)
C_PANEL      = (25, 28, 45)
C_ACCENT     = (0, 200, 255)
C_ACCENT2    = (180, 80, 255)
C_TEXT       = (230, 230, 255)
C_SUBTEXT    = (130, 140, 170)
C_TILE_BG    = (40, 44, 68)
C_EMPTY      = (20, 22, 35)
C_CORRECT    = (0, 220, 120)
C_WRONG      = (60, 80, 120)
C_PINCH_ON   = (0, 255, 180)
C_PINCH_OFF  = (100, 120, 160)
C_CELEBRATE  = [(0,215,255),(0,160,255),(255,100,180),(255,200,0),(0,255,160)]


# ──────────────────────────────────────────────
#  UTILITY
# ──────────────────────────────────────────────
def lerp(a, b, t): return a + (b - a) * t
def clamp(v, lo, hi): return max(lo, min(hi, v))
def dist2d(p, q): return math.hypot(p[0]-q[0], p[1]-q[1])

def rounded_rect(img, x, y, w, h, r, color, thickness=-1, alpha=1.0):
    x, y, w, h, r = int(x), int(y), int(w), int(h), int(r)
    r = max(0, min(r, w // 2, h // 2))   # clamp radius so it can't exceed half side
    overlay = img.copy()
    cv2.rectangle(overlay, (x+r, y), (x+w-r, y+h), color, thickness)
    cv2.rectangle(overlay, (x, y+r), (x+w, y+h-r), color, thickness)
    for cx, cy in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
        cv2.circle(overlay, (int(cx), int(cy)), r, color, thickness)
    if alpha < 1.0:
        cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    else:
        np.copyto(img, overlay)

def draw_text_centered(img, text, cx, cy, font_scale, color, thickness=1):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)
    cv2.putText(img, text, (cx - tw//2, cy + th//2),
                cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thickness, cv2.LINE_AA)


# ──────────────────────────────────────────────
#  PUZZLE STATE
# ──────────────────────────────────────────────
class Puzzle:
    EMPTY = GRID * GRID - 1   # tile index that is "blank"

    def __init__(self, source_image):
        self.source  = source_image          # full captured frame (resized)
        self.grid    = list(range(GRID * GRID))
        self.solved_grid = list(range(GRID * GRID))
        self.tile_size   = (PUZZLE_SIZE - TILE_GAP*(GRID+1)) // GRID
        self._build_tiles()
        self._shuffle()

        # animated positions  [row, col] as floats
        self.anim_pos   = [[float(i//GRID), float(i%GRID)] for i in range(GRID*GRID)]
        self.selected   = None   # index of tile being dragged
        self.drag_offset= (0, 0)

    def _build_tiles(self):
        """Slice source image into GRID×GRID tiles."""
        ts = self.tile_size
        h, w = self.source.shape[:2]
        self.tiles = []
        for idx in range(GRID * GRID):
            if idx == self.EMPTY:
                self.tiles.append(None)
                continue
            r, c = idx // GRID, idx % GRID
            y0 = int(r / GRID * h); y1 = int((r+1) / GRID * h)
            x0 = int(c / GRID * w); x1 = int((c+1) / GRID * w)
            tile = cv2.resize(self.source[y0:y1, x0:x1], (ts, ts))
            # subtle border
            cv2.rectangle(tile, (0,0),(ts-1,ts-1),(200,200,220),1)
            self.tiles.append(tile)

    def _shuffle(self):
        """Shuffle with guaranteed solvability via random valid moves."""
        pos = list(range(GRID * GRID))
        empty = self.EMPTY
        prev = -1
        for _ in range(500):
            r, c   = empty // GRID, empty % GRID
            neighbors = []
            if r > 0: neighbors.append(empty - GRID)
            if r < GRID-1: neighbors.append(empty + GRID)
            if c > 0: neighbors.append(empty - 1)
            if c < GRID-1: neighbors.append(empty + 1)
            move = random.choice([n for n in neighbors if n != prev] or neighbors)
            pos[empty], pos[move] = pos[move], pos[empty]
            prev, empty = empty, move
        self.grid = pos

    def empty_pos(self):
        return self.grid.index(self.EMPTY)

    def can_move(self, tile_grid_idx):
        ep = self.empty_pos()
        er, ec = ep // GRID, ep % GRID
        tr, tc = tile_grid_idx // GRID, tile_grid_idx % GRID
        return (abs(er-tr) + abs(ec-tc)) == 1

    def move_tile(self, tile_grid_idx):
        """Swap tile with empty neighbour. Returns True if move happened."""
        if not self.can_move(tile_grid_idx):
            return False
        ep = self.empty_pos()
        self.grid[ep], self.grid[tile_grid_idx] = \
            self.grid[tile_grid_idx], self.grid[ep]
        return True

    def is_solved(self):
        return self.grid == self.solved_grid

    def completion(self):
        return sum(1 for i, v in enumerate(self.grid) if v == i) / (GRID*GRID)

    def update_anim(self):
        for grid_pos, tile_val in enumerate(self.grid):
            tr, tc = grid_pos // GRID, grid_pos % GRID
            ar, ac = self.anim_pos[tile_val]
            self.anim_pos[tile_val][0] = lerp(ar, tr, ANIM_SPEED)
            self.anim_pos[tile_val][1] = lerp(ac, tc, ANIM_SPEED)

    def board_origin(self, canvas_w, canvas_h):
        """Top-left corner of puzzle board on canvas."""
        ox = (canvas_w - PUZZLE_SIZE) // 2 + 60
        oy = (canvas_h - PUZZLE_SIZE) // 2
        return ox, oy

    def grid_to_pixel(self, row, col, ox, oy):
        ts = self.tile_size
        x = int(ox + TILE_GAP + col * (ts + TILE_GAP))
        y = int(oy + TILE_GAP + row * (ts + TILE_GAP))
        return x, y

    def pixel_to_grid(self, px, py, ox, oy):
        ts = self.tile_size
        col = (px - ox - TILE_GAP) // (ts + TILE_GAP)
        row = (py - oy - TILE_GAP) // (ts + TILE_GAP)
        if 0 <= row < GRID and 0 <= col < GRID:
            return int(row) * GRID + int(col)
        return None


# ──────────────────────────────────────────────
#  PARTICLES
# ──────────────────────────────────────────────
class Particle:
    def __init__(self, x, y, color):
        angle = random.uniform(0, 2*math.pi)
        speed = random.uniform(2, 8)
        self.x, self.y = float(x), float(y)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.color = color
        self.life  = 1.0
        self.decay = random.uniform(0.015, 0.035)
        self.size  = random.randint(3, 7)

    def update(self):
        self.x += self.vx; self.y += self.vy
        self.vy += 0.2   # gravity
        self.life -= self.decay
        return self.life > 0

    def draw(self, img):
        a = int(self.life * 255)
        col = tuple(min(255, int(c)) for c in self.color)
        cv2.circle(img, (int(self.x), int(self.y)), self.size, col, -1, cv2.LINE_AA)


class ParticleSystem:
    def __init__(self):
        self.particles = []

    def burst(self, x, y, n=30, colors=None):
        palette = colors or C_CELEBRATE
        for _ in range(n):
            self.particles.append(Particle(x, y, random.choice(palette)))

    def update_draw(self, img):
        self.particles = [p for p in self.particles if p.update()]
        for p in self.particles:
            p.draw(img)


# ──────────────────────────────────────────────
#  HAND TRACKER
# ──────────────────────────────────────────────
class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands    = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        self.pinching   = False
        self.pinch_pt   = None   # (x, y) in pixel space
        self.pinch_just = False  # rising edge

    def process(self, frame):
        """Returns annotated frame, hand landmarks."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        prev_pinch = self.pinching
        self.pinching = False
        self.pinch_just = False
        self.pinch_pt   = None

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0].landmark
            h, w = frame.shape[:2]
            thumb_tip = np.array([lm[4].x, lm[4].y])
            index_tip = np.array([lm[8].x, lm[8].y])
            d = np.linalg.norm(thumb_tip - index_tip)
            mid = ((thumb_tip + index_tip) / 2)
            px, py = int(mid[0]*w), int(mid[1]*h)

            if d < PINCH_THRESHOLD:
                self.pinching = True
                self.pinch_pt = (px, py)
                if not prev_pinch:
                    self.pinch_just = True

            # Draw skeleton
            mp.solutions.drawing_utils.draw_landmarks(
                frame, result.multi_hand_landmarks[0],
                self.mp_hands.HAND_CONNECTIONS,
                mp.solutions.drawing_utils.DrawingSpec(color=(80,180,255), thickness=2, circle_radius=3),
                mp.solutions.drawing_utils.DrawingSpec(color=(200,200,255), thickness=1)
            )
            # Pinch indicator
            color = C_PINCH_ON if self.pinching else C_PINCH_OFF
            cv2.circle(frame, (int(thumb_tip[0]*w), int(thumb_tip[1]*h)), 10, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(index_tip[0]*w), int(index_tip[1]*h)), 10, color, -1, cv2.LINE_AA)
            if self.pinching:
                cv2.line(frame, (int(thumb_tip[0]*w), int(thumb_tip[1]*h)),
                         (int(index_tip[0]*w), int(index_tip[1]*h)), C_PINCH_ON, 2, cv2.LINE_AA)

        return frame


# ──────────────────────────────────────────────
#  UI RENDERER
# ──────────────────────────────────────────────
class UIRenderer:
    def __init__(self):
        self.fps_buf     = deque(maxlen=30)
        self.last_time   = time.time()
        self.celebrate   = False
        self.cel_timer   = 0.0
        self.cel_wave    = 0.0

    def tick_fps(self):
        now = time.time()
        self.fps_buf.append(1.0 / max(now - self.last_time, 1e-6))
        self.last_time = now
        return sum(self.fps_buf) / len(self.fps_buf)

    def draw_left_panel(self, canvas, fps, completion, state, pinching):
        pw = 240
        # panel background
        rounded_rect(canvas, 12, 12, pw, WINDOW_H-24, 18, C_PANEL, -1)
        rounded_rect(canvas, 12, 12, pw, WINDOW_H-24, 18, C_ACCENT, 1)

        y = 50
        # Title
        draw_text_centered(canvas, "LIVE", 12+pw//2, y, 1.1, C_ACCENT, 2); y += 36
        draw_text_centered(canvas, "PUZZLE", 12+pw//2, y, 1.1, C_ACCENT2, 2); y += 50

        # FPS
        cv2.putText(canvas, f"FPS  {fps:5.1f}", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_SUBTEXT, 1, cv2.LINE_AA); y += 30

        # Completion bar
        cv2.putText(canvas, "COMPLETION", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_SUBTEXT, 1, cv2.LINE_AA); y += 20
        bw = pw - 40
        rounded_rect(canvas, 30, y, bw, 14, 7, C_TILE_BG, -1)
        fill = int(bw * completion)
        if fill > 14:
            col = C_CORRECT if completion >= 1.0 else C_ACCENT
            rounded_rect(canvas, 30, y, fill, 14, 7, col, -1)
        pct = int(completion * 100)
        draw_text_centered(canvas, f"{pct}%", 30+pw//2-20, y+7, 0.5, C_TEXT, 1)
        y += 35

        # State badge
        badge_color = C_CORRECT if state == "SOLVED" else (C_ACCENT if state == "PLAYING" else C_ACCENT2)
        rounded_rect(canvas, 30, y, pw-40, 28, 8, badge_color, -1, alpha=0.25)
        rounded_rect(canvas, 30, y, pw-40, 28, 8, badge_color, 1)
        draw_text_centered(canvas, state, 30+(pw-40)//2, y+14, 0.6, badge_color, 2)
        y += 50

        # Instructions
        cv2.putText(canvas, "HOW TO PLAY", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_ACCENT, 1, cv2.LINE_AA); y += 22
        tips = [
            "Pinch  →  grab frame",
            "Pinch tile  →  slide it",
            "Slide to empty space",
            "Complete 3×3 puzzle",
            "",
            "CONTROLS",
            "Q / ESC  →  quit",
            "R        →  reshuffle",
            "SPACE   →  new photo",
        ]
        for tip in tips:
            col = C_ACCENT if tip in ("CONTROLS","HOW TO PLAY") else C_SUBTEXT
            cv2.putText(canvas, tip, (28, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
            y += 20

        # Pinch indicator dot
        y = WINDOW_H - 70
        pcol = C_PINCH_ON if pinching else C_PINCH_OFF
        cv2.circle(canvas, (30+pw//2, y), 14, pcol, -1, cv2.LINE_AA)
        draw_text_centered(canvas, "PINCH" if pinching else "OPEN",
                           30+pw//2, y+30, 0.45, pcol, 1)

    def draw_puzzle(self, canvas, puzzle, drag_xy=None):
        ox, oy = puzzle.board_origin(WINDOW_W, WINDOW_H)
        ts = puzzle.tile_size

        # Board shadow / background
        rounded_rect(canvas, ox-8, oy-8, PUZZLE_SIZE+16, PUZZLE_SIZE+16, 14, (5,5,15), -1)
        rounded_rect(canvas, ox, oy, PUZZLE_SIZE, PUZZLE_SIZE, 10, C_TILE_BG, -1)

        puzzle.update_anim()

        # Draw tiles in z-order: non-selected first, then selected on top
        order = sorted(range(GRID*GRID),
                       key=lambda v: 1 if v == puzzle.selected else 0)

        for tile_val in order:
            if tile_val == puzzle.EMPTY:
                # Draw empty slot
                ep = puzzle.grid.index(puzzle.EMPTY)
                er, ec = ep // GRID, ep % GRID
                ex, ey = puzzle.grid_to_pixel(er, ec, ox, oy)
                rounded_rect(canvas, ex, ey, ts, ts, 6, C_EMPTY, -1)
                # dashed border hint
                for i in range(0, ts, 12):
                    cv2.line(canvas, (ex+i, ey), (min(ex+i+6, ex+ts), ey), (50,60,90), 1)
                    cv2.line(canvas, (ex, ey+i), (ex, min(ey+i+6, ey+ts)), (50,60,90), 1)
                continue

            ar, ac = puzzle.anim_pos[tile_val]
            if tile_val == puzzle.selected and drag_xy:
                px, py = int(drag_xy[0]), int(drag_xy[1])
            else:
                _px, _py = puzzle.grid_to_pixel(ar, ac, ox, oy)
                px, py = int(_px), int(_py)

            tile_img = puzzle.tiles[tile_val]
            if tile_img is None:
                continue

            # Correct position glow
            grid_pos = puzzle.grid.index(tile_val)
            is_correct = (tile_val == grid_pos)
            if is_correct:
                rounded_rect(canvas, px-2, py-2, ts+4, ts+4, 8, C_CORRECT, -1, alpha=0.15)

            # Paste tile
            if tile_val == puzzle.selected:
                # Scale up slightly when dragging
                big = cv2.resize(tile_img, (ts+8, ts+8))
                x1, y1 = px-4, py-4
                x2, y2 = x1+ts+8, y1+ts+8
                x1c, y1c = max(0,x1), max(0,y1)
                x2c, y2c = min(WINDOW_W,x2), min(WINDOW_H,y2)
                bx1, by1 = x1c-x1, y1c-y1
                bx2, by2 = bx1+(x2c-x1c), by1+(y2c-y1c)
                if bx2>bx1 and by2>by1:
                    canvas[y1c:y2c, x1c:x2c] = big[by1:by2, bx1:bx2]
                    rounded_rect(canvas, x1c, y1c, x2c-x1c, y2c-y1c, 6, C_ACCENT, 2)
            else:
                x1, y1 = int(px), int(py)
                x2, y2 = x1+ts, y1+ts
                x1c, y1c = max(0,x1), max(0,y1)
                x2c, y2c = min(WINDOW_W,x2), min(WINDOW_H,y2)
                bx1, by1 = x1c-x1, y1c-y1
                bx2, by2 = bx1+(x2c-x1c), by1+(y2c-y1c)
                if bx2>bx1 and by2>by1:
                    canvas[y1c:y2c, x1c:x2c] = tile_img[by1:by2, bx1:bx2]
                border_col = C_CORRECT if is_correct else (60, 70, 100)
                border_w   = 2 if is_correct else 1
                rounded_rect(canvas, x1, y1, ts, ts, 4, border_col, border_w)

    def draw_celebrate(self, canvas, t):
        msg = "PUZZLE SOLVED!"
        # Animated glow title
        scale = 1.6 + 0.08 * math.sin(t * 4)
        alpha = 0.7 + 0.3 * math.sin(t * 3)
        col = C_CELEBRATE[int(t * 3) % len(C_CELEBRATE)]
        draw_text_centered(canvas, msg, WINDOW_W//2 + 60, WINDOW_H//2,
                           scale, col, 3)
        draw_text_centered(canvas, "Press SPACE for new puzzle",
                           WINDOW_W//2 + 60, WINDOW_H//2 + 55, 0.7, C_TEXT, 1)

    def draw_capture_prompt(self, canvas, pinching):
        cx, cy = WINDOW_W//2 + 60, WINDOW_H//2
        rounded_rect(canvas, cx-200, cy-70, 400, 140, 18, C_PANEL, -1, alpha=0.85)
        rounded_rect(canvas, cx-200, cy-70, 400, 140, 18, C_ACCENT2, 2)
        draw_text_centered(canvas, "PINCH TO CAPTURE", cx, cy-25, 0.8, C_ACCENT2, 2)
        draw_text_centered(canvas, "or press SPACE", cx, cy+15, 0.55, C_SUBTEXT, 1)
        draw_text_centered(canvas, "Show your scene to camera", cx, cy+42, 0.5, C_SUBTEXT, 1)

    def draw_webcam_preview(self, canvas, frame, ox, oy):
        """Tiny live feed in corner."""
        pw, ph = 200, 112
        resized = cv2.resize(frame, (pw, ph))
        x1, y1 = WINDOW_W - pw - 20, WINDOW_H - ph - 20
        rounded_rect(canvas, x1-3, y1-3, pw+6, ph+6, 6, C_PANEL, -1)
        canvas[y1:y1+ph, x1:x1+pw] = resized
        cv2.putText(canvas, "LIVE", (x1+6, y1+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_ACCENT, 1, cv2.LINE_AA)


# ──────────────────────────────────────────────
#  MAIN APP
# ──────────────────────────────────────────────
def run():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check camera connection.")
        return

    tracker   = HandTracker()
    ui        = UIRenderer()
    particles = ParticleSystem()

    puzzle    = None
    state     = "CAPTURE"   # CAPTURE | PLAYING | SOLVED
    drag_grid_pos = None     # grid index of tile being dragged
    drag_px   = None

    cv2.namedWindow("Live Puzzle", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Live Puzzle", WINDOW_W, WINDOW_H)

    start_time = time.time()
    cel_timer  = 0.0

    print("╔════════════════════════════════════╗")
    print("║        LIVE PUZZLE — Ready!         ║")
    print("╠════════════════════════════════════╣")
    print("║  Pinch to capture the webcam frame  ║")
    print("║  Then solve the 3×3 sliding puzzle  ║")
    print("║  Q / ESC  →  quit                  ║")
    print("║  R        →  reshuffle              ║")
    print("║  SPACE    →  new capture            ║")
    print("╚════════════════════════════════════╝")

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            break

        raw_frame = cv2.flip(raw_frame, 1)
        frame = tracker.process(raw_frame.copy())

        pinch   = tracker.pinching
        pinch_j = tracker.pinch_just
        ppt     = tracker.pinch_pt   # pixel on webcam feed

        # Map pinch point from webcam coords to canvas
        cam_h, cam_w = frame.shape[:2]
        if ppt:
            cx = int(ppt[0] / cam_w * WINDOW_W)
            cy = int(ppt[1] / cam_h * WINDOW_H)
            canvas_pinch = (cx, cy)
        else:
            canvas_pinch = None

        # ── Build canvas ──
        canvas = np.full((WINDOW_H, WINDOW_W, 3), C_BG, dtype=np.uint8)

        # Webcam as right-side wallpaper (dimmed)
        cam_bg = cv2.resize(frame, (WINDOW_W - 265, WINDOW_H))
        cam_bg = cv2.addWeighted(cam_bg, 0.18, np.full_like(cam_bg, C_BG), 0.82, 0)
        canvas[:, 265:] = cam_bg

        fps = ui.tick_fps()
        completion = puzzle.completion() if puzzle else 0.0

        # ────────────────────────────────────
        #  STATE: CAPTURE
        # ────────────────────────────────────
        if state == "CAPTURE":
            ui.draw_webcam_preview(canvas, frame, 0, 0)
            ui.draw_capture_prompt(canvas, pinch)

            if pinch_j or False:   # pinch to capture
                captured = cv2.resize(raw_frame, (PUZZLE_SIZE, PUZZLE_SIZE))
                puzzle = Puzzle(captured)
                state  = "PLAYING"
                particles.burst(WINDOW_W//2+60, WINDOW_H//2, 40)

        # ────────────────────────────────────
        #  STATE: PLAYING
        # ────────────────────────────────────
        elif state in ("PLAYING", "SOLVED"):
            ox, oy = puzzle.board_origin(WINDOW_W, WINDOW_H)

            if state == "PLAYING":
                # Pinch pressed: pick up tile
                if pinch_j and canvas_pinch:
                    gp = puzzle.pixel_to_grid(canvas_pinch[0], canvas_pinch[1], ox, oy)
                    if gp is not None and puzzle.grid[gp] != puzzle.EMPTY:
                        if puzzle.can_move(gp):
                            puzzle.selected = puzzle.grid[gp]
                            drag_grid_pos   = gp
                            drag_px = canvas_pinch

                # Pinch held: drag
                if pinch and puzzle.selected is not None and canvas_pinch:
                    drag_px = canvas_pinch

                # Pinch released: drop tile
                if not pinch and puzzle.selected is not None:
                    drop = puzzle.pixel_to_grid(
                        drag_px[0], drag_px[1], ox, oy) if drag_px else drag_grid_pos
                    if drop is not None and drop == puzzle.empty_pos():
                        puzzle.move_tile(drag_grid_pos)
                        particles.burst(drag_px[0], drag_px[1], 8,
                                        colors=[C_ACCENT, C_ACCENT2])
                    puzzle.selected   = None
                    drag_grid_pos     = None

                if puzzle.is_solved():
                    state = "SOLVED"
                    cel_timer = 0.0
                    for _ in range(6):
                        bx = random.randint(ox, ox+PUZZLE_SIZE)
                        by = random.randint(oy, oy+PUZZLE_SIZE)
                        particles.burst(bx, by, 50)

            # Draw puzzle board
            ui.draw_puzzle(canvas, puzzle,
                           drag_xy=drag_px if puzzle and puzzle.selected else None)

            particles.update_draw(canvas)

            if state == "SOLVED":
                cel_timer += 1/60
                ui.draw_celebrate(canvas, cel_timer)
                if int(cel_timer * 3) % 2 == 0 and cel_timer < 4:
                    bx = random.randint(ox, ox+PUZZLE_SIZE)
                    by = random.randint(oy, oy+PUZZLE_SIZE)
                    particles.burst(bx, by, 8)

        # ── Left panel (always on top) ──
        ui.draw_left_panel(canvas, fps, completion, state, pinch)

        # Pinch cursor on canvas
        if canvas_pinch:
            col = C_PINCH_ON if pinch else (80, 100, 140)
            cv2.circle(canvas, canvas_pinch, 16, col, 2, cv2.LINE_AA)
            cv2.circle(canvas, canvas_pinch, 4, col, -1, cv2.LINE_AA)

        cv2.imshow("Live Puzzle", canvas)

        # ── Key handling ──
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):   # Q or ESC
            break
        elif key == ord(' '):       # Space → new capture
            puzzle = None
            state  = "CAPTURE"
        elif key == ord('r') and puzzle:   # R → reshuffle
            puzzle._shuffle()
            puzzle.anim_pos = [[float(i//GRID), float(i%GRID)]
                               for i in range(GRID*GRID)]
            state = "PLAYING"

    cap.release()
    cv2.destroyAllWindows()
    print("Goodbye!")


if __name__ == "__main__":
    run()