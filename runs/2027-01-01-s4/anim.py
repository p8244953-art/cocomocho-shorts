"""Original Eng Fact animations for 2027-01-01-s4 (why bullet-train viaducts have long walls: noise barriers).
Illustrations, not footage (Commons API answered 429 to every download this evening).
a1 (16 s): side view of an elevated bullet-train viaduct; a long row of grey 1 m concrete panels, 2 m tall, runs along the edge;
           a white bullet train races past behind them (only its upper half shows above the wall); slow camera push-in.
a2 (9 s):  cross-section (end view) of the viaduct: train on the deck, a wall on each side; sound waves from the wheels
           spread out, hit the walls and bounce back, so the ground beside the viaduct stays quiet.
a3 (8 s):  urban stretch: the wall is 2 m concrete + 1 m see-through panel on top; houses below; the train shows through the top."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
# BGR
SKY_T = (205, 150, 80); SKY_B = (245, 225, 200)
CONC = (175, 178, 180); CONC_D = (140, 143, 146); CONC_L = (205, 208, 210)
TRAIN = (248, 248, 246); STRIPE = (170, 90, 20); WIN = (70, 45, 30)
GRASS = (70, 140, 90); GRASS_D = (50, 110, 70)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def lerp(a, b, k): return a + (b - a) * k
def keys(t, pts):
    if t <= pts[0][0]: return pts[0][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t <= t1: return lerp(v0, v1, ease((t - t0) / (t1 - t0)))
    return pts[-1][1]
def grad(top, bottom, h, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.ascontiguousarray(np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).astype(np.uint8))
def zoom(img, z, cx=0.5, cy=0.5):
    if z <= 1.001: return img
    M = cv2.getRotationMatrix2D((W * cx, H * cy), 0, z)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

rng = np.random.default_rng(11)
CLOUDS = [(rng.uniform(-300, 1400), rng.uniform(150, 700), rng.uniform(60, 130)) for _ in range(8)]
TREES = [(rng.uniform(0, 2200), rng.uniform(40, 80)) for _ in range(26)]
SKY = grad(SKY_T, SKY_B, 1200)

# ---------------------------------------------------------------- side view
RAIL = 1235      # rail level (top of deck)
WALL = 120       # 2 m = 120 px  (1 m = 60 px)
DECK_B = 1380    # bottom of deck girder
GROUND = 1760

def side_bg(t, pan):
    img = np.empty((H, W, 3), np.uint8)
    img[:1200] = SKY
    img[1200:] = GRASS
    for cx, cy, r in CLOUDS:
        x = (cx + 14 * t) % 1700 - 300
        for dx, dy, k in ((0, 0, 1), (r * .8, 12, .8), (-r * .8, 15, .75), (r * .3, -r * .35, .8)):
            cv2.ellipse(img, (int(x + dx), int(cy + dy)), (int(r * k * 1.4), int(r * k * .7)), 0, 0, 360, (252, 250, 248), -1, cv2.LINE_AA)
    # far hills + tree line (parallax)
    cv2.fillPoly(img, [np.array([[0, 1130], [200, 1080], [420, 1110], [700, 1060], [900, 1100], [1080, 1075], [1080, 1220], [0, 1220]], np.int32)], (140, 160, 130), cv2.LINE_AA)
    for tx, r in TREES:
        x = (tx - pan * 0.3) % 2200 - 100
        cv2.circle(img, (int(x), int(1190 - r * .4)), int(r), (60, 120, 70), -1, cv2.LINE_AA)
    img[1200:] = np.where(np.arange(1200, H)[:, None, None] < 1220, (80, 150, 100), img[1200:])
    # field rows
    for i, y in enumerate(range(1450, H, 60)):
        cv2.line(img, (0, y), (W, y + 8), GRASS_D, 6, cv2.LINE_AA)
    return img

def viaduct(img, pan, piers=True):
    # deck girder
    cv2.rectangle(img, (0, RAIL), (W, DECK_B), CONC, -1)
    cv2.rectangle(img, (0, RAIL), (W, RAIL + 14), CONC_L, -1)
    cv2.rectangle(img, (0, DECK_B - 18), (W, DECK_B), CONC_D, -1)
    # span joints every 40 m-ish and piers
    for k in range(-1, 5):
        x = int(k * 420 - (pan % 420)) + 200
        cv2.line(img, (x, RAIL), (x, DECK_B), CONC_D, 3)
        if piers:
            cv2.fillPoly(img, [np.array([[x - 55, DECK_B], [x + 55, DECK_B], [x + 45, GROUND], [x - 45, GROUND]], np.int32)], CONC, cv2.LINE_AA)
            cv2.rectangle(img, (x - 75, DECK_B), (x + 75, DECK_B + 40), CONC_D, -1)
            cv2.line(img, (x + 30, DECK_B + 40), (x + 26, GROUND), CONC_D, 8)

def train(img, x_nose, y_rail=RAIL, length=4200):
    """bullet train facing left, nose at x_nose, on rail y_rail. Drawn full; the wall is painted over it later."""
    top = y_rail - 225; bot = y_rail - 20
    x_end = x_nose + length
    # body
    cv2.rectangle(img, (int(x_nose + 260), top), (int(x_end), bot), TRAIN, -1)
    # long nose
    nose = np.array([[x_nose + 260, top], [x_nose + 120, top + 40], [x_nose + 30, top + 120], [x_nose, bot - 30], [x_nose + 10, bot], [x_nose + 260, bot]], np.int32)
    cv2.fillPoly(img, [nose], TRAIN, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[x_nose + 235, top + 22], [x_nose + 140, top + 48], [x_nose + 95, top + 85], [x_nose + 235, top + 85]], np.int32)], WIN, cv2.LINE_AA)
    # stripe and windows
    cv2.line(img, (int(x_nose + 20), bot - 52), (int(x_end), bot - 52), STRIPE, 14, cv2.LINE_AA)
    cv2.line(img, (int(x_nose + 60), bot - 30), (int(x_end), bot - 30), (40, 160, 230), 6, cv2.LINE_AA)
    for cx in range(int(x_nose + 330), int(x_end - 40), 70):
        if -100 < cx < W + 100: cv2.rectangle(img, (cx, top + 40), (cx + 44, top + 88), WIN, -1)
    for cx in range(int(x_nose + 900), int(x_end), 900):
        if -50 < cx < W + 50: cv2.line(img, (cx, top + 5), (cx, bot), (200, 200, 200), 4)
    # pantograph
    px = x_nose + 1400
    if -100 < px < W + 100:
        cv2.line(img, (int(px), top), (int(px + 40), top - 60), (60, 60, 60), 5, cv2.LINE_AA)
        cv2.line(img, (int(px + 10), top - 60), (int(px + 80), top - 60), (60, 60, 60), 5, cv2.LINE_AA)
    # overhead wire
    cv2.line(img, (0, top - 62), (W, top - 62), (50, 50, 50), 2, cv2.LINE_AA)

def masts(img, pan):
    top = RAIL - 330
    for k in range(-1, 5):
        x = int(k * 420 - (pan % 420)) + 390
        cv2.rectangle(img, (x - 8, top - 30), (x + 8, RAIL), (120, 120, 125), -1)
        cv2.line(img, (x, top - 20), (x - 90, top - 20), (120, 120, 125), 6)

def wall(img, pan, glass=False, glow=0.0):
    """row of 1 m wide, 2 m tall precast panels on the near edge; optional 1 m see-through panel on top."""
    y0 = RAIL - WALL
    if glass:
        g0 = y0 - 60
        roi = img[g0:y0].astype(np.float32)
        tint = np.array((230, 215, 190), np.float32)
        img[g0:y0] = (roi * 0.72 + tint * 0.28).astype(np.uint8)
        cv2.line(img, (0, g0), (W, g0), (150, 150, 150), 5)
    cv2.rectangle(img, (0, y0), (W, RAIL + 6), CONC_L, -1)
    off = pan % 60
    for x in np.arange(-off, W + 60, 60):
        cv2.line(img, (int(x), y0), (int(x), RAIL + 6), CONC_D, 3)
        if glass: cv2.line(img, (int(x), y0 - 60), (int(x), y0), (140, 140, 140), 3)
    cv2.rectangle(img, (0, y0), (W, y0 + 10), (225, 228, 230), -1)
    if glow > 0:
        lay = img.copy(); cv2.rectangle(lay, (0, y0 - (60 if glass else 0)), (W, RAIL + 6), (0, 215, 255), -1)
        cv2.addWeighted(lay, 0.35 * glow, img, 1 - 0.35 * glow, 0, img)

def speed_lines(img, t):
    for i in range(10):
        y = RAIL - 200 + i * 17
        x = int((-t * 2600 + i * 310) % 1400) - 200
        cv2.line(img, (x, y), (x + 160, y), (235, 235, 235), 3, cv2.LINE_AA)

def a1():
    w = writer('a1'); T = 16
    for f in range(T * FPS):
        t = f / FPS; pan = 0
        img = side_bg(t, pan)
        viaduct(img, pan)
        # train loop: every 5.5 s a new train; at t=0 the nose is already on screen
        cyc = (t + 0.55) % 5.5
        x_nose = 1100 - cyc * 1100
        masts(img, pan)
        train(img, x_nose)
        wall(img, pan, glow=ease(min(1, max(0, (t - 0.3) / 0.6))) * (1 - ease(max(0, (t - 3.5) / 0.8))))
        if cyc < 4.5: speed_lines(img, t)
        z = keys(t, [(0, 1.9), (4, 1.6), (9, 1.4), (13, 1.7), (16, 1.9)])
        img = zoom(img, z, 0.5, 0.63)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

def house(img, x, y, wd, ht, col, roof):
    cv2.rectangle(img, (x, y - ht), (x + wd, y), col, -1)
    cv2.fillPoly(img, [np.array([[x - 15, y - ht], [x + wd // 2, y - ht - 70], [x + wd + 15, y - ht]], np.int32)], roof, cv2.LINE_AA)
    for wx in range(x + 20, x + wd - 30, 60):
        for wy in range(y - ht + 25, y - 40, 70): cv2.rectangle(img, (wx, wy), (wx + 30, wy + 35), (120, 170, 220), -1)

def a3():
    w = writer("a3"); T = 12
    for f in range(T * FPS):
        t = f / FPS; pan = 0
        img = side_bg(t, pan)
        # city skyline behind
        for i, (x, h) in enumerate([(0, 300), (140, 420), (300, 260), (430, 380), (620, 330), (780, 450), (930, 300)]):
            cv2.rectangle(img, (x, 1200 - h), (x + 130, 1220), (150 + 8 * (i % 3), 140, 135), -1)
        viaduct(img, pan)
        masts(img, pan)
        x_nose = 1150 - ((t + 0.9) % 9) * 700
        train(img, x_nose)
        wall(img, pan, glass=True, glow=ease(min(1, max(0, (t - 0.6) / 0.6))) * (1 - ease(max(0, (t - 3.2) / 0.8))))
        speed_lines(img, t)
        # houses right below the viaduct, near the camera
        house(img, 60, 1800, 300, 260, (190, 215, 235), (60, 70, 150))
        house(img, 700, 1830, 330, 300, (210, 225, 200), (70, 90, 140))
        img = zoom(img, keys(t, [(0, 1.7), (8, 1.45)]), 0.5, 0.68)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ---------------------------------------------------------------- cross-section
def a2():
    w = writer('a2'); T = 9
    DY = 980                           # deck top
    L, R = 190, 890                    # wall inner faces
    WH = 190                           # 2 m wall height here
    for f in range(T * FPS):
        t = f / FPS
        img = np.empty((H, W, 3), np.uint8); img[:1200] = SKY; img[1200:] = GRASS
        cv2.rectangle(img, (0, 1500), (W, H), GRASS_D, -1)
        # pier and box girder
        cv2.fillPoly(img, [np.array([[440, 1120], [640, 1120], [620, 1500], [460, 1500]], np.int32)], CONC, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([[150, DY], [930, DY], [930, DY + 40], [760, 1120], [320, 1120], [150, DY + 40]], np.int32)], CONC, cv2.LINE_AA)
        cv2.rectangle(img, (150, DY), (930, DY + 14), CONC_L, -1)
        # walls
        for x0 in (L - 40, R):
            cv2.rectangle(img, (x0, DY - WH), (x0 + 40, DY), CONC_L, -1)
            cv2.rectangle(img, (x0, DY - WH), (x0 + 40, DY), CONC_D, 3)
        # train end view on the left track
        tx0, tx1 = 250, 530
        cv2.rectangle(img, (tx0, DY - 360), (tx1, DY - 30), TRAIN, -1, cv2.LINE_AA)
        cv2.ellipse(img, ((tx0 + tx1) // 2, DY - 360), ((tx1 - tx0) // 2, 60), 0, 180, 360, TRAIN, -1, cv2.LINE_AA)
        cv2.rectangle(img, (tx0 + 30, DY - 330), (tx1 - 30, DY - 250), WIN, -1)
        cv2.line(img, (tx0, DY - 90), (tx1, DY - 90), STRIPE, 14)
        for wx in (tx0 + 40, tx1 - 60): cv2.rectangle(img, (wx, DY - 40), (wx + 20, DY - 5), (50, 50, 50), -1)
        # second (empty) track
        for rx in (620, 800): cv2.rectangle(img, (rx, DY - 12), (rx + 18, DY), (80, 80, 80), -1)
        # sound rings from the wheels, blocked and reflected by the walls
        lay = np.zeros((H, W, 3), np.uint8)
        src = ((tx0 + tx1) // 2, DY - 20)
        for i in range(6):
            r = ((t * 260 + i * 110) % 660) + 20
            a = 1 - r / 680
            col = (40, 60, int(230 * a + 25))
            cv2.circle(lay, src, int(r), col, 8, cv2.LINE_AA)
            # reflection from the left wall (mirror source) inside the deck only
            ms = (2 * L - src[0], src[1])
            if r > src[0] - L: cv2.circle(lay, ms, int(r), (0, int(170 * a), int(250 * a)), 5, cv2.LINE_AA)
        # keep rings only inside the walls, or above the wall tops (the shadow beyond each wall stays quiet)
        yy, xx = np.mgrid[0:H, 0:W]
        keep = (xx > L) & (xx < R) & (yy < DY)
        topL = (L - 40, DY - WH); topR = (R + 40, DY - WH)
        def above(p):  # points above the line from the source through the wall top
            return (yy - src[1]) * (p[0] - src[0]) - (xx - src[0]) * (p[1] - src[1])
        keep |= (xx <= L) & (above(topL) > 0)
        keep |= (xx >= R) & (above(topR) < 0)
        lay[~keep] = 0
        m = (lay.max(axis=2) > 0)[:, :, None]
        img = np.where(m, (img * 0.35 + lay * 0.65).astype(np.uint8), img)
        # quiet houses both sides on the ground
        house(img, 10, 1560, 150, 180, (190, 215, 235), (60, 70, 150))
        house(img, 920, 1560, 150, 180, (210, 225, 200), (70, 90, 140))
        img = zoom(img, keys(t, [(0, 1.15), (9, 1.3)]), 0.5, 0.52)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['a1', 'a2', 'a3']): globals()[name](); print('ok', name)
