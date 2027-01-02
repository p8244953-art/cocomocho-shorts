"""Original Eng Fact animations for 2027-01-02-s1 (why a ship's bridge has 'wings' sticking out to both sides: bridge wings).
Illustrations, not footage (Commons API answered with an error page to every request this morning).
a1 (12 s): front view of a big container ship bobbing at sea; the wheelhouse on top of the tower has long wings that reach
           out to the very edge of the hull on both sides; the wings light up yellow; slow push-in.
a2 (14 s): top view: the ship slides sideways towards the quay; from the wing tip a yellow sight cone runs down the ship's
           side to the fenders and the gap; later a mooring rope goes out to a bollard.
a3 (10 s): close-up of the right wing: a small officer stands at the tip, a dashed yellow line drops straight down along
           the hull to the water (SOLAS: the ship's side must be visible from the bridge wing)."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
# BGR colours
SKY_T = (190, 130, 60); SKY_B = (240, 215, 180)
SEA_T = (150, 95, 30); SEA_B = (95, 55, 15)
HULL = (50, 45, 160); HULL_D = (35, 30, 120); HULL_TOP = (70, 70, 80)
WHITE_S = (240, 240, 238); WHITE_D = (200, 200, 198); WIN = (90, 60, 35)
CONT = [(40, 120, 200), (160, 90, 40), (60, 150, 60), (40, 60, 180), (170, 170, 60), (120, 60, 140), (50, 160, 220)]
YEL = (0, 215, 255)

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
    M = np.float32([[z, 0, W / 2 - z * cx * W], [0, z, H / 2 - z * cy * H]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

rng = np.random.default_rng(7)
CLOUDS = [(rng.uniform(-200, 1300), rng.uniform(120, 520), rng.uniform(50, 110)) for _ in range(7)]
SKY = grad(SKY_T, SKY_B, 1400)
WL = 1380          # waterline in the front view
SEA = grad(SEA_T, SEA_B, H - WL)

# ---------------------------------------------------------------- front view
def sea_front(t):
    img = np.empty((H, W, 3), np.uint8); img[:WL] = SKY[:WL]; img[WL:] = SEA
    for cx, cy, r in CLOUDS:
        x = (cx + 10 * t) % 1500 - 200
        for dx, dy, k in ((0, 0, 1), (r * .8, 10, .8), (-r * .8, 14, .75), (r * .3, -r * .35, .8)):
            cv2.ellipse(img, (int(x + dx), int(cy + dy)), (int(r * k * 1.4), int(r * k * .7)), 0, 0, 360, (250, 248, 246), -1, cv2.LINE_AA)
    # far horizon line
    cv2.line(img, (0, WL), (W, WL), (170, 120, 60), 3)
    return img

def waves(img, t, y0=WL, rows=14):
    for i in range(rows):
        y = y0 + 12 + i * (i + 6) * 2.2
        amp = 4 + i * 0.9; ph = t * (1.8 + i * 0.08) + i
        pts = np.array([[x, y + amp * math.sin(x / (60 + i * 8) + ph)] for x in range(-20, W + 40, 20)], np.int32)
        cv2.polylines(img, [pts], False, (210, 170, 110) if i % 2 else (180, 130, 70), 2 + i // 5, cv2.LINE_AA)

def ship_front(img, bob, roll, glow=0.0, officer=False, dash=0.0, t=0.0):
    """Container ship seen from ahead. Beam 90..990 px (61.3 m ~ 900 px)."""
    bob = int(round(bob)); lay = np.zeros_like(img); mask = np.zeros(img.shape[:2], np.uint8)
    L, R = 90, 990; deck = 1010; keel = 1700
    def P(pts): return np.array([[x, y + bob] for x, y in pts], np.int32)
    # hull: wide at deck, slightly flared, stem in the middle
    hull = P([[L, deck], [R, deck], [R - 30, WL + 60], [W // 2 + 80, keel], [W // 2 - 80, keel], [L + 30, WL + 60]])
    cv2.fillPoly(lay, [hull], HULL_TOP, cv2.LINE_AA); cv2.fillPoly(mask, [hull], 255)
    cv2.fillPoly(lay, [P([[L + 8, deck + 40], [R - 8, deck + 40], [R - 30, WL + 60], [W // 2 + 80, keel], [W // 2 - 80, keel], [L + 30, WL + 60]])], HULL, cv2.LINE_AA)
    cv2.line(lay, (W // 2, deck + bob + 40), (W // 2, keel + bob), HULL_D, 10, cv2.LINE_AA)       # stem
    cv2.fillPoly(lay, [P([[L + 30, WL + 60], [R - 30, WL + 60], [W // 2 + 80, keel], [W // 2 - 80, keel]])], (40, 30, 90), cv2.LINE_AA)
    # container stacks across the beam in front of the tower
    cw, ch = 64, 46
    for col in range(14):
        x0 = L + 4 + col * cw
        hgt = 5 if 3 <= col <= 10 else 4
        for r in range(hgt):
            y1 = deck - r * ch + bob
            c = CONT[(col * 3 + r * 5) % len(CONT)]
            cv2.rectangle(lay, (x0, y1 - ch + 3), (x0 + cw - 4, y1), c, -1)
            cv2.rectangle(lay, (x0, y1 - ch + 3), (x0 + cw - 4, y1), tuple(int(v * .7) for v in c), 2)
            for k in range(1, 4): cv2.line(lay, (x0 + k * cw // 4, y1 - ch + 6), (x0 + k * cw // 4, y1 - 3), tuple(int(v * .8) for v in c), 2)
        cv2.rectangle(mask, (x0, deck - hgt * ch + bob), (x0 + cw - 4, deck + bob), 255, -1)
    # accommodation tower (narrower than the beam) behind the containers
    tl, tr, ttop = 330, 750, 470
    cv2.rectangle(lay, (tl, ttop + bob), (tr, deck - 5 * ch + bob), WHITE_S, -1)
    for yy in range(ttop + 120, deck - 5 * ch - 20, 58):
        for xx in range(tl + 25, tr - 40, 52): cv2.rectangle(lay, (xx, yy + bob), (xx + 28, yy + 26 + bob), (150, 120, 90), -1)
    cv2.rectangle(mask, (tl, ttop + bob), (tr, deck + bob), 255, -1)
    # wheelhouse with its windows, then the wings out to the ship's side
    wh0, wh1 = ttop - 10, ttop + 80
    cv2.rectangle(lay, (tl - 20, wh0 + bob), (tr + 20, wh1 + bob), WHITE_S, -1)
    cv2.fillPoly(lay, [P([[tl - 20, wh0 + 18], [tr + 20, wh0 + 18], [tr + 10, wh0 + 62], [tl - 10, wh0 + 62]])], WIN, cv2.LINE_AA)
    for xx in range(tl, tr, 46): cv2.line(lay, (xx, wh0 + 18 + bob), (xx, wh0 + 62 + bob), WHITE_D, 4)
    cv2.rectangle(lay, (tl - 30, wh0 - 18 + bob), (tr + 30, wh0 + bob), WHITE_D, -1)          # roof
    # mast + radar
    cv2.rectangle(lay, (W // 2 - 8, wh0 - 170 + bob), (W // 2 + 8, wh0 - 18 + bob), WHITE_D, -1)
    ang = t * 3.0; rx = int(70 * math.cos(ang))
    cv2.line(lay, (W // 2 - rx, wh0 - 160 + bob), (W // 2 + rx, wh0 - 160 + bob), (60, 60, 60), 10, cv2.LINE_AA)
    cv2.rectangle(mask, (tl - 30, wh0 - 180 + bob), (tr + 30, wh1 + bob), 255, -1)
    wing = []
    for a, b in ((L - 6, tl - 20), (tr + 20, R + 6)):
        cv2.rectangle(lay, (a, wh1 - 20 + bob), (b, wh1 + 6 + bob), WHITE_S, -1)             # deck of the wing
        cv2.rectangle(lay, (a, wh1 + 6 + bob), (b, wh1 + 18 + bob), WHITE_D, -1)
        cv2.line(lay, (a, wh1 - 62 + bob), (b, wh1 - 62 + bob), WHITE_D, 5)                   # rail
        for xx in range(a, b, 30): cv2.line(lay, (xx, wh1 - 62 + bob), (xx, wh1 - 20 + bob), WHITE_D, 3)
        cv2.fillPoly(lay, [P([[a + (30 if a < W // 2 else b - a - 90), wh1 + 18], [a + (90 if a < W // 2 else b - a - 30), wh1 + 18], [a + (60 if a < W // 2 else b - a - 60), wh1 + 110]])], WHITE_D, cv2.LINE_AA)  # bracket
        cv2.rectangle(mask, (a, wh1 - 64 + bob), (b, wh1 + 110 + bob), 255, -1)
        wing.append((a, b))
    if glow > 0:
        g = lay.copy()
        for a, b in wing: cv2.rectangle(g, (a, wh1 - 64 + bob), (b, wh1 + 18 + bob), YEL, -1)
        cv2.addWeighted(g, 0.55 * glow, lay, 1 - 0.55 * glow, 0, lay)
    if officer:
        ox = R - 30; oy = wh1 - 20 + bob
        cv2.circle(lay, (ox, oy - 82), 11, (120, 160, 210), -1, cv2.LINE_AA)
        cv2.rectangle(lay, (ox - 11, oy - 70), (ox + 11, oy - 34), (40, 40, 40), -1)
        cv2.line(lay, (ox - 6, oy - 34), (ox - 8, oy), (30, 30, 30), 6); cv2.line(lay, (ox + 6, oy - 34), (ox + 8, oy), (30, 30, 30), 6)
        cv2.rectangle(mask, (ox - 14, oy - 96), (ox + 14, oy), 255, -1)
    # roll around the waterline centre
    M = cv2.getRotationMatrix2D((W / 2, WL), roll, 1.0)
    lay = cv2.warpAffine(lay, M, (W, H)); mask = cv2.warpAffine(mask, M, (W, H))
    mask = np.maximum(mask * 0, (lay.max(axis=2) > 0).astype(np.uint8) * 255)
    m = (mask > 127)[:, :, None]
    # underwater part: tint
    out = np.where(m, lay, img)
    under = np.zeros(img.shape[:2], bool); under[WL + 8:] = True
    um = (under & (mask > 127))[:, :, None]
    out = np.where(um, (out * 0.45 + np.array(SEA_B) * 0.55).astype(np.uint8), out)
    if dash > 0:                                            # sight line from the wing tip straight down the hull side
        ox, oy = R - 30, wh1 - 20 + bob
        p0 = np.array([ox, oy - 80.0]); p1 = np.array([R - 10, WL + 20.0])
        n = int(18 * dash)
        for k in range(n):
            a = p0 + (p1 - p0) * (k / 18); b = p0 + (p1 - p0) * ((k + .55) / 18)
            cv2.line(out, tuple(a.astype(int)), tuple(b.astype(int)), YEL, 9, cv2.LINE_AA)
        if dash >= 1:
            cv2.ellipse(out, (int(p1[0]), int(p1[1])), (70, 18), 0, 0, 360, YEL, 5, cv2.LINE_AA)
    return out

def a1():
    w = writer('a1'); T = 12
    for f in range(T * FPS):
        t = f / FPS
        img = sea_front(t)
        bob = 10 * math.sin(t * 1.3); roll = 1.2 * math.sin(t * 0.9 + 0.5)
        glow = ease((t - 0.2) / 0.5) * (1 - ease((t - 3.2) / 0.8)) + ease((t - 7) / 0.6) * (1 - ease((t - 9.5) / 0.8))
        img = ship_front(img, bob, roll, glow=glow, t=t)
        waves(img, t)
        img = zoom(img, keys(t, [(0, 1.0), (6, 1.12), (12, 1.0)]), 0.5, 0.42)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

def a3():
    w = writer('a3'); T = 10
    for f in range(T * FPS):
        t = f / FPS
        img = sea_front(t)
        bob = 8 * math.sin(t * 1.3); roll = 0.8 * math.sin(t * 0.9)
        img = ship_front(img, bob, roll, officer=True, dash=ease((t - 0.8) / 1.6) if t > 0.8 else 0, t=t)
        waves(img, t)
        z = keys(t, [(0, 1.35), (1.2, 1.6), (10, 1.7)])
        cy = keys(t, [(0, 0.40), (10, 0.47)])
        img = zoom(img, z, 0.72, cy)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ---------------------------------------------------------------- top view, berthing
WATER = grad((140, 90, 25), (120, 75, 20), H)
QX = 860           # quay face x
def a2():
    w = writer('a2'); T = 14
    ripples = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(20, 60)) for _ in range(70)]
    for f in range(T * FPS):
        t = f / FPS
        img = WATER.copy()
        for x, y, r in ripples:
            yy = (y + t * 25) % H
            cv2.ellipse(img, (int(x), int(yy)), (int(r), int(r * .35)), 0, 0, 180, (170, 120, 50), 2, cv2.LINE_AA)
        # quay
        cv2.rectangle(img, (QX, 0), (W, H), (150, 155, 160), -1)
        cv2.rectangle(img, (QX, 0), (QX + 14, H), (0, 200, 240), -1)
        for y in range(80, H, 260):
            cv2.rectangle(img, (QX - 26, y), (QX, y + 110), (30, 30, 30), -1)                     # rubber fenders
            cv2.circle(img, (QX + 70, y + 150), 24, (60, 60, 70), -1, cv2.LINE_AA)               # bollards
            cv2.circle(img, (QX + 70, y + 150), 14, (90, 90, 100), -1, cv2.LINE_AA)
        for x in range(QX + 140, W, 60): cv2.line(img, (x, 0), (x, H), (140, 145, 150), 2)
        # ship from above, bow at the top, slides right towards the quay
        sx = keys(t, [(0, 40), (9, 215), (14, 232)]); hw = 300                              # half-beam 300 px
        cx = int(sx + hw)
        hull = np.array([[cx - hw, H + 50], [cx - hw, 260], [cx - hw + 80, 60], [cx, -60], [cx + hw - 80, 60], [cx + hw, 260], [cx + hw, H + 50]], np.int32)
        sh = img.copy(); cv2.fillPoly(sh, [hull + [18, 22]], (70, 40, 10), cv2.LINE_AA); cv2.addWeighted(sh, .5, img, .5, 0, img)
        cv2.fillPoly(img, [hull], (70, 70, 80), cv2.LINE_AA)
        cv2.polylines(img, [hull], False, (40, 30, 140), 12, cv2.LINE_AA)
        # container bays
        for by in range(300, 1180, 110):
            for k in range(9):
                x0 = cx - hw + 20 + k * 63
                c = CONT[(k * 2 + by // 110) % len(CONT)]
                cv2.rectangle(img, (x0, by), (x0 + 58, by + 100), c, -1)
                cv2.rectangle(img, (x0, by), (x0 + 58, by + 100), tuple(int(v * .7) for v in c), 2)
        # tower (narrower) + wings reaching the hull edge on both sides
        cv2.rectangle(img, (cx - 150, 1220), (cx + 150, 1420), WHITE_S, -1)
        cv2.rectangle(img, (cx - 150, 1220), (cx + 150, 1250), WIN, -1)
        wl = [(cx - hw - 6, cx - 150), (cx + 150, cx + hw + 6)]
        glow = ease((t - 0.3) / 0.5) * (1 - ease((t - 2.8) / 0.6))
        for a, b in wl:
            cv2.rectangle(img, (a, 1222), (b, 1272), WHITE_S, -1); cv2.rectangle(img, (a, 1222), (b, 1272), WHITE_D, 3)
            if glow > 0:
                g = img.copy(); cv2.rectangle(g, (a, 1222), (b, 1272), YEL, -1); cv2.addWeighted(g, .6 * glow, img, 1 - .6 * glow, 0, img)
        # officer dot at the starboard wing tip
        ox, oy = cx + hw - 14, 1246
        cv2.circle(img, (ox, oy), 13, (40, 40, 40), -1, cv2.LINE_AA); cv2.circle(img, (ox, oy - 2), 9, (120, 160, 210), -1, cv2.LINE_AA)
        # sight cone down the ship's side (forward and aft) from the wing tip
        k = ease((t - 1.0) / 1.0)
        if k > 0:
            g = img.copy()
            for ty in (40, H):
                tip = (int(lerp(ox, cx + hw + 60, 1)), int(lerp(oy, ty, k)))
                cv2.fillPoly(g, [np.array([[ox, oy], [cx + hw - 40, tip[1]], [cx + hw + 90, tip[1]]], np.int32)], YEL, cv2.LINE_AA)
            cv2.addWeighted(g, .28, img, .72, 0, img)
        # gap marker between hull and fender
        gap = QX - 26 - (cx + hw)
        if gap > 8 and t > 2:
            y = 1520
            cv2.arrowedLine(img, (cx + hw + 4, y), (QX - 30, y), (255, 255, 255), 5, cv2.LINE_AA, tipLength=.3)
            cv2.arrowedLine(img, (QX - 30, y), (cx + hw + 4, y), (255, 255, 255), 5, cv2.LINE_AA, tipLength=.3)
        # mooring rope goes out after 9.5 s
        mk = ease((t - 9.5) / 1.5)
        if mk > 0:
            p0 = np.array([cx + hw - 30, 1700.0]); p1 = np.array([QX + 70, 1790.0])
            p = p0 + (p1 - p0) * mk
            cv2.line(img, tuple(p0.astype(int)), tuple(p.astype(int)), (120, 200, 230), 9, cv2.LINE_AA)
        img = zoom(img, keys(t, [(0, 1.0), (14, 1.1)]), 0.52, 0.6)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['a1', 'a2', 'a3']): globals()[name](); print('ok', name)
