"""Original Eng Fact animations for 2027-01-01-s3 (why ships hang black balls: COLREG day shapes).
Illustrations, not footage. Commons API answered 429 to every request this afternoon.
a1 (18 s): side view of a cargo ship at anchor in the sea, waves and clouds moving, the anchor chain going down
           from the bow, ONE black ball hanging on the foremast; slow camera push-in.
a2 (8 s):  the same ship, engine stopped and drifting, TWO black balls in a vertical line; a small boat turns away."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
# BGR colours
WHITE = (245, 245, 245); HULL = (60, 45, 35); RED = (40, 40, 190); BALL = (18, 18, 20)
SEA_T = (150, 110, 40); SEA_B = (90, 55, 15); SKY_T = (200, 140, 70); SKY_B = (245, 220, 190)
WL = 1210  # waterline (screen y at rest)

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

SKY = grad(SKY_T, SKY_B, WL + 40)
SEA = grad(SEA_T, SEA_B, H - WL + 40)
rng = np.random.default_rng(7)
CLOUDS = [(rng.uniform(-300, 1400), rng.uniform(120, 650), rng.uniform(60, 140)) for _ in range(9)]
BIRDS = [(rng.uniform(0, 1080), rng.uniform(250, 600), rng.uniform(0, 6)) for _ in range(5)]

def background(t, drift=0.0):
    img = np.empty((H, W, 3), np.uint8)
    img[:WL + 40] = SKY
    for cx, cy, r in CLOUDS:
        x = (cx + 18 * t) % 1700 - 300
        for dx, dy, k in ((0, 0, 1), (r * .8, 12, .8), (-r * .8, 15, .75), (r * .3, -r * .35, .8)):
            cv2.ellipse(img, (int(x + dx), int(cy + dy)), (int(r * k * 1.4), int(r * k * .7)), 0, 0, 360, (252, 250, 248), -1, cv2.LINE_AA)
    # distant coast
    cv2.fillPoly(img, [np.array([[620, WL], [700, WL - 45], [820, WL - 70], [960, WL - 40], [1080, WL - 55], [1080, WL]], np.int32)], (150, 140, 120), cv2.LINE_AA)
    for bx, by, ph in BIRDS:
        x = (bx - 40 * t) % 1200 - 60; y = by + 10 * math.sin(t + ph); f = 14 * math.sin(t * 6 + ph)
        cv2.polylines(img, [np.array([[x - 22, y - f], [x, y], [x + 22, y - f]], np.int32)], False, (60, 60, 60), 4, cv2.LINE_AA)
    img[WL:] = SEA[:H - WL]
    return img

def waves(img, t, y0, y1, amp, speed, col, thick, step=70):
    for i, y in enumerate(range(y0, y1, step)):
        k = (y - y0) / max(1, (y1 - y0))
        pts = [(x, y + amp * (0.5 + k) * math.sin(x / (90 + 60 * k) + t * speed + i * 1.7)) for x in range(-20, W + 40, 20)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, col, int(thick * (0.6 + k)), cv2.LINE_AA)

def ship(img, t, balls, bob, roll_deg, x_off=0, chain=True, smoke=True):
    """ship facing left; bow at x ~ 90 + x_off. balls: number of black balls on the foremast (1 or 2)."""
    lay = np.zeros((H, W, 3), np.uint8); mask = np.zeros((H, W), np.uint8)
    dy = bob
    def P(pts): return np.array([(x + x_off, y + dy) for x, y in pts], np.int32)
    def fill(pts, col):
        p = P(pts); cv2.fillPoly(lay, [p], col, cv2.LINE_AA); cv2.fillPoly(mask, [p], 255, cv2.LINE_AA)
    # hull: red below waterline, dark above, raked bow at left
    fill([(60, 1000), (1500, 1000), (1500, 1330), (230, 1330), (150, 1270), (95, 1120)], HULL)
    fill([(150, WL + 18), (1500, WL + 18), (1500, 1330), (230, 1330), (150, 1270), (128, WL + 60)], RED)
    fill([(60, 990), (1500, 990), (1500, 1010), (62, 1010)], (235, 235, 235))          # deck edge
    # forecastle + bulwark, hawse pipe
    fill([(70, 940), (330, 940), (330, 1000), (62, 1000)], (70, 55, 45))
    cv2.circle(lay, (int(185 + x_off), int(1060 + dy)), 16, (25, 25, 25), -1, cv2.LINE_AA)
    # containers
    cols = [(60, 90, 200), (150, 110, 40), (40, 150, 60), (50, 170, 230), (140, 60, 120), (200, 200, 200)]
    for r in range(4):
        for c in range(9):
            x = 470 + c * 70; y = 990 - (r + 1) * 52
            if r == 3 and c in (0, 8): continue
            fill([(x, y), (x + 66, y), (x + 66, y + 50), (x, y + 50)], cols[(r * 5 + c * 3) % len(cols)])
            cv2.line(lay, (int(x + 33 + x_off), int(y + 6 + dy)), (int(x + 33 + x_off), int(y + 44 + dy)), (30, 30, 30), 2)
    # bridge / superstructure at the right
    fill([(1120, 640), (1380, 640), (1380, 990), (1120, 990)], (240, 240, 236))
    fill([(1090, 630), (1400, 630), (1400, 660), (1090, 660)], (225, 225, 220))
    for wy in (690, 760, 830, 900):
        for wx in range(1140, 1370, 45):
            fill([(wx, wy), (wx + 30, wy), (wx + 30, wy + 30), (wx, wy + 30)], (120, 80, 40))
    fill([(1250, 520), (1330, 520), (1340, 640), (1240, 640)], (40, 40, 160))          # funnel
    # foremast
    MX = 250
    fill([(MX - 9, 470), (MX + 9, 470), (MX + 11, 945), (MX - 11, 945)], (215, 215, 210))
    fill([(MX - 70, 600), (MX + 70, 600), (MX + 70, 612), (MX - 70, 612)], (200, 200, 195))   # yard
    cv2.line(lay, (int(MX + x_off), int(470 + dy)), (int(70 + x_off), int(940 + dy)), (90, 90, 90), 3, cv2.LINE_AA)  # forestay
    cv2.line(mask, (int(MX + x_off), int(470 + dy)), (int(70 + x_off), int(940 + dy)), 255, 3, cv2.LINE_AA)
    # black balls hanging from the yard, swinging a little
    sw = 6 * math.sin(t * 1.3)
    line_top = (MX + 50, 612)
    cys = [760] if balls == 1 else [700, 880]
    bx = MX + 50 + sw
    cv2.line(lay, (int(line_top[0] + x_off), int(line_top[1] + dy)), (int(bx + x_off), int(cys[-1] + dy)), (40, 40, 40), 3, cv2.LINE_AA)
    cv2.line(mask, (int(line_top[0] + x_off), int(line_top[1] + dy)), (int(bx + x_off), int(cys[-1] + dy)), 255, 3, cv2.LINE_AA)
    for cy in cys:
        c = (int(bx + x_off), int(cy + dy))
        cv2.circle(lay, c, 56, BALL, -1, cv2.LINE_AA); cv2.circle(mask, c, 56, 255, -1, cv2.LINE_AA)
        cv2.ellipse(lay, (c[0] - 18, c[1] - 20), (16, 10), -35, 0, 360, (80, 80, 85), -1, cv2.LINE_AA)   # highlight
    # rotate the whole ship for roll around its waterline centre
    if abs(roll_deg) > 0.01:
        M = cv2.getRotationMatrix2D((700 + x_off, WL + dy), roll_deg, 1.0)
        lay = cv2.warpAffine(lay, M, (W, H)); mask = cv2.warpAffine(mask, M, (W, H))
    m = (mask.astype(np.float32) / 255.0)[:, :, None]
    # water covers the hull below the waterline
    sea_mask = np.zeros((H, W), np.float32)
    pts = [(x, WL + 8 * math.sin(x / 70 + t * 2.2)) for x in range(-20, W + 40, 20)] + [(W + 40, H), (-20, H)]
    cv2.fillPoly(sea_mask, [np.array(pts, np.int32)], 0.78, cv2.LINE_AA)
    m = m * (1 - sea_mask[:, :, None])
    img[:] = (img * (1 - m) + lay * m).astype(np.uint8)
    # anchor chain from the hawse pipe down into the water
    if chain:
        hx, hy = 185 + x_off, 1060 + dy
        for i in range(28):
            k = i / 27
            x = hx - 160 * k - 30 * math.sin(k * 3); y = hy + 700 * k
            a = 255 if y < WL else 110
            col = (60, 60, 60) if y < WL else (95, 75, 40)
            cv2.ellipse(img, (int(x), int(y)), (9, 15) if i % 2 else (4, 15), 20, 0, 360, col, 3, cv2.LINE_AA)
    # smoke from the funnel
    if smoke:
        for i in range(8):
            k = ((t * 0.5 + i / 8) % 1)
            cv2.circle(img, (int(1290 + x_off - 30 - 40 * k), int(510 + dy - 260 * k)), int(20 + 40 * k), (190, 190, 190), -1, cv2.LINE_AA)

def foam(img, t, x_off, dy):
    for i in range(6):
        x = 130 + x_off + 60 * i + 10 * math.sin(t * 3 + i)
        cv2.ellipse(img, (int(x), int(WL + 10 + dy)), (40, 8), 0, 0, 360, (240, 235, 225), -1, cv2.LINE_AA)

def boat(img, x, y, ang):
    M = cv2.getRotationMatrix2D((x, y), ang, 1.0)
    pts = np.array([[x - 90, y - 20], [x + 70, y - 20], [x + 100, y], [x + 70, y + 20], [x - 90, y + 20]], np.float32)
    p = cv2.transform(np.array([pts]), M)[0].astype(np.int32)
    cv2.fillPoly(img, [p], (235, 235, 235), cv2.LINE_AA)
    cv2.fillPoly(img, [cv2.transform(np.array([[[x - 40, y - 45], [x + 20, y - 45], [x + 20, y - 18], [x - 40, y - 18]]], np.float32), M)[0].astype(np.int32)], (60, 90, 200), cv2.LINE_AA)
    cv2.ellipse(img, (int(x - 110), int(y + 12)), (60, 10), 0, 0, 360, (245, 240, 230), -1, cv2.LINE_AA)

def a1():
    w = writer('a1'); T = 18
    for f in range(T * FPS):
        t = f / FPS
        img = background(t)
        waves(img, t, WL + 40, H, 10, 1.6, (170, 130, 60), 4)
        bob = 10 * math.sin(t * 1.2); roll = 1.2 * math.sin(t * 0.9)
        ship(img, t, 1, bob, roll)
        foam(img, t, 0, bob)
        waves(img, t * 1.3, WL + 160, H, 16, 2.0, (200, 170, 110), 5, 110)
        z = keys(t, [(0, 1.32), (3.5, 1.12), (9, 1.0), (13, 1.25), (18, 1.32)])
        img = zoom(img, z, 0.30, 0.44)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

def a2():
    w = writer('a2'); T = 8
    for f in range(T * FPS):
        t = f / FPS
        img = background(t)
        waves(img, t, WL + 40, H, 12, 1.8, (170, 130, 60), 4)
        bob = 14 * math.sin(t * 1.4); roll = 2.5 * math.sin(t * 1.1)
        ship(img, t, 2, bob, roll, x_off=-10 - 8 * t, chain=False, smoke=False)
        waves(img, t * 1.3, WL + 160, H, 18, 2.2, (200, 170, 110), 5, 110)
        # a small boat comes in from the left, sees the two balls and turns away
        bx = keys(t, [(0, -200), (3.5, 320), (8, 180)]); by = keys(t, [(0, 1560), (3.5, 1500), (8, 1700)])
        ang = keys(t, [(0, 8), (3.0, 8), (4.5, -35), (8, -50)])
        boat(img, bx, by, ang)
        img = zoom(img, keys(t, [(0, 1.08), (8, 1.18)]), 0.32, 0.5)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['a1', 'a2']): globals()[name](); print('ok', name)
