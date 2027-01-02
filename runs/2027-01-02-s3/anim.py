"""Original Eng Fact animations for 2027-01-02-s3 (why roads have small glowing 'buttons': cat's eyes / road studs).
Illustrations, not footage (Commons API answered 429 to every request this afternoon, 10:20 UTC).
a1 (14 s): night drive, driver's view: rows of road studs on the centre line and both edges light up one by one as the
           headlights reach them and rush towards the camera; the road itself stays dark.
a2 (14 s): cut-away side view: a cat's eye in the road (iron base, rubber dome, glass eyes, rainwater in the base);
           a tyre rolls over, the dome sinks, the rubber wiper pushes across the glass, dirt is gone, it pops back up shining.
           Two passes (2-6 s and 8.5-12.5 s).
a3 (14 s): side view at night: a car's headlight beam hits a stud and the light comes straight back to the driver's eyes;
           from 6 s fog rolls in, the painted line disappears, the studs still shine and solar studs blink by themselves."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
YEL = (0, 215, 255); WHITE = (255, 255, 255); AMBER = (0, 170, 255)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def grad(top, bottom, h, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.ascontiguousarray(np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).astype(np.uint8))
def glow(img, x, y, r, col, k=1.0):
    """additive soft glow"""
    r = max(2, int(r)); x0, y0 = int(x) - 3 * r, int(y) - 3 * r
    s = 6 * r + 1
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    d2 = ((xx - 3 * r) ** 2 + (yy - 3 * r) ** 2) / (r * r)
    g = np.exp(-d2 * 0.9)[..., None] * np.array(col, np.float32)[None, None] * k
    ax0, ay0 = max(0, x0), max(0, y0); ax1, ay1 = min(W, x0 + s), min(H, y0 + s)
    if ax1 <= ax0 or ay1 <= ay0: return
    sub = img[ay0:ay1, ax0:ax1].astype(np.float32) + g[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    img[ay0:ay1, ax0:ax1] = np.clip(sub, 0, 255).astype(np.uint8)

rng = np.random.default_rng(3)
STARS = [(rng.integers(0, W), rng.integers(0, 700), rng.uniform(.3, 1)) for _ in range(90)]

# ---------------------------------------------------------------- a1: night drive, driver's view
VY = 820; K = 1740.0
def proj(X, z):
    y = VY + K / z * 0.67
    x = W / 2 + X * (y - VY) / 1100 * 330
    return x, y
SKY1 = grad((40, 18, 8), (70, 40, 25), VY)
def _pool():
    pool = np.zeros((H // 4, W // 4), np.float32)
    cv2.ellipse(pool, (W // 8, 1750 // 4), (225, 175), 0, 180, 360, 1.0, -1)
    pool = cv2.resize(cv2.GaussianBlur(pool, (0, 0), 30), (W, H))
    road = np.int32([proj(-4.2, 200), proj(4.2, 200), proj(4.2, 1.2), proj(-4.2, 1.2)])
    mask = np.zeros((H, W), np.uint8); cv2.fillPoly(mask, [road], 1)
    return np.clip((pool * mask)[..., None] * np.array([40, 48, 55], np.float32), 0, 255).astype(np.uint8)
POOL1 = None
def a1(t):
    global POOL1
    if POOL1 is None: POOL1 = _pool()
    img = np.zeros((H, W, 3), np.uint8); img[:VY] = SKY1
    for x, y, b in STARS:
        if y < VY - 60: cv2.circle(img, (int(x), int(y)), 1, (int(200 * b),) * 3, -1)
    # hills
    pts = [(0, VY)] + [(x, VY - 60 - 40 * math.sin(x / 130) - 25 * math.sin(x / 47)) for x in range(0, W + 20, 20)] + [(W, VY)]
    cv2.fillPoly(img, [np.int32(pts)], (22, 20, 14), cv2.LINE_AA)
    img[VY:] = (14, 14, 16)
    # road
    road = np.int32([proj(-4.2, 200), proj(4.2, 200), proj(4.2, 1.2), proj(-4.2, 1.2)])
    cv2.fillPoly(img, [road], (38, 38, 42), cv2.LINE_AA)
    # headlight pool on the road
    img = cv2.add(img, POOL1)
    # faint worn paint dashes on the centre (barely visible at night)
    v = 16.0; off = (v * t) % 9
    for i in range(30):
        z0 = 2 + i * 9 - off; z1 = z0 + 3.5
        if z0 < 1.4: continue
        p = [proj(-.08, z0), proj(.08, z0), proj(.08, z1), proj(-.08, z1)]
        cv2.fillPoly(img, [np.int32(p)], (70, 70, 74), cv2.LINE_AA)
    # studs: centre (white) and both edges (white / amber), every 6 m
    soff = (v * t) % 6
    for X, col in ((0.0, (235, 245, 255)), (-3.9, (235, 245, 255)), (3.9, (60, 175, 255))):
        for i in range(40):
            z = 1.6 + i * 6 - soff
            if z < 1.5: continue
            x, y = proj(X, z)
            light = ease(1 - (z - 8) / 140) if z > 8 else 1.0
            wave = ease((v * t + 30 - (z + v * t) + 0) / 1)  # always lit once in beam range
            r = max(1.5, 26 / z * 3)
            cv2.rectangle(img, (int(x - r), int(y - r * .45)), (int(x + r), int(y + r * .45)), (30, 30, 30), -1)
            if light > 0.02:
                glow(img, x, y, r * 1.6, col, 0.9 * light)
                cv2.ellipse(img, (int(x), int(y)), (max(1, int(r * .7)), max(1, int(r * .3))), 0, 0, 360,
                            tuple(int(c * (0.4 + .6 * light)) for c in col), -1, cv2.LINE_AA)
    # bonnet silhouette
    cv2.ellipse(img, (W // 2, 2250), (1000, 480), 0, 180, 360, (10, 10, 12), -1, cv2.LINE_AA)
    return img

# ---------------------------------------------------------------- a2: cut-away, tyre over a cat's eye
GY = 1150   # road surface
SKY2 = grad((60, 30, 15), (110, 70, 40), GY)
DIRT = [(rng.uniform(-38, 38), rng.uniform(-14, 14)) for _ in range(14)]
def tyre_x(t):
    for a, b in ((2.0, 6.0), (8.5, 12.5)):
        if a - 0.6 <= t <= b + 0.6: return -450 + (W + 900) * (t - a) / (b - a)
    return None
def a2(t):
    img = np.zeros((H, W, 3), np.uint8); img[:GY] = SKY2
    # asphalt layers
    img[GY:GY + 140] = (48, 48, 52); img[GY + 140:] = (40, 70, 95)
    for i in range(160):
        x = int((i * 97) % W); y = GY + 10 + int((i * 53) % 120)
        cv2.circle(img, (x, y), 3, (70, 70, 74), -1)
    cx = W // 2
    tx = tyre_x(t); R = 330
    press = 0.0
    if tx is not None:
        dx = abs(tx - cx); press = ease(1 - dx / 330) if dx < 330 else 0.0
    # base casing (cast iron) cut into the road
    cv2.rectangle(img, (cx - 230, GY - 10), (cx + 230, GY + 150), (70, 75, 80), -1)
    cv2.rectangle(img, (cx - 200, GY + 20), (cx + 200, GY + 130), (25, 25, 28), -1)
    # rainwater in the bottom of the base
    cv2.rectangle(img, (cx - 195, GY + 95), (cx + 195, GY + 128), (170, 110, 40), -1)
    # rubber dome with glass eyes; sinks when pressed
    top = GY - 70 + int(95 * press)
    dome = np.int32([(cx - 210, GY), (cx - 160, top), (cx + 160, top), (cx + 210, GY)])
    cv2.fillPoly(img, [dome], (20, 20, 22), cv2.LINE_AA)
    cv2.rectangle(img, (cx - 190, GY), (cx + 190, GY + 95 - int(0 * press)), (22, 22, 24), -1)
    # wiper lip (fixed rubber) at road level
    cv2.rectangle(img, (cx - 215, GY - 8), (cx - 150, GY + 6), (45, 45, 48), -1)
    cv2.rectangle(img, (cx + 150, GY - 8), (cx + 215, GY + 6), (45, 45, 48), -1)
    ey = top + 32
    passes = (1 if t > 6.0 else 0) + (1 if t > 12.5 else 0)
    # dirt stays on until the first pass wipes it; a second bit of dirt settles before the second pass
    dirty = (t < 4.0) or (7.0 < t < 10.5)
    for ex in (cx - 85, cx + 85):
        cv2.ellipse(img, (ex, ey), (58, 24), 0, 0, 360, (220, 200, 170), -1, cv2.LINE_AA)
        cv2.ellipse(img, (ex - 12, ey - 6), (20, 8), 0, 0, 360, (255, 250, 240), -1, cv2.LINE_AA)
        if dirty and press < 0.6:
            for ddx, ddy in DIRT: cv2.circle(img, (int(ex + ddx), int(ey + ddy)), 5, (40, 70, 100), -1)
    # water splashing over the glass while pressed
    if press > 0.5:
        for i in range(10):
            a = (i / 10) * math.pi
            x = cx + math.cos(a) * (120 + 40 * math.sin(t * 20 + i)); y = ey - 10 - math.sin(a) * 30 * press
            cv2.circle(img, (int(x), int(y)), 7, (220, 160, 80), -1, cv2.LINE_AA)
    # sparkle when clean and lit
    clean = not dirty and press < 0.1
    if clean:
        for ex in (cx - 85, cx + 85):
            glow(img, ex, ey, 40, (230, 240, 255), 0.6 + 0.3 * math.sin(t * 6))
    # tyre
    if tx is not None:
        ty = GY - R + int(20 * press)
        cv2.circle(img, (int(tx), ty), R, (18, 18, 20), -1, cv2.LINE_AA)
        cv2.circle(img, (int(tx), ty), R - 70, (55, 55, 60), -1, cv2.LINE_AA)
        cv2.circle(img, (int(tx), ty), R - 150, (150, 150, 158), -1, cv2.LINE_AA)
        ang = (tx / R)
        for i in range(24):
            a = ang + i * math.pi / 12
            p1 = (int(tx + math.cos(a) * (R - 8)), int(ty + math.sin(a) * (R - 8)))
            p2 = (int(tx + math.cos(a) * (R - 45)), int(ty + math.sin(a) * (R - 45)))
            cv2.line(img, p1, p2, (40, 40, 44), 10)
        for i in range(5):
            a = ang * 1 + i * 2 * math.pi / 5
            cv2.circle(img, (int(tx + math.cos(a) * 95), int(ty + math.sin(a) * 95)), 22, (90, 90, 96), -1, cv2.LINE_AA)
        cv2.circle(img, (int(tx), ty), 40, (110, 110, 118), -1, cv2.LINE_AA)
    return img

# ---------------------------------------------------------------- a3: headlight and returning light, then fog
RY = 1180
SKY3 = grad((40, 18, 8), (60, 35, 22), RY)
FOG = [(rng.uniform(0, W), rng.uniform(500, 1500), rng.uniform(160, 320), rng.uniform(10, 30)) for _ in range(26)]
STUDS3 = [560, 760, 930, 1060]
def car(img, x, y):
    body = np.int32([(x - 260, y), (x - 250, y - 120), (x - 120, y - 135), (x - 40, y - 230), (x + 150, y - 230),
                     (x + 230, y - 130), (x + 300, y - 110), (x + 310, y)])
    cv2.fillPoly(img, [body], (70, 50, 40), cv2.LINE_AA)
    cv2.fillPoly(img, [np.int32([(x - 25, y - 215), (x + 140, y - 215), (x + 200, y - 140), (x - 60, y - 140)])], (120, 95, 70), cv2.LINE_AA)
    for wx in (x - 150, x + 190):
        cv2.circle(img, (wx, y), 62, (15, 15, 18), -1, cv2.LINE_AA); cv2.circle(img, (wx, y), 28, (110, 110, 118), -1, cv2.LINE_AA)
    # driver head
    cv2.circle(img, (x + 60, y - 180), 26, (40, 30, 25), -1, cv2.LINE_AA)
    return (x + 300, y - 80), (x + 75, y - 185)
BEAM = None
def a3(t):
    img = np.zeros((H, W, 3), np.uint8); img[:RY] = SKY3
    for x, y, b in STARS: cv2.circle(img, (int(x), int(y)), 1, (int(180 * b),) * 3, -1)
    img[RY:] = (36, 36, 40)
    fog = ease((t - 6.0) / 2.0)
    # painted line (disappears in fog)
    for x in range(360, W, 120):
        cv2.line(img, (x, RY + 6), (x + 60, RY + 6), tuple(int(c * (1 - fog)) + int(36 * fog) for c in (200, 200, 200)), 6)
    head, eye = car(img, 90, RY - 30)
    glow(img, head[0], head[1], 30, (200, 235, 255), 1.0)
    # beam cone
    global BEAM
    if BEAM is None:
        beam = np.zeros((H, W), np.float32)
        cv2.fillPoly(beam, [np.int32([head, (W, RY - 140), (W, RY + 10)])], 0.35)
        BEAM = cv2.GaussianBlur(beam, (0, 0), 25)[..., None] * np.array([120, 140, 150], np.float32)
    img = np.clip(img.astype(np.float32) + BEAM * (1 - .5 * fog), 0, 255).astype(np.uint8)
    # studs
    for i, sx in enumerate(STUDS3):
        cv2.rectangle(img, (sx - 22, RY - 8), (sx + 22, RY + 4), (30, 30, 34), -1)
    # ray to the first stud and straight back to the driver
    target = (STUDS3[1], RY - 4)
    ph = (t * 1.4) % 1.0
    def dash(p0, p1, phase, col):
        n = 14
        for k in range(n):
            a = (k + phase) / n; b = (k + phase + 0.45) / n
            if b > 1: continue
            q0 = (int(p0[0] + (p1[0] - p0[0]) * a), int(p0[1] + (p1[1] - p0[1]) * a))
            q1 = (int(p0[0] + (p1[0] - p0[0]) * b), int(p0[1] + (p1[1] - p0[1]) * b))
            cv2.line(img, q0, q1, col, 9, cv2.LINE_AA)
    rays = ease(t / 1.0)
    if rays > 0:
        dash(head, target, ph, YEL)
        dash(target, eye, ph, (80, 240, 255))
    for i, sx in enumerate(STUDS3):
        lit = 1.0 if i == 1 else 0.75
        glow(img, sx, RY - 4, 22, (230, 240, 255), lit)
    glow(img, eye[0], eye[1], 24, (80, 240, 255), 0.6 + 0.4 * math.sin(t * 5))
    # fog
    if fog > 0:
        f = np.zeros((H // 4, W // 4), np.float32)
        for fx, fy, r, sp in FOG:
            x = (fx + sp * t) % (W + 400) - 200
            cv2.circle(f, (int(x / 4), int((fy + 300) / 4)), int(r / 4), 1.0, -1)
        f = cv2.resize(cv2.GaussianBlur(f, (0, 0), 15), (W, H)) * 0.55 * fog
        img = (img.astype(np.float32) * (1 - f[..., None]) + np.array([150, 150, 145], np.float32) * f[..., None]).astype(np.uint8)
        # studs shine through fog; solar studs blink by themselves (amber)
        for i, sx in enumerate(STUDS3):
            glow(img, sx, RY - 4, 26, (230, 240, 255), 0.8 * fog)
        blink = 1.0 if (t * 2) % 1.0 < 0.55 else 0.15
        for k, sx in enumerate(range(420, W + 60, 110)):
            glow(img, sx, RY + 60, 20, AMBER, blink * fog)
            cv2.rectangle(img, (sx - 16, RY + 52), (sx + 16, RY + 66), (40, 40, 44), -1)
            cv2.circle(img, (sx, RY + 59), 6, tuple(int(c * blink) for c in AMBER), -1, cv2.LINE_AA)
    return img

if __name__ == '__main__':
    import sys
    for name, fn, dur in [c for c in (('a1', a1, 14), ('a2', a2, 14), ('a3', a3, 14)) if c[0] in sys.argv[1:]]:
        p = writer(name)
        for i in range(int(dur * FPS)):
            p.stdin.write(fn(i / FPS).tobytes())
        p.stdin.close(); p.wait(); print('ok', name)
