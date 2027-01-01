"""Original Eng Fact animations for 2027-01-01-s1 (why highway steel crash barriers have a wavy 'W' shape: W-beam).
Illustrations, not footage. Commons API answered 429 to every search this morning.
a1 (16 s): top view of a highway beside a ravine: a car drifts right, hits the W-beam barrier, the rail bends,
           the posts give way a little, sparks fly, and the car is steered back onto the road.
a2 (8 s):  3D close-up of the W-beam rail turning slowly; its W-shaped cross-section lights up in yellow.
a3 (8 s):  cross-section across the road: a car slides into the barrier, the post tilts in the soil and absorbs the
           blow, the car is pushed back to the road; the ravine is behind the barrier."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
# BGR
WHITE = (240, 240, 240); YEL = (0, 205, 255); RED = (45, 45, 215); STEEL = (200, 198, 192); STEEL_D = (120, 118, 112)
ROAD = (72, 72, 76); GRASS = (55, 130, 70); SOIL = (50, 85, 125)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def lerp(a, b, k): return a + (b - a) * k
def grad(top, bottom, h, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.ascontiguousarray(np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).astype(np.uint8))
def zoom(img, z, cx=0.5, cy=0.5):
    if z <= 1.001: return img
    M = cv2.getRotationMatrix2D((W * cx, H * cy), 0, z)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def keys(t, pts):
    """piecewise eased keyframes [(t, v), ...]"""
    if t <= pts[0][0]: return pts[0][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t <= t1: return lerp(v0, v1, ease((t - t0) / (t1 - t0)))
    return pts[-1][1]

def sparks(img, x, y, t, n=26, seed=0, scale=1.0):
    rng = np.random.default_rng(int(t * 30) + seed)
    for _ in range(n):
        a = rng.uniform(-math.pi, math.pi); r = rng.uniform(20, 140) * scale
        x2, y2 = x + math.cos(a) * r, y + math.sin(a) * r
        cv2.line(img, (int(x), int(y)), (int(x2), int(y2)), (80, 230, 255) if rng.random() > .3 else WHITE, 3, cv2.LINE_AA)
    cv2.circle(img, (int(x), int(y)), int(26 * scale), (170, 245, 255), -1, cv2.LINE_AA)

# ------------------------------------------------------------------ a1: top view, car hits the barrier and is steered back
def car_top(img, x, y, th, col=RED):
    L, Wd = 264, 112
    c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
    def P(pts): return np.array([[x + px * c - py * s, y + px * s + py * c] for px, py in pts], np.int32)
    # forward = -y on screen, rotate so that positive th turns right
    def body(w, l, oy=0): return [(-w / 2, -l / 2 + oy), (w / 2, -l / 2 + oy), (w / 2, l / 2 + oy), (-w / 2, l / 2 + oy)]
    sh = P(body(Wd + 10, L + 10)) + [14, 18]
    cv2.fillPoly(img, [sh], (30, 30, 32), cv2.LINE_AA)
    cv2.fillPoly(img, [P(body(Wd, L))], col, cv2.LINE_AA)
    cv2.fillPoly(img, [P(body(Wd - 22, L * 0.42, 8))], (max(0, col[0] - 30), max(0, col[1] - 30), max(0, col[2] - 60)), cv2.LINE_AA)
    cv2.fillPoly(img, [P([(-44, -62), (44, -62), (38, -30), (-38, -30)])], (210, 170, 120), cv2.LINE_AA)   # windscreen
    cv2.fillPoly(img, [P([(-40, 60), (40, 60), (36, 80), (-36, 80)])], (190, 150, 110), cv2.LINE_AA)       # rear glass
    for hx in (-38, 38):
        cv2.fillPoly(img, [P([(hx - 12, -L / 2), (hx + 12, -L / 2), (hx + 12, -L / 2 + 10), (hx - 12, -L / 2 + 10)])], (200, 250, 255), cv2.LINE_AA)
    return P(body(Wd, L))

def a1():
    w = writer('a1'); T = 16; RAIL = 842; PX = 870
    rng = np.random.default_rng(3)
    trees_r = [(rng.uniform(930, 1080), rng.uniform(0, 12000), rng.uniform(40, 80)) for _ in range(220)]
    trees_l = [(rng.uniform(0, 200), rng.uniform(0, 12000), rng.uniform(40, 75)) for _ in range(160)]
    for f in range(T * FPS):
        t = f / FPS
        Ycar = 600 * t if t < 3.8 else 2280 + 470 * (t - 3.8)
        x = keys(t, [(0, 660), (1.0, 660), (3.8, 752), (4.5, 772), (8.0, 560), (16, 560)])
        th = keys(t, [(0, 0), (1.0, 0), (3.8, 15), (4.6, 2), (5.6, -12), (8.0, 0), (16, 0)])
        A = keys(t, [(0, 0), (3.8, 0), (4.55, 40), (6.0, 16), (16, 16)])     # rail bend (px)
        yc = 1250
        def sy(Yw): return yc - (Yw - Ycar)
        img = np.zeros((H, W, 3), np.uint8)
        img[:, :] = GRASS
        # ravine on the right: slope then dark valley
        img[:, 900:] = grad((40, 95, 55), (40, 95, 55), H, W - 900)
        for i in range(900, W):
            k = (i - 900) / (W - 900)
            img[:, i] = (int(lerp(55, 20, k)), int(lerp(120, 45, k)), int(lerp(70, 25, k)))
        for (tx, ty, r) in trees_r:
            yy = sy(ty % 12000)
            if -100 < yy < H + 100: cv2.circle(img, (int(tx), int(yy)), int(r), (30, 70 + int(r) % 30, 35), -1, cv2.LINE_AA)
        for (tx, ty, r) in trees_l:
            yy = sy(ty % 12000)
            if -100 < yy < H + 100:
                cv2.circle(img, (int(tx), int(yy)), int(r), (40, 110 + int(r) % 30, 50), -1, cv2.LINE_AA)
                cv2.circle(img, (int(tx - r * .3), int(yy - r * .3)), int(r * .4), (70, 150, 80), -1, cv2.LINE_AA)
        # road
        cv2.rectangle(img, (250, 0), (RAIL - 30, H), ROAD, -1)
        cv2.line(img, (300, 0), (300, H), WHITE, 8); cv2.line(img, (790, 0), (790, H), WHITE, 8)
        off = Ycar % 240
        for k in range(-2, 12):
            y0 = yc + off - k * 240
            cv2.line(img, (545, int(y0)), (545, int(y0 - 110)), WHITE, 10)
        # posts + rail (bent around impact Yw = 2350)
        def bend(Yw): return A * math.exp(-((Yw - 2350) / 190.0) ** 2)
        Y0 = Ycar - 1400; Y1 = Ycar + 1400
        for k in range(int(Y0 // 120), int(Y1 // 120) + 1):
            Yw = k * 120; yy = sy(Yw); d = bend(Yw) * 0.85
            cv2.rectangle(img, (int(PX - 14 + d), int(yy - 14)), (int(PX + 14 + d), int(yy + 14)), (95, 95, 100), -1)
            cv2.rectangle(img, (int(RAIL + d), int(yy - 8)), (int(PX - 14 + d), int(yy + 8)), (60, 60, 64), -1)   # blockout
            if d > 4:   # soil pushed up behind the post
                cv2.ellipse(img, (int(PX + 24 + d), int(yy)), (int(6 + d * .4), 22), 0, 0, 360, (60, 100, 140), -1, cv2.LINE_AA)
        pts_a, pts_b = [], []
        for Yw in np.arange(Y0, Y1, 20):
            d = bend(Yw); yy = sy(Yw)
            pts_a.append((RAIL - 30 + d, yy)); pts_b.append((RAIL + 8 + d, yy))
        poly = np.array(pts_a + pts_b[::-1], np.int32)
        cv2.fillPoly(img, [poly], STEEL, cv2.LINE_AA)
        cv2.polylines(img, [np.array([(px + 7, py) for px, py in pts_a], np.int32)], False, STEEL_D, 6, cv2.LINE_AA)
        cv2.polylines(img, [np.array([(px + 24, py) for px, py in pts_a], np.int32)], False, STEEL_D, 6, cv2.LINE_AA)
        # car + sparks
        car_top(img, x, yc, th)
        if 3.75 < t < 5.2:
            sparks(img, RAIL - 30 + bend(2350), sy(2350) + 20 * math.sin(t * 9), t, scale=1.0 - 0.5 * ease((t - 3.8) / 1.4))
        # skid marks
        img = zoom(img, keys(t, [(0, 1.18), (4.2, 1.02), (16, 1.0)]), 0.6, 0.62)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ a2: 3D W-beam, its W cross-section lights up
def a2():
    w = writer('a2'); T = 8
    ys = np.linspace(-155, 155, 41)
    def zprof(y):
        a = abs(y)
        if a > 140: return -70       # flat flanges
        return -70 * math.cos(2 * math.pi * y / 155.0)
    prof = [(y, zprof(y)) for y in ys]
    bg = grad((70, 50, 35), (25, 18, 12), H)
    for f in range(T * FPS):
        t = f / FPS
        yaw = math.radians(keys(t, [(0, 60), (8, 45)])); pitch = math.radians(keys(t, [(0, 12), (8, 6)]))
        dist = keys(t, [(0, 2700), (8, 2200)]); fo = 1500
        img = bg.copy()
        def proj(x, y, z):
            X = x * math.cos(yaw) + z * math.sin(yaw); Z = -x * math.sin(yaw) + z * math.cos(yaw)
            Y = y * math.cos(pitch) - Z * math.sin(pitch); Z2 = y * math.sin(pitch) + Z * math.cos(pitch)
            s = fo / (dist + Z2)
            return (W * 0.30 + X * s, H * 0.47 + Y * s * 1.0), Z2
        # post behind (at x=0), blockout
        post = [proj(-40, -200, 90)[0], proj(40, -200, 90)[0], proj(40, 900, 90)[0], proj(-40, 900, 90)[0]]
        cv2.fillPoly(img, [np.array(post, np.int32)], (90, 90, 96), cv2.LINE_AA)
        xs = np.linspace(-520, 2600, 63)
        quads = []
        for i in range(len(xs) - 1):
            for j in range(len(prof) - 1):
                (y0, z0), (y1, z1) = prof[j], prof[j + 1]
                p = [proj(xs[i], y0, z0), proj(xs[i + 1], y0, z0), proj(xs[i + 1], y1, z1), proj(xs[i], y1, z1)]
                depth = sum(q[1] for q in p) / 4
                ny = -(z1 - z0); nz = (y1 - y0); n = math.hypot(ny, nz)
                light = 0.55 + 0.45 * max(0, (ny * -0.5 + nz * 0.85) / n)
                quads.append((depth, [q[0] for q in p], light))
        quads.sort(key=lambda q: -q[0])
        for _, pts, li in quads:
            c = tuple(int(v * li) for v in (215, 213, 206))
            cv2.fillPoly(img, [np.array(pts, np.int32)], c, cv2.LINE_AA)
        # bolts on the valley at each 'post'
        for bx in (0, 700, 1400):
            (px, py), _ = proj(bx, 0, zprof(0) - 2)
            cv2.circle(img, (int(px), int(py)), 14, (70, 70, 75), -1, cv2.LINE_AA)
        # front end: the W cross-section lit up in yellow (the cut end nearest the camera)
        k = ease((t - 1.6) / 1.6)
        if k > 0:
            xend = -520
            n = max(2, int(len(prof) * k))
            pts = np.array([proj(xend, y, z)[0] for y, z in prof[:n]], np.int32)
            cv2.polylines(img, [pts], False, YEL, 16, cv2.LINE_AA)
            glow = np.zeros_like(img); cv2.polylines(glow, [pts], False, YEL, 44, cv2.LINE_AA)
            img = cv2.addWeighted(img, 1.0, cv2.GaussianBlur(glow, (0, 0), 18), 0.9, 0)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ a3: cross-section, post tilts in the soil
def a3():
    w = writer('a3'); T = 8; GY = 1180; PX = 720; S = 300; cs = 1.0
    BZ = GY - int(0.58 * S)          # beam centre height
    for f in range(T * FPS):
        t = f / FPS
        img = grad((235, 200, 150), (225, 215, 200), H)
        cv2.fillPoly(img, [np.array([[0, 900], [250, 700], [480, 840], [760, 660], [1080, 880], [1080, 1180], [0, 1180]], np.int32)], (170, 165, 150), cv2.LINE_AA)
        # ground: road on the left, soil, steep ravine on the right
        ground = np.array([[0, GY], [PX + 60, GY], [PX + 110, GY + 30], [1080, GY + 520], [1080, H], [0, H]], np.int32)
        cv2.fillPoly(img, [ground], SOIL, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([[PX + 110, GY + 30], [1080, GY + 520], [1080, GY + 560], [PX + 100, GY + 60]], np.int32)], (40, 110, 60), cv2.LINE_AA)
        cv2.rectangle(img, (0, GY - 26), (PX - 90, GY), ROAD, -1)
        cont = PX - 100 - int(200 * cs)          # car centre at contact
        cx = keys(t, [(0, cont - 170), (2.0, cont), (2.6, cont + 22), (5.5, cont - 150), (8, cont - 160)])
        tilt = keys(t, [(0, 0), (2.0, 3), (2.5, -4), (4, 1), (5.5, 0)])
        ang = keys(t, [(0, 0), (2.0, 0), (2.6, 12), (3.4, 9), (8, 9)])   # post tilt (deg)
        piv = (PX, GY + int(0.45 * S))
        M = cv2.getRotationMatrix2D(piv, -ang, 1.0)
        def R(pts): return cv2.transform(np.array([pts], np.float32), M)[0].astype(np.int32)
        if ang > 0.5:
            bul = int(ang * 3)
            cv2.ellipse(img, (PX + 30, GY), (34 + bul, 8 + bul), 0, 180, 360, (40, 75, 115), -1, cv2.LINE_AA)
        post = [(PX - 18, BZ - 40), (PX + 18, BZ - 40), (PX + 18, GY + int(1.1 * S)), (PX - 18, GY + int(1.1 * S))]
        cv2.fillPoly(img, [R(post)], (100, 100, 106), cv2.LINE_AA)
        blk = [(PX - 18, BZ - 45), (PX - 60, BZ - 45), (PX - 60, BZ + 45), (PX - 18, BZ + 45)]
        cv2.fillPoly(img, [R(blk)], (70, 70, 74), cv2.LINE_AA)
        prof = []
        for yy in np.linspace(-47, 47, 36):
            zz = -20 * math.cos(2 * math.pi * yy / 47.0) if abs(yy) < 43 else -20
            prof.append((PX - 60 - 24 + zz, BZ + yy))
        beam = prof + [(x + 12, y) for x, y in prof[::-1]]
        cv2.fillPoly(img, [R(beam)], STEEL, cv2.LINE_AA)
        cv2.polylines(img, [R(prof)], False, YEL, 7, cv2.LINE_AA)
        def CP(pts):
            c, s_ = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
            return np.array([[cx + px * cs * c - py * cs * s_, GY - 30 + px * cs * s_ + py * cs * c] for px, py in pts], np.int32)
        cv2.ellipse(img, (int(cx), GY - 14), (int(230 * cs), 22), 0, 0, 360, (40, 40, 45), -1, cv2.LINE_AA)
        cv2.fillPoly(img, [CP([(-200, -120), (200, -120), (195, -10), (-195, -10)])], RED, cv2.LINE_AA)
        cv2.fillPoly(img, [CP([(-150, -270), (150, -270), (185, -120), (-185, -120)])], (40, 40, 185), cv2.LINE_AA)
        cv2.fillPoly(img, [CP([(-130, -255), (130, -255), (160, -140), (-160, -140)])], (150, 120, 90), cv2.LINE_AA)
        for sx in (-150, 150):
            cv2.fillPoly(img, [CP([(sx - 35, -100), (sx + 35, -100), (sx + 35, -70), (sx - 35, -70)])], (60, 60, 255), cv2.LINE_AA)
            q = CP([(sx - 40, -20), (sx + 40, -20), (sx + 40, 28), (sx - 40, 28)]); cv2.fillPoly(img, [q], (25, 25, 25), cv2.LINE_AA)
        if 1.95 < t < 3.2:
            sparks(img, PX - 90, BZ, t, seed=5, scale=1.0 - 0.5 * ease((t - 2) / 1.2))
        img = zoom(img, keys(t, [(0, 1.06), (8, 1.0)]), 0.5, 0.62)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['a1', 'a2', 'a3']): globals()[name](); print('ok', name)
