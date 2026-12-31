"""Original Eng Fact animations for 2026-12-31-s1 (why yellow sand barrels stand in front of highway pillars). Illustrations, not footage.
a1 (10 s): side view, dusk: a car drives toward a row of yellow sand barrels in front of a flyover pillar; each barrel bursts
    into a spray of sand, the car slows and stops just short of the pillar.
a2 (8 s): cutaway of five barrels filling with sand, light in front (90 kg) and heavy at the back (950 kg).
a3 (9 s): top view: car ploughs through rows of barrels (1, 2, 2, 3, 3, 3), each row bursts and a speed gauge drops 100 -> 0."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
YEL = (0, 205, 255); YEL_D = (0, 150, 210); BLACK = (25, 25, 25); WHITE = (240, 240, 240)
SAND = (110, 170, 215); SAND_D = (80, 135, 180); ROAD = (70, 70, 72); CONC = (165, 165, 160); CONC_D = (125, 125, 120)
CAR = (40, 40, 200); CAR_D = (30, 30, 150); GLASS = (120, 90, 60); RED = (40, 40, 230); GREEN = (60, 200, 60)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def grad(top, bottom, h, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).copy()

def motion(v0, t0, t1):
    """Position offset and speed for constant deceleration from v0 at t0 to 0 at t1."""
    def f(t):
        if t <= t0: return 0.0, v0
        u = min(t, t1) - t0; a = v0 / (t1 - t0)
        return v0 * u - 0.5 * a * u * u, max(0.0, v0 - a * u)
    return f

class Burst:
    def __init__(self, x, y, tb, dirx, diry, n=90, seed=0, gravity=True, ground=None, spread=1.0):
        r = np.random.default_rng(seed)
        self.x, self.y, self.tb, self.g, self.ground = x, y, tb, gravity, ground
        ang = math.atan2(diry, dirx) + r.normal(0, 0.75 * spread, n)
        sp = r.uniform(250, 900, n)
        self.vx = np.cos(ang) * sp; self.vy = np.sin(ang) * sp - (r.uniform(150, 600, n) if gravity else 0)
        self.ox = r.uniform(-40, 40, n); self.oy = r.uniform(-60, 60, n); self.sz = r.integers(4, 11, n)
        self.col = [SAND if k % 3 else SAND_D for k in range(n)]
        self.shard = r.uniform(0, 1, n) < 0.12
    def draw(self, img, t):
        if t < self.tb: return
        dt = t - self.tb; k = 2.2
        dx = self.vx * (1 - math.exp(-k * dt)) / k
        dy = self.vy * (1 - math.exp(-k * dt)) / k + (0.5 * 1400 * dt * dt if self.g else 0)
        xs = self.x + self.ox + dx; ys = self.y + self.oy + dy
        if self.ground is not None: ys = np.minimum(ys, self.ground - self.sz * 0.5)
        for i in range(len(xs)):
            col = YEL if self.shard[i] else self.col[i]
            cv2.circle(img, (int(xs[i]), int(ys[i])), int(self.sz[i]), col, -1, cv2.LINE_AA)
        if dt < 0.25:   # puff
            ov = img.copy(); cv2.circle(ov, (int(self.x), int(self.y)), int(60 + 400 * dt), (200, 225, 240), -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.45 * (1 - dt / 0.25), img, 1 - 0.45 * (1 - dt / 0.25), 0, img)

def barrel_side(img, x, yb, w=96, h=140, cut=None):
    """Barrel standing on yb, left edge x. cut = sand fill fraction for a cutaway (None = opaque)."""
    x, yb = int(x), int(yb)
    if cut is None:
        cv2.rectangle(img, (x, yb - h), (x + w, yb), YEL, -1)
        cv2.rectangle(img, (x + w - 22, yb - h), (x + w, yb), YEL_D, -1)
        for k in (0.35, 0.62):
            y = int(yb - h * k); cv2.rectangle(img, (x, y), (x + w, y + 12), WHITE, -1)
    else:
        cv2.rectangle(img, (x, yb - h), (x + w, yb), (60, 130, 160), -1)
        fh = int(h * cut)
        if fh > 14:
            cv2.rectangle(img, (x + 6, yb - fh), (x + w - 6, yb - 4), SAND, -1)
            rng = np.random.default_rng(x)
            for _ in range(int(fh * w / 300)):
                cv2.circle(img, (int(rng.uniform(x + 10, x + w - 10)), int(rng.uniform(yb - fh + 4, yb - 6))), 2, SAND_D, -1)
        cv2.rectangle(img, (x, yb - h), (x + w, yb), YEL, 8)
    cv2.rectangle(img, (x - 8, yb - h - 18), (x + w + 8, yb - h), BLACK, -1)   # lid

def car_side(img, fx, yb, t, v):
    """Car facing right, front bumper at fx, wheels on yb."""
    L = 400; x0 = fx - L
    body = np.array([[x0, yb - 40], [x0, yb - 120], [x0 + 70, yb - 130], [x0 + 120, yb - 205], [x0 + 260, yb - 205],
                     [x0 + 330, yb - 130], [fx, yb - 115], [fx, yb - 40]], np.int32)
    cv2.fillPoly(img, [body], CAR, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[x0 + 135, yb - 190], [x0 + 190, yb - 190], [x0 + 190, yb - 135], [x0 + 95, yb - 135]], np.int32)], GLASS, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[x0 + 205, yb - 190], [x0 + 252, yb - 190], [x0 + 305, yb - 135], [x0 + 205, yb - 135]], np.int32)], GLASS, cv2.LINE_AA)
    cv2.rectangle(img, (fx - 16, yb - 105), (fx, yb - 80), (180, 240, 255), -1)          # headlight
    cv2.rectangle(img, (x0, yb - 70), (fx, yb - 55), CAR_D, -1)
    ang = -(fx / 60.0)
    for wx in (x0 + 85, fx - 85):
        cv2.circle(img, (int(wx), int(yb - 38)), 40, BLACK, -1, cv2.LINE_AA)
        cv2.circle(img, (int(wx), int(yb - 38)), 20, (150, 150, 150), -1, cv2.LINE_AA)
        cv2.line(img, (int(wx), int(yb - 38)), (int(wx + 18 * math.cos(ang)), int(yb - 38 + 18 * math.sin(ang))), (60, 60, 60), 4)
    if v > 60:  # speed lines
        for k in range(4):
            y = yb - 60 - k * 38
            cv2.line(img, (int(x0 - 40 - v * 0.25), y), (int(x0 - 30), y), (220, 220, 220), 4, cv2.LINE_AA)

# ------------------------------------------------------------------ a1: side view crash
def a1():
    w = writer('a1'); n = 10 * FPS; gy = 1250
    sky = grad((90, 50, 40), (170, 140, 200), gy); road = grad((85, 85, 88), (55, 55, 58), H - gy)
    bx = [380, 486, 592, 698]
    v0, tc, ts = 380.0, 1.55, 3.75
    fx0 = 380 - v0 * tc
    mv = motion(v0, tc, ts)
    bursts = [None] * 4
    for f in range(n):
        t = f / FPS
        img = np.concatenate([sky, road]).astype(np.uint8)
        # flyover deck and pillar
        cv2.rectangle(img, (0, 230), (W, 330), CONC, -1); cv2.rectangle(img, (0, 315), (W, 340), CONC_D, -1)
        cv2.rectangle(img, (850, 330), (1040, gy), CONC, -1); cv2.rectangle(img, (1000, 330), (1040, gy), CONC_D, -1)
        for k in range(5):   # chevron board on pillar
            y = 760 + k * 70
            cv2.rectangle(img, (870, y), (1020, y + 35), YEL if k % 2 == 0 else BLACK, -1)
        # road markings
        for k in range(8):
            x = int((k * 180 - t * 0) % (W + 180)) - 90
            cv2.rectangle(img, (x, gy + 120), (x + 100, gy + 135), (200, 200, 200), -1)
        cv2.rectangle(img, (0, gy), (W, gy + 8), (40, 40, 40), -1)
        # car position
        if t < tc: fx, v = fx0 + v0 * t, v0
        else:
            d, v = mv(t); fx = 380 + d
        for i, x in enumerate(bx):
            if bursts[i] is None and fx >= x + 10:
                bursts[i] = Burst(x + 48, gy - 70, t, 1, -0.35, n=110, seed=i + 1, ground=gy + 30)
            if bursts[i] is None: barrel_side(img, x, gy)
        for b in bursts:
            if b: b.draw(img, t)
        car_side(img, int(fx), gy + 10, t, v)
        if t > ts + 0.5:   # green tick near pillar: no damage
            a = ease((t - ts - 0.5) / 0.4)
            c = (945, 640); r = int(70 * a)
            if r > 5:
                cv2.circle(img, c, r, GREEN, -1, cv2.LINE_AA)
                cv2.polylines(img, [np.array([[c[0] - 32, c[1]], [c[0] - 8, c[1] + 26], [c[0] + 36, c[1] - 26]], np.int32)], False, WHITE, 12, cv2.LINE_AA)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ a2: cutaway fill
def a2():
    w = writer('a2'); n = 8 * FPS; gy = 1250
    bg = grad((70, 55, 45), (40, 35, 30), H)
    kg = [90, 180, 320, 640, 950]; lvl = [k / 950 for k in kg]
    for f in range(n):
        t = f / FPS
        img = bg.astype(np.uint8).copy()
        cv2.rectangle(img, (0, gy), (W, H), ROAD, -1)
        # small car + arrow: traffic comes from the left
        cv2.arrowedLine(img, (60, 880), (330, 880), (220, 220, 220), 10, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(img, 'TRAFFIC', (60, 850), cv2.FONT_HERSHEY_DUPLEX, 1.2, (220, 220, 220), 2, cv2.LINE_AA)
        for i in range(5):
            x = 40 + i * 205
            u = ease((t - 0.3 - i * 0.35) / 1.4)
            barrel_side(img, x, gy, w=180, h=280, cut=lvl[i] * u)
            txt = '%d kg' % int(round(kg[i] * u))
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.5, 3)
            cv2.putText(img, txt, (x + 90 - tw // 2, gy + 80), cv2.FONT_HERSHEY_DUPLEX, 1.5, YEL if i == 4 else WHITE, 3, cv2.LINE_AA)
            # falling sand stream while filling
            if 0 < u < 1:
                for k in range(10):
                    yy = gy - 300 - 120 + ((t * 900 + k * 37) % 300)
                    cv2.circle(img, (x + 90 + (k % 3 - 1) * 6, int(yy)), 6, SAND, -1, cv2.LINE_AA)
        # pillar on the right edge hint
        cv2.rectangle(img, (W - 20, 700), (W, gy), CONC, -1)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ a3: top view
def a3():
    w = writer('a3'); n = 9 * FPS
    rows = [(1300, 1), (1180, 2), (1060, 2), (940, 3), (820, 3), (700, 3)]
    pos = []
    for y, k in rows:
        for j in range(k): pos.append((540 + (j - (k - 1) / 2) * 125, y))
    v0, tc, ts = 600.0, 0.95, 3.45
    front0 = 1900 + 0.0; yc = 1300 + 55
    mv = motion(v0, tc, ts)
    bursts = [None] * len(pos)
    for f in range(n):
        t = f / FPS
        img = np.full((H, W, 3), ROAD, np.uint8)
        for x in (90, 990): cv2.rectangle(img, (x - 6, 0), (x + 6, H), WHITE, -1)
        # pillar at top
        cv2.rectangle(img, (330, 380), (750, 560), CONC, -1); cv2.rectangle(img, (330, 540), (750, 560), CONC_D, -1)
        if t < tc: fy = front0 - (front0 - yc) * t / tc; v = v0
        else:
            d, v = mv(t); fy = yc - d
        for i, (x, y) in enumerate(pos):
            if bursts[i] is None and fy <= y + 50 and abs(x - 540) < 200:
                bursts[i] = Burst(x, y, t, 0, -1, n=70, seed=10 + i, gravity=False, spread=0.8)
            if bursts[i] is None:
                cv2.circle(img, (int(x), int(y)), 56, YEL, -1, cv2.LINE_AA)
                cv2.circle(img, (int(x), int(y)), 56, BLACK, 8, cv2.LINE_AA)
                cv2.circle(img, (int(x), int(y)), 22, YEL_D, -1, cv2.LINE_AA)
        for b in bursts:
            if b: b.draw(img, t)
        # car (top view), front at fy
        x0, x1 = 455, 625
        cv2.rectangle(img, (x0, int(fy)), (x1, int(fy + 330)), CAR, -1)
        cv2.rectangle(img, (x0 + 18, int(fy + 70)), (x1 - 18, int(fy + 140)), GLASS, -1)
        cv2.rectangle(img, (x0 + 18, int(fy + 230)), (x1 - 18, int(fy + 290)), GLASS, -1)
        cv2.rectangle(img, (x0 + 10, int(fy)), (x0 + 45, int(fy + 14)), (180, 240, 255), -1)
        cv2.rectangle(img, (x1 - 45, int(fy)), (x1 - 10, int(fy + 14)), (180, 240, 255), -1)
        # speed gauge (bottom-left area, above captions zone is handled by engine; keep it mid-left)
        spd = int(round(100 * v / v0))
        cx, cy, R = 200, 980, 120
        cv2.ellipse(img, (cx, cy), (R, R), 0, 180, 360, (40, 40, 40), 22, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy), (R, R), 0, 180, 180 + 180 * spd / 100, YEL if spd > 0 else GREEN, 22, cv2.LINE_AA)
        txt = '%d' % spd
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 2.2, 5)
        cv2.putText(img, txt, (cx - tw // 2, cy - 10), cv2.FONT_HERSHEY_DUPLEX, 2.2, WHITE, 5, cv2.LINE_AA)
        cv2.putText(img, 'km/h', (cx - 48, cy + 45), cv2.FONT_HERSHEY_DUPLEX, 1.1, WHITE, 2, cv2.LINE_AA)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    a1(); a2(); a3(); print('anim ok')
