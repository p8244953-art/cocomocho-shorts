"""Original Eng Fact animations for 2026-12-27-s1 (why big ship propellers have small fins on the hub:
Propeller Boss Cap Fins break up the hub vortex). Writes clips/c1..c4.mp4 (1080x1920, 30 fps).
Illustrations only (schematic), no third-party footage."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1227)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)

def grad(top, bottom):
    k = (YY / H)[..., None]
    return (np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k)

def water_bg():
    bg = grad((95, 75, 20), (40, 22, 5))                       # BGR teal -> deep navy
    # god rays from the top
    for i in range(7):
        x0 = 120 + i * 150
        ray = np.clip(1 - np.abs((XX - x0 - (YY * 0.18)) / (40 + YY * 0.05)), 0, 1) * np.clip(1 - YY / 1400, 0, 1)
        bg += ray[..., None] * np.array([40, 38, 18], np.float32) * 0.6
    return bg

BRONZE = (60, 150, 205); BRONZE_D = (30, 95, 150); BRONZE_L = (120, 205, 245)
P = (lambda x, y: (int(round(x * 16)), int(round(y * 16))))     # sub-pixel points (shift=4)

def poly(img, pts, col, edge=None, thick=3):
    a = np.array([P(x, y) for x, y in pts], np.int32)
    cv2.fillPoly(img, [a], col, cv2.LINE_AA, shift=4)
    if edge is not None: cv2.polylines(img, [a], True, edge, thick, cv2.LINE_AA, shift=4)

def blade(cx, cy, ang, r0, r1, wmax, skew=0.5):
    """skewed blade outline in polar coords (front view)"""
    pts = []
    n = 22
    for i in range(n + 1):
        r = r0 + (r1 - r0) * i / n
        f = i / n
        w = wmax * math.sin(math.pi * min(1, f * 0.85 + 0.1)) * (1 - 0.35 * f)
        a = ang + skew * f * f + w / max(r, 1)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    for i in range(n, -1, -1):
        r = r0 + (r1 - r0) * i / n
        f = i / n
        w = wmax * math.sin(math.pi * min(1, f * 0.85 + 0.1)) * (1 - 0.35 * f)
        a = ang + skew * f * f - w / max(r, 1)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts

class Particles:
    def __init__(self, n=140, seed=3):
        r = np.random.default_rng(seed)
        self.p = r.uniform([0, 0, 1, 0], [W, H, 4, 6.28], (n, 4))
    def draw(self, img, t, vx=8.0, vy=-14.0, col=(230, 220, 190)):
        for x, y, s, ph in self.p:
            px = (x + vx * t * s + 12 * math.sin(t * 0.7 + ph)) % W
            py = (y + vy * t * s) % H
            cv2.circle(img, (int(px), int(py)), int(s), col, -1, cv2.LINE_AA)

# ------------------------------------------------------------------ c1: front view, giant bronze propeller turning
def c1():
    bg = water_bg(); pr = Particles(160, 5); wr = writer('c1')
    cx, cy = 540, 825
    for fi in range(12 * FPS):
        t = fi / FPS; img = bg.copy()
        # hull bottom silhouette above
        hull = np.array([P(0, 0), P(1080, 0), P(1080, 300), P(760, 360), P(540, 380), P(320, 360), P(0, 300)], np.int32)
        cv2.fillPoly(img, [hull], (28, 22, 18), cv2.LINE_AA, shift=4)
        cv2.rectangle(img, (515, 360), (565, 700), (35, 30, 26), -1)            # shaft bracket / stern tube
        rot = t * 2 * math.pi * 0.22
        frame = img.astype(np.uint8)
        # shadow
        sh = frame.copy()
        for k in range(4):
            poly(sh, blade(cx + 18, cy + 22, rot + k * math.pi / 2, 70, 470, 170), (20, 12, 5))
        frame = cv2.addWeighted(frame, 0.55, sh, 0.45, 0)
        for k in range(4):
            a = rot + k * math.pi / 2
            poly(frame, blade(cx, cy, a, 70, 470, 170), BRONZE, BRONZE_D, 4)
            poly(frame, blade(cx, cy, a + 0.05, 110, 430, 60), BRONZE_L)           # highlight streak
        # hub (boss) + cap
        cv2.circle(frame, (cx, cy), 112, BRONZE_D, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 96, BRONZE, -1, cv2.LINE_AA)
        # boss cap fins: small, between the blades, turning with them
        for k in range(4):
            a = rot + k * math.pi / 2 + math.pi / 4
            poly(frame, blade(cx, cy, a, 40, 165, 34, skew=0.35), (80, 195, 250), (25, 80, 130), 3)
        cv2.circle(frame, (cx, cy), 44, BRONZE_L, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx - 12, cy - 12), 14, (200, 240, 255), -1, cv2.LINE_AA)
        # bubbles off the blade tips
        for k in range(4):
            a = rot + k * math.pi / 2 + 0.5
            for j in range(10):
                aa = a - j * 0.09; rr = 470 + j * 4
                cv2.circle(frame, (int(cx + rr * math.cos(aa)), int(cy + rr * math.sin(aa))), max(2, 9 - j // 2), (235, 230, 215), 2, cv2.LINE_AA)
        pr.draw(frame, t)
        vign = np.clip(1.15 - ((XX - W / 2) ** 2 / (W * 0.9) ** 2 + (YY - H * 0.45) ** 2 / (H * 0.7) ** 2), 0.35, 1)[..., None]
        frame = (frame * vign).astype(np.uint8)
        wr.stdin.write(frame.tobytes())
    wr.stdin.close(); wr.wait()

# ------------------------------------------------------------------ side view (c2 without fins, c3 with fins)
def side(name, fins, dur=9):
    bg = water_bg(); pr = Particles(120, 9); wr = writer(name)
    hx, hy = 330, 900                                           # hub cap tip
    streak = np.random.default_rng(4).uniform([0, 500, 0.6], [W, 1500, 1.4], (60, 3))
    for fi in range(dur * FPS):
        t = fi / FPS
        img = bg.copy().astype(np.uint8)
        # hull + stern + shaft (ship moves to the left, water flows to the right)
        cv2.fillPoly(img, [np.array([(0, 0), (520, 0), (430, 420), (300, 640), (0, 700)], np.int32)], (28, 22, 18), cv2.LINE_AA)
        cv2.rectangle(img, (0, hy - 26), (230, hy + 26), (70, 70, 72), -1)      # shaft
        # rudder behind propeller
        cv2.fillPoly(img, [np.array([(610, 560), (700, 560), (700, 1250), (630, 1230)], np.int32)], (40, 36, 32), cv2.LINE_AA)
        # flow streaks
        for x, y, s in streak:
            px = (x + 260 * t * s) % (W + 200) - 100
            yy = y + 14 * math.sin(px / 90 + y)
            ln = 70 * s
            cv2.line(img, (int(px), int(yy)), (int(px + ln), int(yy)), (200, 185, 140), 2, cv2.LINE_AA)
        # propeller edge-on: 4 blades whose projected length changes as they turn
        rot = t * 2 * math.pi * 0.7
        for k in range(4):
            a = rot + k * math.pi / 2
            L = 420 * math.sin(a); dz = math.cos(a)
            col = BRONZE if dz > 0 else BRONZE_D
            w = 30 + 34 * abs(dz)
            pts = [(200 - w * 0.4, hy), (200 + w * 0.6, hy), (200 + w * 0.9 + 10, hy - L * 0.98), (200 - w * 0.2, hy - L)]
            poly(img, pts, col, (25, 70, 110), 3)
        # hub + boss cap (cone pointing right)
        cv2.rectangle(img, (170, hy - 70), (260, hy + 70), BRONZE_D, -1)
        poly(img, [(260, hy - 70), (hx + 40, hy - 22), (hx + 52, hy), (hx + 40, hy + 22), (260, hy + 70)], BRONZE, (25, 70, 110), 3)
        if fins:
            for k in range(4):
                a = rot * 1.0 + k * math.pi / 2
                L = 85 * math.sin(a); dz = math.cos(a)
                if abs(L) < 6: continue
                cxp = 300
                poly(img, [(cxp - 22, hy - L * 0.2), (cxp + 18, hy - L * 0.25), (cxp + 32, hy - L), (cxp - 6, hy - L * 1.02)],
                     (80, 195, 250) if dz > 0 else (50, 140, 200), (25, 80, 130), 2)
        # hub vortex
        x0 = hx + 60
        if not fins:
            for i in range(240):                                 # twisting rope of bubbles going downstream
                s = i / 240.0
                x = x0 + s * (W - x0 + 60)
                r = 18 + 40 * s
                ph = -t * 11 + s * 26
                y = hy + r * math.sin(ph); z = math.cos(ph)
                c = (235, 228, 210) if z > 0 else (170, 160, 140)
                cv2.circle(img, (int(x), int(y)), int(4 + 4 * s + 2 * z), c, -1, cv2.LINE_AA)
            # core glow
            core = np.zeros((H // 4, W // 4), np.float32)
            cv2.line(core, (x0 // 4, hy // 4), (W // 4, hy // 4), 1.0, 6)
            core = cv2.resize(cv2.GaussianBlur(core, (0, 0), 4), (W, H))[..., None] * 0.35
            img = (img * (1 - core) + np.array([240, 235, 220], np.float32) * core).astype(np.uint8)
        else:
            for i in range(70):                                  # short, weak swirls that die out quickly
                s = i / 70.0
                x = x0 + s * 170
                r = 14 * (1 - s)
                ph = -t * 11 + s * 20
                y = hy + r * math.sin(ph)
                cv2.circle(img, (int(x), int(y)), max(1, int(5 * (1 - s))), (225, 220, 200), -1, cv2.LINE_AA)
            for k in range(6):                                   # broken little eddies drifting away
                ex = (x0 + 200 + k * 95 + 120 * t) % (W - x0 - 150) + x0 + 150
                ey = hy + (-1) ** k * 40
                cv2.ellipse(img, (int(ex), int(ey)), (14, 9), (t * 300 + k * 40) % 360, 0, 250, (210, 200, 175), 2, cv2.LINE_AA)
            # thrust arrows (push the ship forward = to the left)
            pulse = 0.5 + 0.5 * math.sin(t * 4)
            for j, yy in enumerate((hy - 330, hy + 330)):
                L = 150 + 30 * pulse
                cv2.arrowedLine(img, (560, yy), (int(560 - L), yy), (0, 214, 255), 16, cv2.LINE_AA, tipLength=0.35)
        pr.draw(img, t, vx=60)
        wr.stdin.write(img.tobytes())
    wr.stdin.close(); wr.wait()

# ------------------------------------------------------------------ c4: container ship at sea
def c4(dur=9):
    sky = grad((235, 200, 150), (215, 225, 240))
    wr = writer('c4')
    cols = [(60, 60, 200), (180, 110, 40), (40, 150, 60), (40, 170, 230), (150, 150, 150), (90, 60, 150)]
    stack = rng.integers(0, len(cols), (5, 16))
    for fi in range(dur * FPS):
        t = fi / FPS
        img = sky.copy()
        sea_y = 1150
        sea = grad((150, 110, 40), (90, 55, 15))
        img[sea_y:] = sea[sea_y:]
        img = img.astype(np.uint8)
        sx = 1180 - t * 55                                       # ship moves left
        base = sea_y + 20
        # hull
        hull = [(sx - 820, base - 120), (sx + 120, base - 120), (sx + 40, base + 60), (sx - 760, base + 60), (sx - 880, base - 60)]
        poly(img, hull, (45, 40, 160), None)
        poly(img, [(sx - 860, base - 120), (sx + 120, base - 120), (sx + 110, base - 95), (sx - 850, base - 95)], (40, 35, 35))
        # containers
        for r in range(5):
            for c in range(16):
                x = sx - 760 + c * 48; y = base - 120 - (r + 1) * 30
                if c in (5, 11): continue
                cv2.rectangle(img, (int(x), int(y)), (int(x + 44), int(y + 27)), cols[stack[r, c]], -1)
        # bridge at the back (right side since it moves left)
        cv2.rectangle(img, (int(sx - 40), base - 330), (int(sx + 60), base - 120), (235, 235, 235), -1)
        for k in range(5): cv2.rectangle(img, (int(sx - 30), base - 320 + k * 40), (int(sx + 50), base - 305 + k * 40), (90, 70, 50), -1)
        # waves + wake
        for k in range(0, W, 6):
            for row in range(8):
                yy = sea_y + 40 + row * 95 + 8 * math.sin(k / 55 + t * 2 + row)
                cv2.line(img, (k, int(yy)), (k + 4, int(yy)), (200, 170, 120), 2)
        for j in range(30):
            wx = sx + 60 + j * 22 + 10 * math.sin(t * 3 + j)
            cv2.circle(img, (int(wx), int(base + 50 + (j % 3) * 10)), 6 + j // 6, (245, 245, 240), -1, cv2.LINE_AA)
        wr.stdin.write(img.tobytes())
    wr.stdin.close(); wr.wait()

if __name__ == '__main__':
    c1(); side('c2', False); side('c3', True); c4(); print('anim ok')
