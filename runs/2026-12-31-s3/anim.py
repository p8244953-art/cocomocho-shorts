"""Original Eng Fact animations for 2026-12-31-s3 (what closed freight wagons carry: new cars in auto-carrier rakes).
Illustrations, not footage.
a1 (12 s): side view, a long closed freight train runs past hills; from 2.6 s the wagon walls turn see-through and show
    new cars on two levels inside; the train slows down.
a2 (8 s): cutaway of one wagon: the middle deck (with cars on it) rises, and a taller SUV drives in underneath.
a3 (8 s): wagon end doors close and lock, then rain falls on the closed roof; the cars inside stay dry (green tick)."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
# BGR
WAG = (40, 55, 120); WAG_D = (30, 40, 90); ROOF = (120, 120, 125); WHITE = (240, 240, 240); BLACK = (25, 25, 25)
YEL = (0, 205, 255); GREEN = (60, 200, 60); RAIL = (150, 150, 155); BAL = (95, 100, 110)
CARC = [(40, 40, 210), (230, 230, 230), (200, 120, 30), (150, 150, 150), (40, 160, 230), (160, 60, 160), (40, 150, 60)]

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def grad(top, bottom, h, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).copy()

def car(img, x, yb, L, col, tall=False, s=1.0):
    """Small side-view car facing right, rear at x, wheels on yb, length L."""
    h = (0.42 if tall else 0.32) * L; r = 0.11 * L
    body = np.array([[x, yb - r * 0.9], [x, yb - h * 0.62], [x + 0.18 * L, yb - h * 0.66], [x + 0.3 * L, yb - h],
                     [x + 0.72 * L, yb - h], [x + 0.85 * L, yb - h * 0.6], [x + L, yb - h * 0.52], [x + L, yb - r * 0.9]], np.int32)
    cv2.fillPoly(img, [body], col, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[x + 0.33 * L, yb - h * 0.93], [x + 0.69 * L, yb - h * 0.93], [x + 0.8 * L, yb - h * 0.64],
                                 [x + 0.24 * L, yb - h * 0.64]], np.int32)], (110, 80, 50), cv2.LINE_AA)
    cv2.line(img, (int(x + 0.51 * L), int(yb - h * 0.93)), (int(x + 0.51 * L), int(yb - h * 0.64)), col, max(2, int(L / 60)))
    for wx in (x + 0.2 * L, x + 0.8 * L):
        cv2.circle(img, (int(wx), int(yb - r)), int(r), BLACK, -1, cv2.LINE_AA)
        cv2.circle(img, (int(wx), int(yb - r)), int(r * 0.5), (160, 160, 160), -1, cv2.LINE_AA)

def bogie(img, x, yb, t, sp):
    for k in (0, 80):
        c = (int(x + k), int(yb - 26))
        cv2.circle(img, c, 26, (50, 50, 50), -1, cv2.LINE_AA); cv2.circle(img, c, 10, (150, 150, 150), -1, cv2.LINE_AA)
        a = -sp * t / 26
        cv2.line(img, c, (int(c[0] + 20 * math.cos(a)), int(c[1] + 20 * math.sin(a))), (90, 90, 90), 4)

def wagon(img, x, yb, L, Hh, see, t, sp, seed):
    """Closed auto-carrier wagon, left edge x, rails at yb. see = 0..1 walls see-through."""
    top = yb - 60 - Hh; bot = yb - 60; mid = (top + bot) // 2 + 8
    x, L = int(x), int(L)
    bogie(img, x + 50, yb, t, sp); bogie(img, x + L - 130, yb, t, sp)
    cv2.rectangle(img, (x, bot), (x + L, bot + 18), (40, 40, 40), -1)
    inside = img.copy()
    cv2.rectangle(inside, (x, top), (x + L, bot), (60, 60, 70), -1)
    cv2.rectangle(inside, (x + 4, mid - 8), (x + L - 4, mid), YEL, -1)                 # middle deck
    rng = np.random.default_rng(seed); cl = (L - 28) // 3 - 14
    for lev, yb2 in ((0, bot), (1, mid - 8)):
        for k in range(3):
            car(inside, x + 14 + k * (cl + 14), yb2, cl, CARC[int(rng.integers(0, len(CARC)))])
    wall = img.copy()
    cv2.rectangle(wall, (x, top), (x + L, bot), WAG, -1)
    for k in range(1, 8):
        xx = x + k * L // 8; cv2.line(wall, (xx, top + 8), (xx, bot - 8), WAG_D, 4)
    cv2.rectangle(wall, (x, top + Hh // 2 - 14), (x + L, top + Hh // 2 + 14), (60, 80, 160), -1)
    cv2.putText(wall, 'AUTO', (x + L // 2 - 90, top + Hh // 2 + 90), cv2.FONT_HERSHEY_DUPLEX, 2.0, (200, 200, 210), 3, cv2.LINE_AA)
    a = 1 - 0.8 * see
    x0c, x1c = max(0, x), min(W, x + L)
    if x1c > x0c:
        img[top:bot, x0c:x1c] = cv2.addWeighted(wall[top:bot, x0c:x1c], a, inside[top:bot, x0c:x1c], 1 - a, 0)
    cv2.rectangle(img, (x - 6, top - 18), (x + L + 6, top + 4), ROOF, -1)               # roof
    cv2.rectangle(img, (x, top), (x + L, bot), WAG_D, 4)
    cv2.line(img, (x + L, bot - 30), (x + L + 22, bot - 30), (40, 40, 40), 10)          # coupler

def loco(img, x, yb, t, sp):
    x = int(x); top = yb - 60 - 400; bot = yb - 60
    bogie(img, x + 60, yb, t, sp); bogie(img, x + 390, yb, t, sp)
    cv2.rectangle(img, (x, bot), (x + 560, bot + 18), (40, 40, 40), -1)
    cv2.fillPoly(img, [np.array([[x, top + 40], [x + 470, top + 40], [x + 560, top + 150], [x + 560, bot], [x, bot]], np.int32)], (40, 60, 200), cv2.LINE_AA)
    cv2.rectangle(img, (x, bot - 120), (x + 560, bot - 80), (0, 200, 255), -1)
    cv2.fillPoly(img, [np.array([[x + 440, top + 70], [x + 490, top + 70], [x + 540, top + 150], [x + 440, top + 150]], np.int32)], (110, 80, 50), cv2.LINE_AA)
    cv2.rectangle(img, (x + 120, top), (x + 300, top + 40), (90, 90, 90), -1)          # pantograph base
    cv2.line(img, (x + 210, top), (x + 260, top - 70), (60, 60, 60), 6); cv2.line(img, (x + 260, top - 70), (x + 200, top - 110), (60, 60, 60), 6)
    cv2.circle(img, (x + 548, bot - 40), 14, (200, 255, 255), -1, cv2.LINE_AA)

def scene_bg(yb):
    sky = grad((200, 150, 90), (235, 215, 190), yb - 200)
    land = grad((90, 150, 110), (60, 110, 80), H - (yb - 200))
    img = np.concatenate([sky, land]).astype(np.uint8)
    return img

def a1():
    w = writer('a1'); n = 12 * FPS; yb = 1180
    base = scene_bg(yb)
    L, Hh, gap = 780, 560, 26
    for f in range(n):
        t = f / FPS
        img = base.copy()
        # hills (parallax)
        off = -(40 * t) % 900
        for k in range(-1, 3):
            cx = int(k * 900 + off + 300)
            cv2.ellipse(img, (cx, yb - 200), (520, 260), 0, 180, 360, (110, 140, 120), -1, cv2.LINE_AA)
        # overhead wire poles
        sp = 900 * (1 - ease((t - 6.5) / 4.5)) + 60
        # distance travelled (integral approx)
        dist = sum(900 * (1 - ease((k / FPS - 6.5) / 4.5)) + 60 for k in range(f)) / FPS
        for k in range(-1, 6):
            px = int((k * 520 - dist) % 3120) - 300
            cv2.line(img, (px, yb - 640), (px, yb - 40), (90, 90, 90), 10)
            cv2.line(img, (px - 60, yb - 600), (px + 60, yb - 600), (90, 90, 90), 6)
        cv2.line(img, (0, yb - 600), (W, yb - 600), (60, 60, 60), 2)
        cv2.rectangle(img, (0, yb - 6), (W, yb + 60), BAL, -1)
        cv2.rectangle(img, (0, yb - 6), (W, yb + 4), RAIL, -1)
        for k in range(30):
            sx = int((k * 60 - dist) % 1800) - 60
            cv2.rectangle(img, (sx, yb + 4), (sx + 30, yb + 20), (70, 60, 55), -1)
        # train: loco enters from right, wagons follow. Camera tracks; train front moves left.
        front = 260 - dist * 0.5  # loco nose x
        x = front
        see = ease((t - 2.6) / 1.0)
        # draw from front to back (train moving left: loco at left end)
        lx = x
        loco_x = lx
        # loco faces left: mirror by drawing on a flipped canvas region is costly; simple: draw loco then flip region
        tmp = np.zeros_like(img); loco(tmp, W - (loco_x + 560), yb, t, sp)
        tmp = cv2.flip(tmp, 1); m = tmp.any(axis=2); img[m] = tmp[m]
        wx = loco_x + 560 + gap
        for i in range(8):
            if wx > W: break
            if wx + L > 0: wagon(img, wx, yb, L, Hh, see, t, sp, seed=i + 3)
            wx += L + gap
        if see > 0.05:   # label lines
            pass
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

def a2():
    w = writer('a2'); n = 8 * FPS
    bg = grad((70, 55, 45), (40, 35, 30), H).astype(np.uint8)
    x0, x1, top, bot = 40, 1040, 520, 1300
    for f in range(n):
        t = f / FPS
        img = bg.copy()
        cv2.rectangle(img, (0, bot), (W, bot + 60), (60, 60, 60), -1)
        cv2.rectangle(img, (x0 - 10, top - 30), (x1 + 10, top), ROOF, -1)
        cv2.rectangle(img, (x0, top), (x1, bot), (65, 65, 75), -1)
        cv2.rectangle(img, (x0, top), (x1, bot), WAG, 14)
        u = ease((t - 1.0) / 2.0)
        dy = int(390 - 140 * u)                        # middle deck height above floor
        deck = bot - dy
        for xx in (x0 + 30, x1 - 50):                 # posts with holes
            cv2.rectangle(img, (xx, top + 10), (xx + 20, bot), (120, 120, 120), -1)
            for k in range(8): cv2.circle(img, (xx + 10, top + 60 + k * 85), 6, (60, 60, 60), -1)
        cv2.rectangle(img, (x0 + 10, deck - 18), (x1 - 10, deck), YEL, -1)
        car(img, x0 + 80, deck - 18, 400, CARC[1]); car(img, x0 + 520, deck - 18, 400, CARC[0])
        # arrows up while moving
        if 0 < u < 1:
            for ax in (300, 780):
                cv2.arrowedLine(img, (ax, deck + 150), (ax, deck + 20), YEL, 12, cv2.LINE_AA, tipLength=0.35)
        # SUV drives in under the deck after it rises
        v = ease((t - 3.4) / 2.4)
        sx = int(-560 + (x0 + 100 + 560) * v)
        car(img, sx, bot, 520, CARC[4], tall=True)
        if t < 3.4:
            car(img, x0 + 520, bot, 400, CARC[3])
        else:
            car(img, int(x0 + 520 + 700 * ease((t - 3.4) / 0.8)) if t < 4.2 else 2000, bot, 400, CARC[3])
        # height marker
        hh = dy - 18
        cv2.line(img, (x1 - 120, bot - 4), (x1 - 120, deck + 4), WHITE, 4)
        if t > 6.2:
            a = ease((t - 6.2) / 0.4); r = int(70 * a)
            if r > 5:
                c = (900, 400)
                cv2.circle(img, c, r, GREEN, -1, cv2.LINE_AA)
                cv2.polylines(img, [np.array([[c[0] - 32, c[1]], [c[0] - 8, c[1] + 26], [c[0] + 36, c[1] - 26]], np.int32)], False, WHITE, 12, cv2.LINE_AA)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

def a3():
    w = writer('a3'); n = 8 * FPS
    bg = grad((110, 90, 80), (70, 60, 55), H).astype(np.uint8)
    x0, x1, top, bot = 60, 1020, 560, 1260
    rng = np.random.default_rng(5)
    drops = np.stack([rng.uniform(0, W, 160), rng.uniform(0, H, 160)], 1)
    for f in range(n):
        t = f / FPS
        img = bg.copy()
        cv2.rectangle(img, (0, bot + 60), (W, H), (70, 70, 72), -1)
        # wagon end view: inside visible through open doors
        cv2.rectangle(img, (x0, top), (x1, bot), (60, 60, 70), -1)
        cv2.rectangle(img, (x0, (top + bot) // 2), (x1, (top + bot) // 2 + 16), YEL, -1)
        # car rears (two levels)
        for (cx, cyb, col) in ((300, (top + bot) // 2, CARC[0]), (760, (top + bot) // 2, CARC[2]), (300, bot, CARC[1]), (760, bot, CARC[4])):
            cv2.rectangle(img, (cx - 150, cyb - 200), (cx + 150, cyb - 40), col, -1)
            cv2.rectangle(img, (cx - 110, cyb - 190), (cx + 110, cyb - 120), (110, 80, 50), -1)
            cv2.rectangle(img, (cx - 150, cyb - 100), (cx - 110, cyb - 80), (40, 40, 230), -1)
            cv2.rectangle(img, (cx + 110, cyb - 100), (cx + 150, cyb - 80), (40, 40, 230), -1)
            cv2.rectangle(img, (cx - 140, cyb - 40), (cx - 90, cyb), BLACK, -1); cv2.rectangle(img, (cx + 90, cyb - 40), (cx + 140, cyb), BLACK, -1)
        # doors swing closed (slide in from both sides)
        u = ease((t - 0.4) / 1.6)
        half = (x1 - x0) // 2
        dw = int(half * u)
        cv2.rectangle(img, (x0, top), (x0 + dw, bot), WAG, -1); cv2.rectangle(img, (x1 - dw, top), (x1, bot), WAG, -1)
        for k in range(1, 5):
            cv2.line(img, (x0, top + k * 140), (x0 + dw, top + k * 140), WAG_D, 5); cv2.line(img, (x1 - dw, top + k * 140), (x1, top + k * 140), WAG_D, 5)
        cv2.rectangle(img, (x0, top), (x1, bot), WAG_D, 10)
        cv2.rectangle(img, (x0 - 20, top - 50), (x1 + 20, top), ROOF, -1)
        cv2.rectangle(img, (x0 - 30, bot), (x1 + 30, bot + 60), (40, 40, 40), -1)
        # lock
        if t > 2.0:
            a = ease((t - 2.0) / 0.5); cx, cy = W // 2, (top + bot) // 2
            s = 0.6 + 0.4 * a
            cv2.ellipse(img, (cx, int(cy - 40 * s)), (int(45 * s), int(55 * s)), 0, 180, 360, (200, 200, 200), int(16 * s), cv2.LINE_AA)
            cv2.rectangle(img, (int(cx - 70 * s), int(cy - 40 * s)), (int(cx + 70 * s), int(cy + 70 * s)), YEL, -1)
            cv2.circle(img, (cx, int(cy + 10 * s)), int(14 * s), BLACK, -1)
        # rain from 3.2 s
        if t > 3.2:
            k = min(1, (t - 3.2) / 0.6)
            for i, (dx, dy) in enumerate(drops[: int(160 * k)]):
                y = (dy + t * 1900) % H; x = dx
                if top - 50 < y < bot + 60 and x0 - 20 < x < x1 + 20:
                    if y < top - 30:
                        cv2.circle(img, (int(x), int(top - 52)), 5, (230, 210, 190), -1)
                    continue
                cv2.line(img, (int(x), int(y)), (int(x - 6), int(y + 40)), (230, 210, 190), 3, cv2.LINE_AA)
        if t > 5.4:
            a = ease((t - 5.4) / 0.4); r = int(70 * a)
            if r > 5:
                c = (880, 470)
                cv2.circle(img, c, r, GREEN, -1, cv2.LINE_AA)
                cv2.polylines(img, [np.array([[c[0] - 32, c[1]], [c[0] - 8, c[1] + 26], [c[0] + 36, c[1] - 26]], np.int32)], False, WHITE, 12, cv2.LINE_AA)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['a1', 'a2', 'a3']): globals()[name]()
    print('anim ok')
