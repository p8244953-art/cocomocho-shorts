"""Original Eng Fact animations for 2026-12-30-s3 (why tugboats hang tyres). Illustrations, not footage.
a1 (12 s): side view at sea level: a red tugboat with a row of black tyres hung along its side and a thick tyre fender on
    its bow bobs on waves and pushes against a huge grey ship hull; the bow tyres squash on contact, the hull moves.
a2 (9 s): top view of a harbour: a big ship is pushed sideways and turned by two tugs (tyre fenders on their bows).
a3 (7 s): close-up: steel bow without tyres hits the steel hull -> red flash and a dent; then the same with tyres -> tyres
    squash, no damage (green tick)."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
# BGR colours
SEA_T, SEA_B = (150, 110, 40), (90, 60, 20)
SKY_T, SKY_B = (230, 190, 140), (245, 225, 200)
HULL = (95, 90, 85); HULL_D = (60, 58, 55); ANTIF = (40, 40, 150)
TUG = (40, 50, 200); TUG_D = (30, 35, 150); WHITE = (245, 245, 245); TYRE = (25, 25, 25); TYRE_H = (70, 70, 70)
YEL = (0, 210, 255); RED = (40, 40, 230); GREEN = (60, 200, 60)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def lerp(a, b, u): return a + (b - a) * u
def grad(top, bottom, h, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).copy()

def tyre(img, cx, cy, rx, ry, squash=0.0):
    rx2 = int(rx * (1 - 0.35 * squash)); ry2 = int(ry * (1 + 0.12 * squash))
    cv2.ellipse(img, (int(cx), int(cy)), (rx2, ry2), 0, 0, 360, TYRE, -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(cx), int(cy)), (max(2, int(rx2 * 0.55)), max(2, int(ry2 * 0.55))), 0, 0, 360, TYRE_H, 3, cv2.LINE_AA)
    for k in range(8):   # tread marks
        a = k * math.pi / 4
        cv2.line(img, (int(cx + rx2 * 0.8 * math.cos(a)), int(cy + ry2 * 0.8 * math.sin(a))),
                 (int(cx + rx2 * 0.97 * math.cos(a)), int(cy + ry2 * 0.97 * math.sin(a))), TYRE_H, 3, cv2.LINE_AA)

def waves(img, y0, t, amp=10, col=(200, 170, 110)):
    xs = np.arange(0, W + 20, 20)
    for row in range(6):
        yy = y0 + row * 80
        pts = np.array([[x, int(yy + amp * math.sin(x / 60 + t * 2 + row))] for x in xs], np.int32)
        cv2.polylines(img, [pts], False, col, 3, cv2.LINE_AA)

# ------------------------------------------------------------------ a1: side view, tug with tyres pushes the hull
def tug_side(img, x, y, t, squash, bob):
    """Tug facing right; (x, y) = bow tip at waterline."""
    y = y + bob
    hull = np.array([[-560, -40], [-560, 60], [-480, 120], [-40, 120], [10, 40], [20, -40]], np.float32)
    cv2.fillPoly(img, [(hull + [x, y]).astype(np.int32)], TUG, cv2.LINE_AA)
    cv2.rectangle(img, (int(x - 560), int(y - 50)), (int(x + 20), int(y - 36)), WHITE, -1)
    # superstructure
    cv2.rectangle(img, (int(x - 430), int(y - 250)), (int(x - 150), int(y - 50)), WHITE, -1)
    cv2.rectangle(img, (int(x - 380), int(y - 380)), (int(x - 200), int(y - 250)), WHITE, -1)
    for wx in range(-370, -210, 45):
        cv2.rectangle(img, (int(x + wx), int(y - 350)), (int(x + wx + 32), int(y - 300)), (90, 60, 40), -1)
    cv2.rectangle(img, (int(x - 470), int(y - 330)), (int(x - 420), int(y - 50)), (40, 40, 40), -1)   # funnel
    cv2.rectangle(img, (int(x - 470), int(y - 330)), (int(x - 420), int(y - 300)), YEL, -1)
    # row of tyres hung along the side
    for k in range(5):
        tx = x - 520 + k * 100
        cv2.line(img, (int(tx), int(y - 40)), (int(tx), int(y - 10)), (60, 60, 60), 4)
        tyre(img, tx, y + 30 + 4 * math.sin(t * 3 + k), 44, 44)
    # thick tyre fender stack on the bow
    for k in range(3):
        tyre(img, x + 30 - 18 * squash, y - 60 + k * 75, 52, 40, squash)

def a1():
    w = writer('a1'); n = 12 * FPS
    sea_y = 1180
    sky = grad(SKY_T, SKY_B, sea_y); sea = grad(SEA_T, SEA_B, H - sea_y)
    for f in range(n):
        t = f / FPS
        img = np.concatenate([sky, sea]).astype(np.uint8)
        # big ship hull on the right, moves right a little when pushed
        contact = 2.2
        push = 0 if t < contact else 90 * ease((t - contact) / 9)
        hx = 640 + push
        cv2.rectangle(img, (int(hx), 420), (W + 400, sea_y + 260), HULL, -1)
        cv2.rectangle(img, (int(hx), sea_y - 10), (W + 400, sea_y + 260), ANTIF, -1)          # red antifouling below water
        for k in range(6):                                                                     # hull plates
            cv2.line(img, (int(hx + 60 + k * 120), 420), (int(hx + 60 + k * 120), sea_y + 250), HULL_D, 2)
        for k in range(3):
            cv2.circle(img, (int(hx + 140 + k * 150), 620), 22, (200, 200, 190), -1, cv2.LINE_AA)
        cv2.rectangle(img, (int(hx), 420), (int(hx + 16), sea_y + 260), HULL_D, -1)
        # water over the lower hull
        ov = img.copy(); cv2.rectangle(ov, (0, sea_y + 20), (W, H), SEA_B, -1); img = cv2.addWeighted(ov, 0.45, img, 0.55, 0)
        # tug approaches, then keeps pushing
        bowx = lerp(250, hx - 70, ease(min(1, t / contact))) if t < contact else hx - 70
        sq = 0 if t < contact - 0.15 else min(1, (t - contact + 0.15) / 0.3) * (0.75 + 0.15 * math.sin(t * 3))
        bob = 8 * math.sin(t * 2.2)
        tug_side(img, bowx, sea_y - 20, t, sq, bob)
        # propeller wash
        for k in range(14):
            px = bowx - 600 - k * 30 - (t * 220) % 30; py = sea_y + 90 + 12 * math.sin(k + t * 5)
            cv2.circle(img, (int(px), int(py)), 10 + k % 4 * 3, (235, 225, 210), -1, cv2.LINE_AA)
        waves(img, sea_y + 160, t)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ a2: top view, two tugs turn a big ship
def ship_top(img, cx, cy, ang, L=1250, B=230):
    c, s = math.cos(ang), math.sin(ang)
    pts = np.array([[-L / 2, -B / 2], [L / 2 - 180, -B / 2], [L / 2, 0], [L / 2 - 180, B / 2], [-L / 2, B / 2]])
    rot = lambda p: (int(cx + p[0] * c - p[1] * s), int(cy + p[0] * s + p[1] * c))
    cv2.fillPoly(img, [np.array([rot(p) for p in pts], np.int32)], HULL, cv2.LINE_AA)
    for k in range(7):    # containers
        x0 = -L / 2 + 160 + k * 120
        box = [[x0, -B / 2 + 25], [x0 + 105, -B / 2 + 25], [x0 + 105, B / 2 - 25], [x0, B / 2 - 25]]
        col = [(40, 40, 200), (180, 120, 40), (40, 160, 60), (0, 160, 230)][k % 4]
        cv2.fillPoly(img, [np.array([rot(p) for p in box], np.int32)], col, cv2.LINE_AA)
    br = [[-L / 2 + 30, -B / 2 + 20], [-L / 2 + 130, -B / 2 + 20], [-L / 2 + 130, B / 2 - 20], [-L / 2 + 30, B / 2 - 20]]
    cv2.fillPoly(img, [np.array([rot(p) for p in br], np.int32)], WHITE, cv2.LINE_AA)
    return rot

def tug_top(img, x, y, ang, squash):
    c, s = math.cos(ang), math.sin(ang)
    L, B = 230, 100
    pts = np.array([[-L / 2, -B / 2], [L / 2 - 50, -B / 2], [L / 2, 0], [L / 2 - 50, B / 2], [-L / 2, B / 2]])
    rot = lambda p: (int(x + p[0] * c - p[1] * s), int(y + p[0] * s + p[1] * c))
    cv2.fillPoly(img, [np.array([rot(p) for p in pts], np.int32)], TUG, cv2.LINE_AA)
    cab = [[-40, -32], [40, -32], [40, 32], [-40, 32]]
    cv2.fillPoly(img, [np.array([rot(p) for p in cab], np.int32)], WHITE, cv2.LINE_AA)
    for k in (-1, 0, 1):      # tyre fenders on the bow
        tyre(img, *rot((L / 2 + 8 - 10 * squash, k * 30)), 20, 20, squash)
    for k in range(4):        # tyres along both sides
        for sd in (-1, 1):
            tyre(img, *rot((-L / 2 + 30 + k * 45, sd * (B / 2 + 8))), 14, 14)

def a2():
    w = writer('a2'); n = 9 * FPS
    bg = grad((150, 115, 45), (120, 90, 30), H)
    for f in range(n):
        t = f / FPS
        img = bg.copy().astype(np.uint8)
        for k in range(10):
            yy = int((k * 210 + t * 40) % H)
            cv2.line(img, (0, yy), (W, yy + 30), (165, 130, 60), 2, cv2.LINE_AA)
        u = ease(max(0, t - 1.2) / 7.5)
        ang = math.radians(lerp(-62, -38, u))
        cx, cy = 560 + 50 * u, 960
        rot = ship_top(img, cx, cy, ang)
        sq = 0.7 if t > 1.0 else ease(t) * 0.7
        for along in (-0.32, 0.30):
            # tug sits against the ship's side (perpendicular), pushing
            px, py = rot((along * 1250, 115 + 8))
            nx, ny = -math.sin(ang), math.cos(ang)            # outward normal of the +B side
            dist = 125 + (1 - ease(min(1, t / 1.0))) * 160
            tx, ty = px + nx * dist, py + ny * dist
            tug_top(img, tx, ty, ang - math.pi / 2, sq)
            for k in range(8):   # wash behind the tug
                wx, wy = tx + nx * (130 + k * 26), ty + ny * (130 + k * 26)
                cv2.circle(img, (int(wx + 8 * math.sin(t * 7 + k)), int(wy)), 9 + k % 3 * 3, (225, 215, 195), -1, cv2.LINE_AA)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ a3: steel vs steel, then with tyres
def a3():
    w = writer('a3'); n = 7 * FPS
    for f in range(n):
        t = f / FPS
        img = grad((70, 70, 70), (40, 40, 40), H).astype(np.uint8)
        with_tyres = t >= 3.5
        tt = t - (3.5 if with_tyres else 0)
        y0 = 1000
        # labels band
        cv2.rectangle(img, (0, y0 - 330), (W, y0 + 330), (55, 55, 55), -1)
        hx = 700
        cv2.rectangle(img, (hx, y0 - 300), (W, y0 + 300), HULL, -1)
        cv2.rectangle(img, (hx, y0 - 300), (hx + 14, y0 + 300), HULL_D, -1)
        hit = 1.0
        if not with_tyres:
            bx = lerp(-200, hx - 10, ease(min(1, tt / hit)))
            bow = np.array([[-500, -170], [0, -110], [30, 0], [0, 110], [-500, 170]], np.float32) + [bx, y0]
            cv2.fillPoly(img, [bow.astype(np.int32)], TUG_D, cv2.LINE_AA)
            if tt >= hit:
                a = max(0, 1 - (tt - hit) / 1.5)
                cv2.ellipse(img, (hx + 18, y0), (40, 120), 0, 0, 360, HULL_D, -1, cv2.LINE_AA)    # dent
                ov = img.copy(); cv2.circle(ov, (hx, y0), int(90 + 240 * (1 - a)), RED, -1, cv2.LINE_AA)
                img = cv2.addWeighted(ov, 0.6 * a, img, 1 - 0.6 * a, 0)
                for k in range(12):
                    aa = k * math.pi / 6
                    r1, r2 = 60 + 150 * (1 - a), 110 + 230 * (1 - a)
                    cv2.line(img, (int(hx + r1 * math.cos(aa)), int(y0 + r1 * math.sin(aa))),
                             (int(hx + r2 * math.cos(aa)), int(y0 + r2 * math.sin(aa))), YEL, 7, cv2.LINE_AA)
                cv2.line(img, (380, y0 - 240), (580, y0 - 40), RED, 26, cv2.LINE_AA)
                cv2.line(img, (580, y0 - 240), (380, y0 - 40), RED, 26, cv2.LINE_AA)
        else:
            bx = lerp(-200, hx - 95, ease(min(1, tt / hit)))
            bow = np.array([[-500, -170], [0, -110], [30, 0], [0, 110], [-500, 170]], np.float32) + [bx, y0]
            cv2.fillPoly(img, [bow.astype(np.int32)], TUG, cv2.LINE_AA)
            sq = 0 if tt < hit - 0.1 else min(1, (tt - hit + 0.1) / 0.25) * 0.8
            for k in (-1, 0, 1):
                tyre(img, bx + 60 - 22 * sq, y0 + k * 95, 62, 48, sq)
            if tt >= hit + 0.3:
                cx, cy = 480, y0 - 160
                cv2.circle(img, (cx, cy), 80, GREEN, -1, cv2.LINE_AA)
                cv2.polylines(img, [np.array([[cx - 40, cy], [cx - 10, cy + 32], [cx + 45, cy - 35]], np.int32)], False, WHITE, 16, cv2.LINE_AA)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['a1', 'a2', 'a3']):
        globals()[name]()
        print('ok', name)
