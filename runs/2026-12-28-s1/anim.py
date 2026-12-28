"""Original Eng Fact animations for 2026-12-28-s1 (why big orange balls hang on high-voltage power lines: aerial marker balls).
Writes clips/c1..c3.mp4 (1080x1920, 30 fps). Illustrations, not footage.
c1: a high-voltage line crossing a river valley between two lattice towers; orange / white / orange marker balls on the
    top (earth) wire; camera slowly pushes in; a helicopter flies across in the distance.
c2: pilot's view flying low over a valley: the thin wire is almost invisible (0-4.5 s); then the marker balls show up
    and the helicopter climbs over the line (4.5-9 s).
c3: close-up: the two halves of a marker ball close around the wire and are bolted together."""
import os, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
MUKTA = os.path.join(HERE, '..', '..', 'fonts', 'Mukta-ExtraBold.ttf')
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
ORANGE = (0, 110, 255); WHITE = (245, 245, 245); YELLOWB = (0, 210, 255)   # BGR

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def grad(top, bottom, y0=0, y1=H):
    k = np.clip((YY - y0) / max(1, (y1 - y0)), 0, 1)[..., None]
    return np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k

def ball(img, c, r, col, shade=True):
    x, y = int(c[0]), int(c[1]); r = max(2, int(r))
    cv2.circle(img, (x, y), r, col, -1, cv2.LINE_AA)
    if shade and r > 5:
        dark = tuple(int(v * 0.6) for v in col)
        cv2.ellipse(img, (x, y), (r, r), 0, 20, 160, dark, max(2, r // 4), cv2.LINE_AA)
        cv2.circle(img, (x - r // 3, y - r // 3), max(2, r // 4), (255, 255, 255), -1, cv2.LINE_AA)

def catenary(p0, p1, sag, n=80):
    pts = []
    for i in range(n + 1):
        u = i / n
        x = p0[0] + (p1[0] - p0[0]) * u; y = p0[1] + (p1[1] - p0[1]) * u + sag * 4 * u * (1 - u)
        pts.append((x, y))
    return pts

def tower(img, base_x, base_y, h, w, col=(70, 70, 75), th=4):
    top = base_y - h
    L = (base_x - w / 2, base_y); R = (base_x + w / 2, base_y); TL = (base_x - w * 0.12, top); TR = (base_x + w * 0.12, top)
    P = lambda p: (int(p[0]), int(p[1]))
    cv2.line(img, P(L), P(TL), col, th, cv2.LINE_AA); cv2.line(img, P(R), P(TR), col, th, cv2.LINE_AA)
    n = 7
    for k in range(n):
        u0, u1 = k / n, (k + 1) / n
        a = (L[0] + (TL[0] - L[0]) * u0, base_y - h * u0); b = (R[0] + (TR[0] - R[0]) * u0, base_y - h * u0)
        c = (L[0] + (TL[0] - L[0]) * u1, base_y - h * u1); d = (R[0] + (TR[0] - R[0]) * u1, base_y - h * u1)
        cv2.line(img, P(a), P(d), col, max(1, th - 2), cv2.LINE_AA); cv2.line(img, P(b), P(c), col, max(1, th - 2), cv2.LINE_AA)
        cv2.line(img, P(a), P(b), col, max(1, th - 2), cv2.LINE_AA)
    arms = []
    for frac, span in ((0.62, 1.6), (0.80, 1.3), (1.0, 0.7)):
        y = base_y - h * frac
        cv2.line(img, (int(base_x - w * span / 2), int(y)), (int(base_x + w * span / 2), int(y)), col, th, cv2.LINE_AA)
        arms.append((y, w * span / 2))
    peak = (base_x, top - h * 0.08)
    cv2.line(img, P(TL), P(peak), col, th, cv2.LINE_AA); cv2.line(img, P(TR), P(peak), col, th, cv2.LINE_AA)
    return arms, peak

def helicopter(img, c, s, col=(40, 40, 45), t=0.0):
    x, y = c
    cv2.ellipse(img, (int(x), int(y)), (int(38 * s), int(18 * s)), 0, 0, 360, col, -1, cv2.LINE_AA)
    cv2.line(img, (int(x - 30 * s), int(y)), (int(x - 95 * s), int(y - 6 * s)), col, max(2, int(6 * s)), cv2.LINE_AA)
    cv2.line(img, (int(x - 95 * s), int(y - 6 * s)), (int(x - 100 * s), int(y - 22 * s)), col, max(2, int(5 * s)), cv2.LINE_AA)
    cv2.line(img, (int(x), int(y - 18 * s)), (int(x), int(y - 26 * s)), col, max(2, int(4 * s)), cv2.LINE_AA)
    k = abs(math.sin(t * 40)) * 0.6 + 0.4
    cv2.line(img, (int(x - 70 * s * k), int(y - 27 * s)), (int(x + 70 * s * k), int(y - 27 * s)), col, max(2, int(3 * s)), cv2.LINE_AA)
    cv2.line(img, (int(x - 24 * s), int(y + 24 * s)), (int(x + 24 * s), int(y + 24 * s)), col, max(2, int(3 * s)), cv2.LINE_AA)

def hills(img, base, amp, f1, f2, col, ph=0.0):
    pts = [(0, H)] + [(x, base - amp * (0.6 + 0.4 * math.sin(x / f1 + ph)) - amp * 0.3 * math.sin(x / f2 + 2 * ph)) for x in range(-20, W + 40, 20)] + [(W, H)]
    cv2.fillPoly(img, [np.array(pts, np.int32)], col, cv2.LINE_AA)

# ------------------------------------------------------------------ c1: valley crossing, push-in
def c1():
    p = writer('c1'); n = 9 * FPS
    for f in range(n):
        t = f / FPS; z = 1.0 + 0.16 * ease(t / 9)
        img = grad((235, 190, 120), (240, 225, 200), 0, 1100).astype(np.uint8)            # sky (BGR: blue to pale)
        hills(img, 1050, 160, 160, 63, (120, 135, 110))
        hills(img, 1180, 120, 120, 41, (80, 110, 70), 1.3)
        # river in the valley
        cv2.fillPoly(img, [np.array([(0, 1500), (W, 1420), (W, 1560), (0, 1650)], np.int32)], (170, 140, 90), cv2.LINE_AA)
        for k in range(6):
            xx = int((k * 210 + t * 60) % (W + 200)) - 100
            cv2.line(img, (xx, 1530 - xx // 14), (xx + 90, 1530 - (xx + 90) // 14), (210, 190, 150), 4, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([(0, 1650), (W, 1560), (W, H), (0, H)], np.int32)], (60, 95, 55), cv2.LINE_AA)
        armsL, peakL = tower(img, 120, 1620, 980, 190, (60, 60, 66), 6)
        armsR, peakR = tower(img, 975, 1520, 900, 170, (60, 60, 66), 6)
        for (yl, sl), (yr, sr) in zip(armsL, armsR):
            for side in (-1, 1):
                a = (120 + side * sl, yl + 30); b = (975 + side * sr, yr + 30)
                pts = catenary(a, b, 260)
                cv2.polylines(img, [np.array(pts, np.int32)], False, (55, 55, 60), 3, cv2.LINE_AA)
        top = catenary(peakL, peakR, 230)
        cv2.polylines(img, [np.array(top, np.int32)], False, (50, 50, 55), 4, cv2.LINE_AA)
        # helicopter far away crossing (below the wire level)
        hx = -150 + (t / 9) * (W + 300)
        helicopter(img, (hx, 1180 + 20 * math.sin(t)), 0.55, (55, 55, 60), t)
        for i, u in enumerate((0.3, 0.5, 0.7)):
            x, y = top[int(u * (len(top) - 1))]
            ball(img, (x, y + 24), 26, ORANGE if i != 1 else WHITE)
        # push-in around the middle ball
        cx, cy = top[len(top) // 2]
        M = cv2.getRotationMatrix2D((cx, cy + 24), 0, z)
        img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

# ------------------------------------------------------------------ c2: pilot's view, wire invisible, then balls
def c2():
    p = writer('c2'); n = 9 * FPS
    rng = np.random.default_rng(1228)
    trees = [(rng.uniform(-1, 1), rng.uniform(0, 1)) for _ in range(140)]
    for f in range(n):
        t = f / FPS
        climb = ease((t - 6.0) / 2.2) if t > 6.0 else 0.0
        hor = 760 + 420 * climb                                                     # horizon moves down as the nose rises
        img = grad((230, 200, 150), (235, 230, 215), 0, hor).astype(np.uint8)
        g = grad((90, 120, 80), (50, 80, 45), hor, H).astype(np.uint8); img[int(hor):] = g[int(hor):]
        hills(img, hor + 10, 120, 150, 57, (110, 125, 105))
        # trees rushing towards the viewer
        for (u, d0) in trees:
            d = (d0 + t * 0.12) % 1.0; s = 0.05 + d ** 2.5 * 2.2
            x = W / 2 + u * 900 * s; y = hor + 40 + (H - hor) * min(1.2, d ** 2.5 * 1.1)
            if y > H + 80: continue
            cv2.circle(img, (int(x), int(y)), max(2, int(30 * s)), (40, 70, 35), -1, cv2.LINE_AA)
        # the power line ahead: towers at the sides, wire across the sky; gets closer
        appr = min(1.0, t / 8.0)
        s = 0.25 + 0.9 * appr ** 1.6
        wy = hor - 170 * s - 120 * climb * 0
        lx, rx = W / 2 - 700 * s, W / 2 + 700 * s
        tower(img, lx, hor + 40 * s, 420 * s, 90 * s, (70, 72, 78), max(1, int(4 * s)))
        tower(img, rx, hor + 40 * s, 420 * s, 90 * s, (70, 72, 78), max(1, int(4 * s)))
        pts = catenary((lx, hor - 400 * s), (rx, hor - 400 * s), 120 * s)
        # phase 1 the wire is a faint 1-2 px line, close in colour to the sky
        if t < 4.5:
            col = (200, 190, 170)
        else:
            col = (90, 90, 95)
        cv2.polylines(img, [np.array(pts, np.int32)], False, col, max(1, int(2 * s)), cv2.LINE_AA)
        if t >= 4.5:
            pop = ease((t - 4.5) / 0.6)
            for i, u in enumerate((0.25, 0.5, 0.75)):
                x, y = pts[int(u * (len(pts) - 1))]
                ball(img, (x, y + 30 * s), 34 * s * pop, ORANGE if i != 1 else WHITE)
        # cockpit frame
        cv2.rectangle(img, (0, 0), (W, H), (25, 25, 28), 60)
        cv2.line(img, (W // 2, 0), (W // 2, 120), (25, 25, 28), 30)
        dash = np.array([(0, H - 330), (W, H - 330), (W, H), (0, H)], np.int32)
        cv2.fillPoly(img, [dash], (30, 30, 34), cv2.LINE_AA)
        for k, xx in enumerate((220, 540, 860)):
            cv2.circle(img, (xx, H - 180), 95, (55, 55, 60), -1, cv2.LINE_AA)
            cv2.circle(img, (xx, H - 180), 95, (120, 120, 125), 4, cv2.LINE_AA)
            ang = math.radians(-120 + 60 * k + 20 * math.sin(t + k) + 60 * climb)
            cv2.line(img, (xx, H - 180), (int(xx + 75 * math.cos(ang)), int(H - 180 + 75 * math.sin(ang))), (0, 210, 255), 6, cv2.LINE_AA)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

# ------------------------------------------------------------------ c3: two halves close around the wire, bolted
def c3():
    p = writer('c3'); n = 9 * FPS
    for f in range(n):
        t = f / FPS
        img = grad((225, 185, 120), (240, 220, 190)).astype(np.uint8)
        wy = 900 + int(6 * math.sin(t * 1.3))
        cv2.line(img, (-10, wy - 40), (W + 10, wy + 40), (45, 45, 50), 26, cv2.LINE_AA)
        for k in range(-10, 30):                                                     # strand lay on the conductor
            x = k * 40 + int(t * 8) % 40
            cv2.line(img, (x, wy - 40 + x * 80 // W - 12), (x + 22, wy - 40 + x * 80 // W + 12), (80, 80, 88), 3, cv2.LINE_AA)
        cx, cy = W // 2, wy
        r = 300
        close = ease((t - 0.6) / 2.4)
        gap = int(330 * (1 - close))
        for side in (-1, 1):
            off = side * gap
            ov = img.copy()
            start, end = (90, 270) if side < 0 else (-90, 90)
            cv2.ellipse(ov, (cx + off, cy), (r, r), 0, start, end, ORANGE, -1, cv2.LINE_AA)
            cv2.ellipse(ov, (cx + off, cy), (r, r), 0, start, end, (0, 70, 190), 10, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.97, img, 0.03, 0, img)
            # flange with bolt holes
            cv2.rectangle(img, (cx + off - 18 * (side > 0) - (0 if side > 0 else 0), cy - r - 30), (cx + off + 18 * (side < 0), cy - r + 60), (0, 80, 210), -1)
        cv2.circle(img, (cx - r // 3, cy - r // 3), 50, (200, 230, 255), -1, cv2.LINE_AA)
        if close > 0.98:
            k = ease((t - 3.2) / 0.8)
            for by in (cy - r + 20, cy + r - 40):
                cv2.circle(img, (cx, by), int(26 * k), (190, 190, 195), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, by), int(26 * k), (90, 90, 95), 4, cv2.LINE_AA)
        # wire passes through: redraw wire stubs outside the ball
        for x0, x1 in ((-10, cx - r - gap + 5), (cx + r + gap - 5, W + 10)):
            if x1 > x0:
                y0 = wy - 40 + (x0 * 80) // W; y1 = wy - 40 + (x1 * 80) // W
                cv2.line(img, (x0, y0), (x1, y1), (45, 45, 50), 26, cv2.LINE_AA)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['c1', 'c2', 'c3']):
        globals()[name](); print('ok', name)
