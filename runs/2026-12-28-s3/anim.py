"""Original Eng Fact animations for 2026-12-28-s3 (helicopter wire strike protection system: cutters on the roof and chin).
Writes clips/c1..c3.mp4 (1080x1920, 30 fps). Illustrations, not footage.
c1: front view, a helicopter flies into a wire strung between two poles; the wire catches on the windshield deflector,
    slides up into the roof cutter and snaps; the two ends whip away (cut at ~2.0 s), then the flight goes on.
c2: side view: wire 1 (seen end-on as a dot) slides up the windshield deflector into the upper cutter's notch and breaks
    (0-4.5 s); wire 2 slides down the chin into the lower cutter and breaks (4.5-9 s).
c3: pilot's view flying low over Indian fields towards a power line: the thin wire is nearly invisible; a highlight
    ring shows where it is."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
# BGR
RED = (45, 45, 205); RED_D = (30, 30, 140); WHITE = (240, 240, 240); GLASS = (110, 70, 35); GLASS_L = (170, 130, 80)
STEEL = (200, 200, 205); STEEL_D = (110, 110, 118); DARK = (40, 40, 45); WIRE = (30, 30, 34); SPARK = (80, 220, 255)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def lerp(a, b, u): return a + (b - a) * u
def grad(top, bottom, y0=0, y1=H):
    k = np.clip((YY - y0) / max(1, (y1 - y0)), 0, 1)[..., None]
    return np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k
def P(p): return (int(round(p[0])), int(round(p[1])))
def poly(img, pts, col, line=None, th=4):
    a = np.array([P(p) for p in pts], np.int32)
    cv2.fillPoly(img, [a], col, cv2.LINE_AA)
    if line is not None: cv2.polylines(img, [a], True, line, th, cv2.LINE_AA)

def hills(img, base, amp, f1, f2, col, ph=0.0):
    pts = [(0, H)] + [(x, base - amp * (0.6 + 0.4 * math.sin(x / f1 + ph)) - amp * 0.3 * math.sin(x / f2 + 2 * ph)) for x in range(-20, W + 40, 20)] + [(W, H)]
    cv2.fillPoly(img, [np.array(pts, np.int32)], col, cv2.LINE_AA)

def sparks(img, c, t, seed, n=26, r=220):
    """burst of sparks at c, t = seconds since the cut"""
    if t < 0 or t > 0.9: return
    rng = np.random.default_rng(seed)
    for _ in range(n):
        a = rng.uniform(0, 2 * math.pi); v = rng.uniform(0.4, 1.0) * r
        d0 = v * min(1, t * 3.5); d1 = d0 * 0.55
        g = 160 * t * t
        p0 = (c[0] + d1 * math.cos(a), c[1] + d1 * math.sin(a) + g * 0.5)
        p1 = (c[0] + d0 * math.cos(a), c[1] + d0 * math.sin(a) + g)
        fade = 1 - t / 0.9
        col = tuple(int(v * fade + 255 * (1 - fade) * 0) for v in SPARK)
        cv2.line(img, P(p0), P(p1), col, max(2, int(6 * fade)), cv2.LINE_AA)
    if t < 0.18:
        cv2.circle(img, P(c), int(70 * (1 - t / 0.18) + 20), (220, 250, 255), -1, cv2.LINE_AA)

def pole(img, x, base, h, s):
    th = max(3, int(16 * s))
    cv2.line(img, P((x, base)), P((x, base - h)), (60, 75, 95), th, cv2.LINE_AA)
    cv2.line(img, P((x - 70 * s, base - h + 20 * s)), P((x + 70 * s, base - h + 20 * s)), (60, 75, 95), max(2, th // 2), cv2.LINE_AA)
    return (x, base - h + 20 * s)

# ------------------------------------------------------------------ helicopter, front view
def heli_front(img, cx, cy, s, t, deflect_glow=0.0):
    # main rotor (blurred disc edge-on) and mast
    k = 0.55 + 0.45 * abs(math.sin(t * 31))
    cv2.ellipse(img, P((cx, cy - 345 * s)), (int(520 * s), int(14 * s)), 0, 0, 360, (90, 90, 95), -1, cv2.LINE_AA)
    cv2.line(img, P((cx - 520 * s * k, cy - 345 * s)), P((cx + 520 * s * k, cy - 345 * s)), DARK, max(3, int(9 * s)), cv2.LINE_AA)
    cv2.rectangle(img, P((cx - 14 * s, cy - 345 * s)), P((cx + 14 * s, cy - 255 * s)), DARK, -1)
    # engine hump
    poly(img, [(cx - 120 * s, cy - 205 * s), (cx - 95 * s, cy - 265 * s), (cx + 95 * s, cy - 265 * s), (cx + 120 * s, cy - 205 * s)], RED_D)
    # skids (cross tubes + skid ends)
    for side in (-1, 1):
        cv2.line(img, P((cx + side * 110 * s, cy + 150 * s)), P((cx + side * 250 * s, cy + 330 * s)), DARK, max(3, int(12 * s)), cv2.LINE_AA)
        cv2.ellipse(img, P((cx + side * 255 * s, cy + 335 * s)), (int(26 * s), int(18 * s)), 0, 0, 360, DARK, -1, cv2.LINE_AA)
    # cabin
    cv2.ellipse(img, P((cx, cy)), (int(215 * s), int(225 * s)), 0, 0, 360, RED, -1, cv2.LINE_AA)
    cv2.ellipse(img, P((cx, cy + 40 * s)), (int(215 * s), int(150 * s)), 0, 0, 180, WHITE, -1, cv2.LINE_AA)
    cv2.ellipse(img, P((cx, cy)), (int(215 * s), int(225 * s)), 0, 0, 360, RED_D, max(2, int(5 * s)), cv2.LINE_AA)
    # windshield: two panes
    for side in (-1, 1):
        pts = [(cx + side * 12 * s, cy - 185 * s), (cx + side * 150 * s, cy - 150 * s), (cx + side * 190 * s, cy - 30 * s),
               (cx + side * 160 * s, cy + 40 * s), (cx + side * 12 * s, cy + 50 * s)]
        poly(img, pts, GLASS, (25, 25, 30), max(2, int(5 * s)))
        cv2.line(img, P((cx + side * 60 * s, cy - 150 * s)), P((cx + side * 120 * s, cy - 60 * s)), GLASS_L, max(2, int(10 * s)), cv2.LINE_AA)
    # windshield deflector (centre post with saw teeth)
    g = int(80 * deflect_glow)
    col = (min(255, STEEL[0] + g), min(255, STEEL[1] + g), min(255, STEEL[2] + g))
    cv2.rectangle(img, P((cx - 12 * s, cy - 200 * s)), P((cx + 12 * s, cy + 55 * s)), col, -1)
    for k2 in range(9):
        y = cy - 180 * s + k2 * 26 * s
        poly(img, [(cx - 12 * s, y), (cx - 24 * s, y + 9 * s), (cx - 12 * s, y + 18 * s)], STEEL_D)
        poly(img, [(cx + 12 * s, y), (cx + 24 * s, y + 9 * s), (cx + 12 * s, y + 18 * s)], STEEL_D)
    # upper cutter (blade seen edge-on, on the roof in front of the mast)
    poly(img, [(cx - 16 * s, cy - 200 * s), (cx + 16 * s, cy - 200 * s), (cx + 10 * s, cy - 320 * s), (cx, cy - 335 * s), (cx - 10 * s, cy - 320 * s)],
         STEEL, STEEL_D, max(2, int(3 * s)))
    # lower cutter under the chin
    poly(img, [(cx - 14 * s, cy + 215 * s), (cx + 14 * s, cy + 215 * s), (cx + 9 * s, cy + 315 * s), (cx, cy + 330 * s), (cx - 9 * s, cy + 315 * s)],
         STEEL, STEEL_D, max(2, int(3 * s)))
    # landing light
    cv2.circle(img, P((cx, cy + 120 * s)), int(16 * s), (210, 245, 255), -1, cv2.LINE_AA)

def c1():
    p = writer('c1'); n = 9 * FPS
    cx, cy, s = W / 2, 1000, 1.25
    cut_t = 2.0
    for f in range(n):
        t = f / FPS
        bob = 10 * math.sin(t * 1.7)
        img = grad((230, 185, 120), (235, 225, 205), 0, 1300).astype(np.uint8)
        hills(img, 1300, 120, 170, 60, (125, 140, 115), t * 0.05)
        cv2.rectangle(img, (0, 1300), (W, H), (70, 120, 80), -1)
        # fields rushing past (rows move down and outwards = we are flying forward)
        for k in range(14):
            d = ((k / 14) + t * 0.25) % 1.0
            y = 1300 + (H - 1300) * d ** 2
            cv2.line(img, (0, int(y)), (W, int(y)), (60, 105, 70), max(1, int(10 * d)), cv2.LINE_AA)
        for k in range(-6, 7):
            cv2.line(img, (int(W / 2 + k * 40), 1300), (int(W / 2 + k * 600), H), (80, 130, 90), 3, cv2.LINE_AA)
        # poles and wire: approach then the wire moves with the helicopter after contact
        appr = min(1.0, t / 1.0)
        ps = 0.6 + 0.6 * appr
        pole_spread = 380 + 700 * appr + (t - cut_t) * 400 * (t > cut_t)
        base = 1300 + 380 * appr + max(0, t - cut_t) * 300
        L = pole(img, W / 2 - pole_spread, base, 900 * ps, ps)
        R = pole(img, W / 2 + pole_spread, base, 900 * ps, ps)
        heli_front(img, cx, cy + bob, s, t, deflect_glow=1.0 if 1.0 < t < cut_t else 0.0)
        wire_th = max(3, int(4 + 6 * appr))
        contact_y0 = cy + bob - 20 * s; contact_y1 = cy + bob - 205 * s
        if t < 1.0:
            # wire straight between the poles, sagging, in front of the helicopter (approaching)
            pts = [(lerp(L[0], R[0], u), lerp(L[1], R[1], u) + 60 * 4 * u * (1 - u)) for u in np.linspace(0, 1, 60)]
            cv2.polylines(img, [np.array([P(q) for q in pts], np.int32)], False, WIRE, wire_th, cv2.LINE_AA)
        elif t < cut_t:
            u = ease((t - 1.0) / (cut_t - 1.0))
            apex = (cx, lerp(contact_y0, contact_y1, u))
            for end in (L, R):
                cv2.line(img, P(end), P(apex), WIRE, wire_th, cv2.LINE_AA)
            cv2.circle(img, P(apex), 10, (0, 200, 255), -1, cv2.LINE_AA)
        else:
            tt = t - cut_t
            if tt < 2.5:
                apex = (cx, contact_y1)
                for side, end in ((-1, L), (1, R)):
                    # loose end whips back towards its pole and drops
                    k3 = ease(tt / 1.2)
                    tip = (lerp(apex[0] + side * 20, end[0] + side * 30, k3), lerp(apex[1], end[1] + 500, k3) + 40 * math.sin(tt * 14) * (1 - k3))
                    mid = (lerp(end[0], tip[0], 0.5), lerp(end[1], tip[1], 0.5) + 80 * (1 - k3) * math.sin(tt * 9 + side))
                    pts = [(lerp(lerp(end[0], mid[0], u), lerp(mid[0], tip[0], u), u), lerp(lerp(end[1], mid[1], u), lerp(mid[1], tip[1], u), u)) for u in np.linspace(0, 1, 30)]
                    cv2.polylines(img, [np.array([P(q) for q in pts], np.int32)], False, WIRE, wire_th, cv2.LINE_AA)
            sparks(img, (cx, contact_y1), tt, 7)
        z = 1.0 + 0.14 * ease(t / 9)
        M = cv2.getRotationMatrix2D((cx, 820), 0, z)
        img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

# ------------------------------------------------------------------ helicopter, side view (facing right)
def heli_side(img, cx, cy, t):
    k = 0.5 + 0.5 * abs(math.sin(t * 29))
    # tail boom + fin + tail rotor
    poly(img, [(cx - 180, cy - 70), (cx - 760, cy - 110), (cx - 760, cy - 80), (cx - 180, cy + 10)], RED_D)
    poly(img, [(cx - 700, cy - 105), (cx - 760, cy - 230), (cx - 720, cy - 230), (cx - 660, cy - 100)], RED_D)
    # main rotor
    cv2.ellipse(img, P((cx - 20, cy - 245)), (560, 12), 0, 0, 360, (95, 95, 100), -1, cv2.LINE_AA)
    cv2.line(img, P((cx - 20 - 560 * k, cy - 245)), P((cx - 20 + 560 * k, cy - 245)), DARK, 8, cv2.LINE_AA)
    cv2.rectangle(img, P((cx - 34, cy - 245)), P((cx - 6, cy - 160)), DARK, -1)
    # engine hump
    poly(img, [(cx - 200, cy - 120), (cx - 170, cy - 175), (cx + 60, cy - 175), (cx + 100, cy - 125)], RED_D)
    # skids
    cv2.line(img, P((cx - 120, cy + 120)), P((cx - 150, cy + 235)), DARK, 12, cv2.LINE_AA)
    cv2.line(img, P((cx + 110, cy + 120)), P((cx + 130, cy + 235)), DARK, 12, cv2.LINE_AA)
    cv2.line(img, P((cx - 260, cy + 240)), P((cx + 210, cy + 240)), DARK, 14, cv2.LINE_AA)
    cv2.ellipse(img, P((cx + 210, cy + 220)), (30, 20), 0, -90, 90, DARK, 14, cv2.LINE_AA)
    # cabin body
    body = [(cx - 230, cy - 120), (cx + 110, cy - 128), (cx + 200, cy - 60), (cx + 262, cy + 20), (cx + 245, cy + 85),
            (cx + 170, cy + 125), (cx - 200, cy + 125), (cx - 250, cy + 40)]
    poly(img, body, RED, RED_D, 5)
    poly(img, [(cx - 245, cy + 50), (cx + 248, cy + 50), (cx + 240, cy + 88), (cx + 170, cy + 125), (cx - 200, cy + 125)], WHITE)
    # windshield and side window
    poly(img, [(cx + 112, cy - 124), (cx + 198, cy - 60), (cx + 258, cy + 15), (cx + 150, cy + 15), (cx + 100, cy - 60)], GLASS, (25, 25, 30), 5)
    poly(img, [(cx - 60, cy - 105), (cx + 70, cy - 108), (cx + 80, cy + 10), (cx - 60, cy + 10)], GLASS, (25, 25, 30), 5)
    cv2.line(img, P((cx + 140, cy - 80)), P((cx + 190, cy - 20)), GLASS_L, 10, cv2.LINE_AA)
    # windshield deflector (along the windshield's front edge) + upper cutter (notch opens forward)
    cv2.line(img, P((cx + 262, cy + 18)), P((cx + 198, cy - 62)), STEEL, 12, cv2.LINE_AA)
    cv2.line(img, P((cx + 198, cy - 62)), P((cx + 150, cy - 150)), STEEL, 12, cv2.LINE_AA)
    poly(img, [(cx + 60, cy - 128), (cx + 130, cy - 130), (cx + 165, cy - 160), (cx + 110, cy - 175), (cx + 150, cy - 265),
               (cx + 120, cy - 270), (cx + 60, cy - 160)], STEEL, STEEL_D, 4)
    # lower cutter under the chin (notch opens forward)
    poly(img, [(cx + 140, cy + 118), (cx + 215, cy + 105), (cx + 205, cy + 135), (cx + 160, cy + 160), (cx + 225, cy + 205),
               (cx + 205, cy + 225), (cx + 135, cy + 175)], STEEL, STEEL_D, 4)
    cv2.line(img, P((cx + 245, cy + 85)), P((cx + 213, cy + 110)), STEEL, 10, cv2.LINE_AA)

def wire_dot(img, c, r=16):
    cv2.circle(img, P(c), r + 12, (0, 200, 255), 4, cv2.LINE_AA)
    cv2.circle(img, P(c), r, WIRE, -1, cv2.LINE_AA)
    cv2.circle(img, P((c[0] - r * 0.3, c[1] - r * 0.3)), max(2, r // 4), (120, 120, 125), -1, cv2.LINE_AA)

def along(path, u):
    seg = [math.dist(path[i], path[i + 1]) for i in range(len(path) - 1)]; L = sum(seg) * u
    for i, sg in enumerate(seg):
        if L <= sg: return (lerp(path[i][0], path[i + 1][0], L / sg), lerp(path[i][1], path[i + 1][1], L / sg))
        L -= sg
    return path[-1]

def c2():
    p = writer('c2'); n = 9 * FPS
    cx, cy = 430, 1000
    up_path = [(cx + 268, cy + 5), (cx + 205, cy - 66), (cx + 155, cy - 152), (cx + 118, cy - 170)]
    lo_path = [(cx + 255, cy + 60), (cx + 222, cy + 118), (cx + 168, cy + 160)]
    for f in range(n):
        t = f / FPS
        img = grad((230, 185, 120), (235, 225, 205), 0, 1450).astype(np.uint8)
        hills(img, 1450, 130, 150, 55, (125, 140, 115), t * 0.6)
        cv2.rectangle(img, (0, 1450), (W, H), (70, 120, 80), -1)
        for k in range(10):
            x = (k * 160 - t * 700) % (W + 200) - 100
            cv2.circle(img, (int(x), 1560), 55, (45, 85, 50), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x + 80), 1700), 70, (40, 75, 45), -1, cv2.LINE_AA)
        for k in range(4):                                                      # clouds
            x = (k * 380 - t * 120) % (W + 400) - 200
            cv2.ellipse(img, (int(x), 300 + 90 * k), (140, 40), 0, 0, 360, (245, 240, 235), -1, cv2.LINE_AA)
        bob = 6 * math.sin(t * 1.9)
        heli_side(img, cx, cy + bob, t)
        for (t0, path, seed) in ((0.0, up_path, 3), (4.5, lo_path, 5)):
            tt = t - t0
            if tt < 0 or tt > 4.5: continue
            pth = [(x, y + bob) for x, y in path]
            if tt < 1.0:                                                           # wire comes in from the right
                c = (lerp(W + 60, pth[0][0], ease(tt)), pth[0][1]); wire_dot(img, c)
            elif tt < 2.4:
                c = along(pth, ease((tt - 1.0) / 1.4)); wire_dot(img, c)
            else:
                c = pth[-1]; d = tt - 2.4
                if d < 1.6:                                                        # two broken ends fly back
                    for side in (-1, 1):
                        q = (c[0] + 380 * d, c[1] + side * 260 * d + 200 * d * d)
                        cv2.circle(img, P(q), 13, WIRE, -1, cv2.LINE_AA)
                sparks(img, c, d, seed, r=180)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

# ------------------------------------------------------------------ c3: pilot's view, wire hard to see
def c3():
    p = writer('c3'); n = 8 * FPS
    rng = np.random.default_rng(1228)
    trees = [(rng.uniform(-1, 1), rng.uniform(0, 1)) for _ in range(90)]
    for f in range(n):
        t = f / FPS
        hor = 820
        img = grad((215, 205, 190), (225, 225, 220), 0, hor).astype(np.uint8)      # hazy winter sky
        img[hor:] = grad((80, 150, 120), (40, 110, 70), hor, H).astype(np.uint8)[hor:]   # mustard/wheat fields
        for k in range(16):
            d = ((k / 16) + t * 0.18) % 1.0; y = hor + (H - hor) * d ** 2
            cv2.line(img, (0, int(y)), (W, int(y)), (40, 170, 200) if k % 3 == 0 else (55, 120, 80), max(1, int(14 * d)), cv2.LINE_AA)
        for (u, d0) in trees:
            d = (d0 + t * 0.12) % 1.0; s = 0.05 + d ** 2.5 * 2.0
            x = W / 2 + u * 900 * s; y = hor + (H - hor) * min(1.2, d ** 2.5)
            if y > H + 80: continue
            cv2.circle(img, (int(x), int(y) - int(30 * s)), max(2, int(34 * s)), (40, 75, 40), -1, cv2.LINE_AA)
        appr = min(1.0, t / 8.0); s = 0.35 + 0.9 * appr ** 1.4
        lx, rx = W / 2 - 620 * s, W / 2 + 620 * s
        topL = pole(img, lx, hor + 60 * s, 520 * s, s); topR = pole(img, rx, hor + 60 * s, 520 * s, s)
        pts = [(lerp(topL[0], topR[0], u), lerp(topL[1], topR[1], u) + 90 * s * 4 * u * (1 - u)) for u in np.linspace(0, 1, 60)]
        cv2.polylines(img, [np.array([P(q) for q in pts], np.int32)], False, (175, 170, 165), max(1, int(2 * s)), cv2.LINE_AA)
        if t > 3.0:                                                              # highlight ring on the wire
            k = ease((t - 3.0) / 0.6)
            mid = pts[30]
            cv2.circle(img, P(mid), int(150 * k + 1), (40, 40, 230), 8, cv2.LINE_AA)
            sub = [q for q in pts if abs(q[0] - mid[0]) < 140 * k]
            if len(sub) > 1:
                cv2.polylines(img, [np.array([P(q) for q in sub], np.int32)], False, WIRE, 5, cv2.LINE_AA)
        # cockpit frame
        cv2.rectangle(img, (0, 0), (W, H), (25, 25, 28), 60)
        cv2.line(img, (W // 2, 0), (W // 2, 300), (25, 25, 28), 26)
        cv2.fillPoly(img, [np.array([(0, H - 300), (W, H - 300), (W, H), (0, H)], np.int32)], (30, 30, 34), cv2.LINE_AA)
        for kk, xx in enumerate((220, 540, 860)):
            cv2.circle(img, (xx, H - 160), 90, (55, 55, 60), -1, cv2.LINE_AA)
            cv2.circle(img, (xx, H - 160), 90, (120, 120, 125), 4, cv2.LINE_AA)
            ang = math.radians(-120 + 60 * kk + 15 * math.sin(t + kk))
            cv2.line(img, (xx, H - 160), (int(xx + 70 * math.cos(ang)), int(H - 160 + 70 * math.sin(ang))), (0, 210, 255), 6, cv2.LINE_AA)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['c1', 'c2', 'c3']): globals()[name]()
