"""Original Eng Fact animations for 2026-12-29-s1 (rat guards on ship mooring ropes). Illustrations, not footage.
c1 (10 s): side view of a ship moored at a quay. A rat climbs the mooring rope from the bollard, reaches the rat guard
    (~3.3 s), cannot get round the sloped disc, slips and falls into the water with a splash (~5 s); a second rat tries,
    stops at the disc and turns back.
c2 (7 s): close-up: two half discs close around a rope and a bolt locks them; a rat walks up the rope, meets the disc
    and turns back."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
# BGR colours
HULL = (70, 62, 55); HULL_RED = (40, 40, 170); DECK = (210, 210, 215); ROPE = (90, 150, 200); ROPE_D = (50, 95, 140)
STEEL = (205, 205, 212); STEEL_D = (120, 120, 130); RAT = (95, 100, 110); RAT_D = (60, 62, 70); PINK = (160, 160, 230)
QUAY = (150, 155, 160); QUAY_D = (100, 105, 110); BOLL = (30, 30, 35)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def lerp(a, b, u): return a + (b - a) * u
def P(p): return (int(round(p[0])), int(round(p[1])))
def grad(top, bottom, y0=0, y1=H):
    k = np.clip((YY - y0) / max(1, (y1 - y0)), 0, 1)[..., None]
    return np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k

SKY = grad((235, 200, 150), (250, 235, 215), 0, 1100)
SEA_Y = 1250

def background(t):
    img = SKY.copy()
    img = img.astype(np.uint8)
    # distant cranes
    for x0, h in ((120, 420), (300, 360)):
        cv2.line(img, (x0, SEA_Y - 120), (x0, SEA_Y - 120 - h), (170, 160, 150), 10)
        cv2.line(img, (x0 - 40, SEA_Y - 120 - h), (x0 + 170, SEA_Y - 120 - h), (170, 160, 150), 8)
    # sea with waves
    sea = grad((140, 100, 40), (90, 55, 20), SEA_Y, H).astype(np.uint8)
    img[SEA_Y:] = sea[SEA_Y:]
    for k in range(9):
        y = SEA_Y + 40 + k * 75
        pts = [(x, y + 8 * math.sin(x / 60 + t * 2 + k)) for x in range(0, W + 20, 20)]
        cv2.polylines(img, [np.array([P(p) for p in pts], np.int32)], False, (170, 130, 70), 3, cv2.LINE_AA)
    # quay (left)
    cv2.rectangle(img, (0, 1150), (300, H), QUAY, -1)
    cv2.rectangle(img, (0, 1150), (300, 1180), QUAY_D, -1)
    for y in range(1230, H, 110): cv2.line(img, (0, y), (300, y), QUAY_D, 3)
    # tyre fender on quay
    cv2.ellipse(img, (300, 1300), (26, 70), 0, 0, 360, (25, 25, 25), 18, cv2.LINE_AA)
    # bollard
    cv2.rectangle(img, (150, 1090), (210, 1150), BOLL, -1); cv2.ellipse(img, (180, 1090), (42, 16), 0, 0, 360, BOLL, -1, cv2.LINE_AA)
    # ship hull (right), gentle bobbing
    bob = 6 * math.sin(t * 1.3)
    hull = np.array([(760, 600 + bob), (W + 10, 600 + bob), (W + 10, H), (640, H), (700, 1000 + bob)], np.int32)
    cv2.fillPoly(img, [hull], HULL, cv2.LINE_AA)
    red = np.array([(675, 1380 + bob), (W + 10, 1380 + bob), (W + 10, H), (640, H)], np.int32)
    cv2.fillPoly(img, [red], HULL_RED, cv2.LINE_AA)
    cv2.line(img, (760, int(600 + bob)), (W, int(600 + bob)), DECK, 10, cv2.LINE_AA)
    # hawse/fairlead hole
    cv2.ellipse(img, (850, int(660 + bob)), (34, 22), 0, 0, 360, (25, 25, 28), -1, cv2.LINE_AA)
    # superstructure
    cv2.rectangle(img, (880, int(380 + bob)), (W, int(600 + bob)), (235, 235, 240), -1)
    for x in range(900, W, 60): cv2.rectangle(img, (x, int(420 + bob)), (x + 34, int(450 + bob)), (120, 90, 60), -1)
    # water line reflection on hull
    cv2.line(img, (650, SEA_Y + 5), (W, SEA_Y + 5), (110, 80, 40), 6)
    return img, bob

def rope_pts(bob, sag=40):
    a = np.array([850, 660 + bob]); b = np.array([180, 1085])
    return a, b, sag
def rope_at(u, bob):
    a, b, sag = rope_pts(bob)
    p = a + (b - a) * u
    return np.array([p[0], p[1] + sag * 4 * u * (1 - u)])
def draw_rope(img, bob, th=16):
    pts = [P(rope_at(u, bob)) for u in np.linspace(0, 1, 60)]
    cv2.polylines(img, [np.array(pts, np.int32)], False, ROPE_D, th + 6, cv2.LINE_AA)
    cv2.polylines(img, [np.array(pts, np.int32)], False, ROPE, th, cv2.LINE_AA)
    for i in range(0, 60, 2):
        p = rope_at(i / 59, bob)
        cv2.line(img, P(p + [-6, -6]), P(p + [6, 6]), ROPE_D, 2, cv2.LINE_AA)

UG = 0.46  # where the guard sits on the rope
def rope_angle(u, bob):
    d = rope_at(min(1, u + 0.01), bob) - rope_at(max(0, u - 0.01), bob)
    return math.degrees(math.atan2(d[1], d[0]))
def draw_guard(img, c, ang, R=125, glow=0.0):
    """cone/disc seen side-on: a tall thin ellipse perpendicular to the rope, with a cone sleeve"""
    perp = ang + 90
    if glow > 0:
        cv2.ellipse(img, P(c), (int(40 + 20 * glow), R + 25), perp - 90, 0, 360, (80, 230, 255), 8, cv2.LINE_AA)
    cv2.ellipse(img, P(c), (34, R), perp - 90, 0, 360, STEEL_D, -1, cv2.LINE_AA)
    cv2.ellipse(img, P(c + np.array([-8, 0])), (26, R - 8), perp - 90, 0, 360, STEEL, -1, cv2.LINE_AA)
    # cone sleeve towards the ship side
    d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    n = np.array([-d[1], d[0]])
    tip = c - d * 70
    poly = np.array([P(c + n * 60), P(c - n * 60), P(tip - n * 18), P(tip + n * 18)], np.int32)
    cv2.fillPoly(img, [poly], STEEL_D, cv2.LINE_AA)
    cv2.line(img, P(c + n * (R - 20) - d * 4), P(c + n * 20 - d * 4), (250, 250, 255), 4, cv2.LINE_AA)

def draw_rat(img, c, ang, s=1.0, legs=0.0, flip=False):
    """rat body along direction ang (head forward)"""
    d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    if flip: d = -d
    n = np.array([-d[1], d[0]])
    up = -n if n[1] > 0 else n  # body sits on top of the rope
    body = c + up * 26 * s
    # tail
    pts = [body - d * (40 + 14 * k) * s + up * (8 * math.sin(k * 0.9 + legs)) * s for k in range(9)]
    cv2.polylines(img, [np.array([P(p) for p in pts], np.int32)], False, PINK, max(2, int(6 * s)), cv2.LINE_AA)
    # legs
    for off, ph in ((-22, 0), (22, math.pi)):
        k = body + d * off * s
        foot = c + d * (off + 10 * math.sin(legs * 6 + ph)) * s
        cv2.line(img, P(k), P(foot), RAT_D, max(3, int(8 * s)), cv2.LINE_AA)
    a = math.degrees(math.atan2(d[1], d[0]))
    cv2.ellipse(img, P(body), (int(50 * s), int(26 * s)), a, 0, 360, RAT, -1, cv2.LINE_AA)
    head = body + d * 52 * s
    cv2.ellipse(img, P(head), (int(26 * s), int(17 * s)), a, 0, 360, RAT, -1, cv2.LINE_AA)
    cv2.circle(img, P(head + d * 24 * s), max(2, int(6 * s)), PINK, -1, cv2.LINE_AA)
    cv2.circle(img, P(head + up * 14 * s - d * 8 * s), max(3, int(10 * s)), PINK, -1, cv2.LINE_AA)  # ear
    cv2.circle(img, P(head + up * 4 * s + d * 6 * s), max(2, int(4 * s)), (10, 10, 10), -1, cv2.LINE_AA)  # eye

def splash(img, c, t):
    if t < 0 or t > 1.2: return
    for k in range(14):
        a = math.pi + math.pi * k / 13
        r = 40 + 220 * t
        p = (c[0] + r * math.cos(a) * 0.6, c[1] + r * math.sin(a) * (1.0 - t * 0.6) + 300 * t * t)
        cv2.circle(img, P(p), max(2, int(14 * (1 - t))), (250, 230, 200), -1, cv2.LINE_AA)
    cv2.ellipse(img, P(c), (int(60 + 200 * t), int(16 + 30 * t)), 0, 0, 360, (240, 220, 190), max(2, int(8 * (1 - t))), cv2.LINE_AA)

def c1():
    w = writer('c1'); n = 10 * FPS
    for f in range(n):
        t = f / FPS
        img, bob = background(t)
        draw_rope(img, bob)
        gpos = rope_at(UG, bob); ang = rope_angle(UG, bob)
        # rat 1: climbs from bollard (u=1) to just below the guard, struggles, falls
        if t < 3.3:
            u = lerp(0.97, UG + 0.1, ease(t / 3.3)); rp = rope_at(u, bob); draw_rat(img, rp, rope_angle(u, bob) + 180, 1.4, t * 3)
        elif t < 4.6:
            u = UG + 0.1 - 0.015 * math.sin((t - 3.3) * 12); rp = rope_at(u, bob)
            draw_rat(img, rp + [0, -20 * abs(math.sin((t - 3.3) * 6))], rope_angle(u, bob) + 180 - 25 * math.sin((t - 3.3) * 8), 1.4, t * 5)
        elif t < 5.6:
            k = (t - 4.6); start = rope_at(UG + 0.1, bob)
            p = start + np.array([-60 * k, 0]) + np.array([0, 900 * k * k])
            if p[1] < SEA_Y: draw_rat(img, p, 180 + 200 * k, 1.4, t * 8)
        splash(img, (rope_at(UG + 0.1, bob)[0] - 60, SEA_Y + 15), t - 5.25)
        # rat 2: tries, stops, turns back
        if t > 6.0:
            k = t - 6.0
            if k < 2.2: u = lerp(0.97, UG + 0.12, ease(k / 2.2)); flip = False
            elif k < 2.9: u = UG + 0.12; flip = False
            else: u = lerp(UG + 0.12, 0.9, ease((k - 2.9) / 1.1)); flip = True
            draw_rat(img, rope_at(u, bob), rope_angle(u, bob) + 180, 1.4, t * 4, flip)
        glow = max(0, 1 - abs(t - 3.9) / 0.8) + max(0, 1 - abs(t - 8.6) / 0.6)
        draw_guard(img, gpos, ang, glow=min(1, glow))
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

def c2():
    w = writer('c2'); n = 7 * FPS
    cy = 980
    for f in range(n):
        t = f / FPS
        img = grad((60, 45, 30), (110, 80, 50)).astype(np.uint8)
        # big rope across
        cv2.rectangle(img, (0, cy - 45), (W, cy + 45), ROPE, -1)
        for x in range(-100, W + 100, 46):
            cv2.line(img, (x, cy - 45), (x + 60, cy + 45), ROPE_D, 6, cv2.LINE_AA)
        cv2.line(img, (0, cy - 45), (W, cy - 45), ROPE_D, 4); cv2.line(img, (0, cy + 45), (W, cy + 45), ROPE_D, 4)
        cx = 600; R = 380
        u = ease(t / 1.6)
        off = (1 - u) * 700
        # top half and bottom half (seen face-on as half discs, slightly perspective)
        for sgn in (-1, 1):
            c = (cx, int(cy + sgn * off))
            start, end = (180, 360) if sgn < 0 else (0, 180)
            cv2.ellipse(img, c, (int(R * 0.45), R), 0, start, end, STEEL_D, -1, cv2.LINE_AA)
            cv2.ellipse(img, (c[0] - 12, c[1]), (int(R * 0.40), R - 14), 0, start, end, STEEL, -1, cv2.LINE_AA)
            cv2.ellipse(img, c, (60, 70), 0, start, end, STEEL_D, -1, cv2.LINE_AA)
        if t > 1.6:
            # bolt and glint
            b = (cx + int(R * 0.30), cy - int(R * 0.62))
            cv2.circle(img, b, 26, (60, 60, 66), -1, cv2.LINE_AA)
            cv2.line(img, (b[0] - 14, b[1]), (b[0] + 14, b[1]), (200, 200, 210), 5)
            g = t - 1.7
            if 0 < g < 0.5:
                r = int(80 * g / 0.5)
                for a in range(0, 360, 45):
                    cv2.line(img, b, (int(b[0] + r * math.cos(math.radians(a))), int(b[1] + r * math.sin(math.radians(a)))), (120, 240, 255), 5, cv2.LINE_AA)
            # seam line
            cv2.line(img, (cx - int(R * 0.45), cy), (cx - 60, cy), (90, 90, 98), 3)
        # rat walks in from the left
        if t > 2.6:
            k = t - 2.6
            if k < 1.8: x = lerp(-150, cx - 330, ease(k / 1.8)); flip = False
            elif k < 2.6: x = cx - 330 - 10 * math.sin((k - 1.8) * 14); flip = False
            else: x = lerp(cx - 330, -200, ease((k - 2.6) / 1.4)); flip = True
            draw_rat(img, np.array([x, cy - 45]), 0, 2.0, t * 4, flip)
        if t > 4.2:
            a = min(1, (t - 4.2) / 0.3)
            ov = img.copy(); cv2.line(ov, (cx - 360, cy - 330), (cx - 170, cy - 140), (40, 40, 220), 22, cv2.LINE_AA)
            cv2.line(ov, (cx - 360, cy - 140), (cx - 170, cy - 330), (40, 40, 220), 22, cv2.LINE_AA)
            img = cv2.addWeighted(ov, a, img, 1 - a, 0)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    c1(); c2()
    for c in ('c1', 'c2'):
        cap = cv2.VideoCapture(os.path.join(OUT, c + '.mp4'))
        for tt in (0.3, 3.2, 4.0, 5.3, 8.6):
            cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000); ok, fr = cap.read()
            if ok: cv2.imwrite(os.path.join(OUT, '%s_%.1f.jpg' % (c, tt)), cv2.resize(fr, (270, 480)))
