"""Original Eng Fact animations for 2026-12-27-s3 (why highway concrete dividers slope at the bottom: New Jersey barrier).
Writes clips/c1..c4.mp4 (1080x1920, 30 fps).
Profile follows the standard New Jersey shape (Invention & Technology 2006; roadstothefuture.com): 32 in (81 cm) high,
24 in (~60 cm) base, 3 in vertical reveal, lower face 10 in high at 55 deg, upper face at 84 deg.
c1: rear view, car drifts into the sloped barrier, its wheel rides up the lower face, car lifts a little and is steered back.
c2: blueprint of the profile with its dimensions; a tyre rolls up the lower face.
c3: top view, a car drifting at a shallow angle is turned back parallel to the barrier.
c4: rear view, the same drift into a plain vertical wall: the body itself hits, sparks."""
import os, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
MUKTA = os.path.join(HERE, '..', '..', 'fonts', 'Mukta-ExtraBold.ttf')
rng = np.random.default_rng(1227)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)

def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def grad(top, bottom):
    k = (YY / H)[..., None]
    return np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k
def poly(img, pts, col, edge=None, thick=3):
    p = np.array([[int(round(x)), int(round(y))] for x, y in pts], np.int32)
    cv2.fillPoly(img, [p], col, cv2.LINE_AA)
    if edge is not None: cv2.polylines(img, [p], True, edge, thick, cv2.LINE_AA)

def label(img, text, xy, size=54, col=(255, 255, 255), bg=(0, 0, 0), anchor='mm'):
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(MUKTA, size, layout_engine=ImageFont.Layout.RAQM)
    bb = d.textbbox(xy, text, font=f, anchor=anchor)
    if bg is not None: d.rounded_rectangle((bb[0] - 16, bb[1] - 8, bb[2] + 16, bb[3] + 8), 12, fill=bg)
    d.text(xy, text, font=f, fill=col, anchor=anchor)
    img[:] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

# New Jersey profile, right-hand barrier, in cm: x from the traffic-side toe (0) into the barrier, y up.
def nj_face():
    # traffic face from toe up to top: 7.6 cm vertical, 25.4 cm at 55 deg, rest to 81.3 cm at 84 deg
    y1, y2, y3 = 7.6, 33.0, 81.3
    x2 = (y2 - y1) / math.tan(math.radians(55)); x3 = x2 + (y3 - y2) / math.tan(math.radians(84))
    return [(0, 0), (0, y1), (x2, y2), (x3, y3)]
def nj_full():
    f = nj_face(); top = f[-1][0]; base = 61.0
    other = [(base - x, y) for x, y in reversed(f)]
    return f + other
WALL = [(0, 0), (0, 81.3), (61, 81.3), (61, 0)]

# ------------------------------------------------------------------ rear view scene (c1 sloped, c4 vertical wall)
VX, VY = 540, 760           # vanishing point
S = 3.4                      # px per cm at the near plane
GROUND = 1560                # near-plane road level (px)
TOE = 860                    # near-plane x of barrier toe (px)

def proj(x, y, s):           # near-plane point -> depth-scaled
    return (VX + (x - VX) * s, VY + (y - VY) * s)

def scene_bg(t, speed):
    img = grad((70, 40, 25), (150, 120, 105))                    # dusk sky (BGR)
    img[:VY] = grad((95, 55, 30), (165, 140, 210))[:VY]
    g = grad((60, 60, 62), (52, 52, 55)); img[VY:] = g[VY:]
    img = img.astype(np.uint8)
    # distant hills
    pts = [(0, VY)] + [(x, VY - 40 - 30 * math.sin(x / 140) - 15 * math.sin(x / 47)) for x in range(0, W + 20, 20)] + [(W, VY)]
    poly(img, pts, (70, 75, 60))
    # road edges + lane dashes moving towards the viewer
    cv2.line(img, (VX, VY), (-900, H + 400), (210, 210, 210), 10, cv2.LINE_AA)
    for k in range(14):
        d = ((k / 14.0) + t * speed) % 1.0
        s0, s1 = 0.02 + d ** 2.2 * 1.6, 0.02 + (d + 0.035) ** 2.2 * 1.6
        for lx in (-260,):
            a = proj(lx, GROUND, s0); b = proj(lx, GROUND, s1)
            w0, w1 = 14 * s0, 14 * s1
            poly(img, [(a[0] - w0, a[1]), (a[0] + w0, a[1]), (b[0] + w1, b[1]), (b[0] - w1, b[1])], (230, 230, 230))
    return img

def barrier(img, t, speed, shape):
    prof = [(TOE + x * S, GROUND - y * S) for x, y in shape]
    far = 0.02
    nearp = [proj(x, y, 1.0) for x, y in prof]; farp = [proj(x, y, far) for x, y in prof]
    shades = {0: (150, 152, 155), 1: (185, 188, 190), 2: (205, 208, 210)}
    n = len(prof)
    # faces along the road (only the traffic side faces are visible)
    for i in range(n - 1):
        a, b = nearp[i], nearp[i + 1]; c, d = farp[i + 1], farp[i]
        col = (150, 152, 156) if i == 0 else ((196, 198, 200) if i == 1 else (170, 172, 176))
        if shape is WALL and i == 0: col = (175, 177, 180)
        if shape is WALL and i == 1: col = (205, 207, 210)
        poly(img, [a, b, c, d], col)
    # joints every 3 m moving towards the viewer
    for k in range(10):
        dd = ((k / 10.0) + t * speed) % 1.0
        s = 0.02 + dd ** 2.2 * 1.6
        if s > 1.0: continue
        pts = [proj(x, y, s) for x, y in prof]
        for i in range(min(n - 1, 3)):
            cv2.line(img, tuple(int(v) for v in pts[i]), tuple(int(v) for v in pts[i + 1]), (110, 112, 115), max(1, int(4 * s)), cv2.LINE_AA)
    # near end cap (cut face)
    poly(img, nearp, (128, 130, 134), (90, 92, 95), 3)
    # yellow reflectors on top
    for k in range(8):
        dd = ((k / 8.0) + t * speed + 0.05) % 1.0
        s = 0.02 + dd ** 2.2 * 1.6
        if s > 0.95: continue
        p = proj(prof[min(3, n - 1)][0], prof[min(3, n - 1)][1] - 6, s)
        cv2.circle(img, (int(p[0]), int(p[1])), max(2, int(9 * s)), (0, 200, 255), -1, cv2.LINE_AA)

def oncoming(img, t):
    for k in range(5):                                           # headlights behind the barrier
        dd = ((k / 5.0) + t * 0.22) % 1.0
        s = 0.03 + dd ** 2 * 0.7
        p = proj(TOE + 75 * S, GROUND - 95 * S, s)
        lay = np.zeros((H // 4, W // 4), np.float32)
        for dx in (-60, 60):
            cv2.circle(lay, (int((p[0] + dx * s) / 4), int(p[1] / 4)), max(1, int(14 * s)), 1.0, -1)
        lay = cv2.resize(cv2.GaussianBlur(lay, (0, 0), 3), (W, H))[..., None] * 0.8
        img[:] = (img * (1 - lay) + np.array([215, 245, 255], np.float32) * lay).astype(np.uint8)

def rot(pts, ox, oy, ang):
    c, s = math.cos(ang), math.sin(ang)
    return [(ox + (x - ox) * c - (y - oy) * s, oy + (x - ox) * s + (y - oy) * c) for x, y in pts]

def car(img, cx, lift, roll, crushed=0.0, shake=0.0):
    """rear view of a hatchback. cx = car centre (px); lift = right wheel lift (px); roll = body roll (rad, + = right up)."""
    track = 150 * S; ww, wh = 26 * S, 62 * S
    lx, rx = cx - track / 2, cx + track / 2
    ly, ry = GROUND, GROUND - lift
    ang = math.atan2(ry - ly, rx - lx)
    ox, oy = lx, ly
    # shadow
    cv2.ellipse(img, (int(cx), int(GROUND + 8)), (int(track * 0.62), 26), 0, 0, 360, (30, 30, 32), -1, cv2.LINE_AA)
    # wheels
    for wx, wy in ((lx, ly), (rx, ry)):
        poly(img, [(wx - ww / 2, wy), (wx + ww / 2, wy), (wx + ww / 2, wy - wh), (wx - ww / 2, wy - wh)], (25, 25, 27))
    j = shake * math.sin(cx * 0.7)
    body_w, b0, b1, roof = 172 * S, 20 * S, 95 * S, 148 * S
    lower = [(cx - body_w / 2, GROUND - b0), (cx + body_w / 2 - crushed * 18 * S, GROUND - b0), (cx + body_w / 2 - crushed * 26 * S, GROUND - b1),
             (cx - body_w / 2, GROUND - b1)]
    upper = [(cx - body_w / 2 + 14 * S, GROUND - b1), (cx + body_w / 2 - 14 * S - crushed * 22 * S, GROUND - b1),
             (cx + body_w / 2 - 34 * S, GROUND - roof), (cx - body_w / 2 + 34 * S, GROUND - roof)]
    glass = [(cx - body_w / 2 + 30 * S, GROUND - b1 - 6 * S), (cx + body_w / 2 - 30 * S, GROUND - b1 - 6 * S),
             (cx + body_w / 2 - 42 * S, GROUND - roof + 8 * S), (cx - body_w / 2 + 42 * S, GROUND - roof + 8 * S)]
    a = ang + roll
    R = lambda P: [(x, y + j) for x, y in rot(P, ox, oy - wh * 0.5, a)]
    poly(img, R(lower), (40, 40, 185), (20, 20, 110), 3)
    poly(img, R(upper), (45, 45, 200), (20, 20, 110), 3)
    poly(img, R(glass), (70, 55, 40))
    for sx in (-1, 1):                                            # tail lights
        tl = [(cx + sx * (body_w / 2 - 6 * S), GROUND - 70 * S), (cx + sx * (body_w / 2 - 34 * S), GROUND - 70 * S),
              (cx + sx * (body_w / 2 - 34 * S), GROUND - 84 * S), (cx + sx * (body_w / 2 - 6 * S), GROUND - 84 * S)]
        poly(img, R(tl), (60, 60, 255))
    plate = [(cx - 26 * S, GROUND - 40 * S), (cx + 26 * S, GROUND - 40 * S), (cx + 26 * S, GROUND - 54 * S), (cx - 26 * S, GROUND - 54 * S)]
    poly(img, R(plate), (235, 235, 235))
    bump = [(cx - body_w / 2 - 2 * S, GROUND - 20 * S), (cx + body_w / 2 + 2 * S, GROUND - 20 * S),
            (cx + body_w / 2 + 2 * S, GROUND - 32 * S), (cx - body_w / 2 - 2 * S, GROUND - 32 * S)]
    poly(img, R(bump), (35, 35, 38))
    return rx, ry

class Sparks:
    def __init__(self): self.p = []
    def emit(self, x, y, n=8):
        for _ in range(n):
            a = rng.uniform(math.pi * 0.9, math.pi * 1.6); v = rng.uniform(300, 900)
            self.p.append([x, y, v * math.cos(a), v * math.sin(a), 0.0])
    def draw(self, img, dt):
        keep = []
        for q in self.p:
            q[4] += dt; ox, oy = q[0], q[1]
            q[0] += q[2] * dt; q[1] += q[3] * dt; q[3] += 1800 * dt
            if q[4] < 0.5:
                cv2.line(img, (int(ox), int(oy)), (int(q[0]), int(q[1])), (120, 230, 255), 4, cv2.LINE_AA); keep.append(q)
        self.p = keep

def rear(name, wall, dur=9.0):
    wr = writer(name); sp = Sparks(); speed = 0.55
    shape = WALL if wall else nj_full()
    contact_x = TOE - 13 * S - (150 * S) / 2                    # car centre when right tyre touches the toe
    for fi in range(int(dur * FPS)):
        t = fi / FPS
        img = scene_bg(t, speed); oncoming(img, t); barrier(img, t, speed, shape)
        ph = t % 4.5                                              # one event every 4.5 s (loops twice per clip)
        start = contact_x - 210
        lift = roll = crushed = shake = 0.0
        if not wall:
            if ph < 1.3: cx = start + 210 * ease(ph / 1.3)
            elif ph < 2.4:                                        # tyre climbs the 55 deg face
                k = (ph - 1.3) / 1.1; up = math.sin(min(1, k) * math.pi) ; cx = contact_x + 26 * S * up
                lift = 24 * S * up; roll = 0.0
                if 0.1 < k < 0.8 and fi % 2 == 0: sp.emit(contact_x + 150 * S / 2 + 13 * S, GROUND - lift * 0.6, 3)
            else: cx = contact_x - 250 * ease((ph - 2.4) / 2.1)  # steered back into the lane
        else:
            wall_contact = TOE - (172 * S) / 2 - 1
            if ph < 1.3: cx = (wall_contact - 210) + 210 * ease(ph / 1.3)
            elif ph < 2.2:
                k = (ph - 1.3) / 0.9; cx = wall_contact - 10 * S * k; crushed = min(1, k * 3); shake = 6 * S * (1 - k)
                if k < 0.7: sp.emit(TOE, GROUND - 60 * S + rng.uniform(-30, 30), 10)
            else:
                cx = wall_contact - 10 * S - 120 * ease((ph - 2.2) / 2.3); crushed = 1.0
        car(img, cx, lift, roll, crushed, shake)
        sp.draw(img, 1.0 / FPS)
        if wall and 1.3 <= ph < 1.6:                              # impact flash
            k = 1 - (ph - 1.3) / 0.3
            img[:] = np.clip(img.astype(np.float32) + np.array([0, 0, 90]) * k, 0, 255).astype(np.uint8)
        vign = np.clip(1.18 - ((XX - W / 2) ** 2 / (W * 0.95) ** 2 + (YY - H * 0.55) ** 2 / (H * 0.75) ** 2), 0.45, 1)[..., None]
        wr.stdin.write((img * vign).astype(np.uint8).tobytes())
    wr.stdin.close(); wr.wait()

# ------------------------------------------------------------------ c2: blueprint of the profile
def blueprint(dur=9.0):
    wr = writer('c2')
    bg = grad((95, 45, 15), (60, 25, 8)).astype(np.uint8)
    for x in range(0, W, 45): cv2.line(bg, (x, 0), (x, H), (120, 70, 35), 1)
    for y in range(0, H, 45): cv2.line(bg, (0, y), (W, y), (120, 70, 35), 1)
    sc = 7.0; ox, oy = 480, 1300                                  # cm -> px, toe at (ox, oy)
    full = nj_full()
    P = [(ox + x * sc, oy - y * sc) for x, y in full]
    seglen = [math.dist(P[i], P[i + 1]) for i in range(len(P) - 1)]; tot = sum(seglen)
    face = nj_face()
    for fi in range(int(dur * FPS)):
        t = fi / FPS
        img = bg.copy()
        cv2.line(img, (60, int(oy)), (W - 60, int(oy)), (230, 200, 160), 3, cv2.LINE_AA)    # road
        k = ease(t / 2.2) * tot; acc = 0.0
        if t > 2.2: poly(img, P, (150, 95, 50))
        for i in range(len(P) - 1):
            if acc >= k: break
            a, b = P[i], P[i + 1]; f = min(1, (k - acc) / seglen[i])
            cv2.line(img, (int(a[0]), int(a[1])), (int(a[0] + (b[0] - a[0]) * f), int(a[1] + (b[1] - a[1]) * f)), (255, 255, 255), 7, cv2.LINE_AA)
            acc += seglen[i]
        if t > 2.2:
            cv2.polylines(img, [np.array(P, np.int32)], True, (255, 255, 255), 7, cv2.LINE_AA)
        # 55 deg face highlighted
        a = (ox + face[1][0] * sc, oy - face[1][1] * sc); b = (ox + face[2][0] * sc, oy - face[2][1] * sc)
        c = (ox + face[3][0] * sc, oy - face[3][1] * sc)
        if t > 2.4:
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 214, 255), 14, cv2.LINE_AA)
            label(img, '55°', (int(b[0]) + 95, int((a[1] + b[1]) / 2) + 30), 78, (0, 214, 255), None)
        if t > 3.2:
            cv2.line(img, (int(b[0]), int(b[1])), (int(c[0]), int(c[1])), (90, 90, 255), 12, cv2.LINE_AA)
            label(img, '84°', (int(c[0]) + 60, int((b[1] + c[1]) / 2) + 60), 78, (120, 140, 255), None)
        if t > 4.0:                                               # height dimension
            hx = int(ox + 61 * sc + 55)
            cv2.arrowedLine(img, (hx, int(oy - 40)), (hx, int(oy - 81.3 * sc)), (255, 255, 255), 5, cv2.LINE_AA, tipLength=0.04)
            cv2.arrowedLine(img, (hx, int(oy - 81.3 * sc + 40)), (hx, int(oy)), (255, 255, 255), 5, cv2.LINE_AA, tipLength=0.04)
            label(img, '81 सेमी', (int(ox + 30.5 * sc), int(oy - 81.3 * sc) - 70), 66, (255, 255, 255), (95, 45, 15))
        if t > 4.6:
            label(img, '~60 सेमी', (int(ox + 30 * sc), int(oy + 70)), 56, (255, 255, 255), None)
        # tyre rolling up the lower face (from t=5)
        if t > 5.0:
            k2 = ((t - 5.0) % 2.0) / 2.0; up = math.sin(min(1, k2 * 1.25) * math.pi) if k2 < 0.8 else 0
            r = 32 * sc                                           # tyre radius ~32 cm
            # contact point slides up the 55 deg face
            cy_cm = 7.6 + 20 * up; cx_cm = (cy_cm - 7.6) / math.tan(math.radians(55))
            ccx = cx_cm - 0.819 * 32 - (0 if up > 0.02 else 18 * (1 - min(1, k2 * 6)))
            ccy = max(32.0, cy_cm + 0.574 * 32) if up > 0.02 else 32.0
            tc = (ox + ccx * sc, oy - ccy * sc)
            cv2.circle(img, (int(tc[0]), int(tc[1])), int(r), (230, 230, 230), 6, cv2.LINE_AA)
            cv2.circle(img, (int(tc[0]), int(tc[1])), int(r * 0.55), (230, 230, 230), 3, cv2.LINE_AA)
            aa = -t * 4
            for q in range(5):
                cv2.line(img, (int(tc[0]), int(tc[1])), (int(tc[0] + r * 0.55 * math.cos(aa + q * 1.256)), int(tc[1] + r * 0.55 * math.sin(aa + q * 1.256))), (230, 230, 230), 3, cv2.LINE_AA)
            if up > 0.1:
                cv2.arrowedLine(img, (int(tc[0]), int(tc[1] - r - 20)), (int(tc[0]), int(tc[1] - r - 150)), (0, 214, 255), 12, cv2.LINE_AA, tipLength=0.35)
        wr.stdin.write(img.tobytes())
    wr.stdin.close(); wr.wait()

# ------------------------------------------------------------------ c3: top view, shallow-angle hit turned back
def top(dur=9.0):
    wr = writer('c3')
    bx = 820                                                       # barrier traffic face (px)
    trail = []
    for fi in range(int(dur * FPS)):
        t = fi / FPS
        img = np.full((H, W, 3), (58, 58, 60), np.uint8)
        noise = (rng.integers(0, 10, (H // 8, W // 8)).astype(np.uint8))
        img = cv2.add(img, cv2.resize(cv2.merge([noise] * 3), (W, H), interpolation=cv2.INTER_NEAREST))
        off = (t * 900) % 240
        for y in range(-240, H + 240, 240):                       # lane dashes scroll down (car drives up)
            cv2.rectangle(img, (395, int(y + off)), (415, int(y + off + 120)), (235, 235, 235), -1)
        cv2.rectangle(img, (60, 0), (72, H), (235, 235, 235), -1)
        # barrier from above: base (wide, lighter = sloped face) + top strip
        cv2.rectangle(img, (bx, 0), (bx + 180, H), (150, 152, 156), -1)
        cv2.rectangle(img, (bx, 0), (bx + 70, H), (190, 192, 195), -1)
        cv2.rectangle(img, (bx + 75, 0), (bx + 105, H), (215, 217, 220), -1)
        for y in range(-300, H + 300, 300):
            cv2.line(img, (bx, int(y + off * 1.25 % 300)), (bx + 180, int(y + off * 1.25 % 300)), (115, 117, 120), 3)
        cv2.rectangle(img, (bx + 180, 0), (W, H), (60, 90, 55), -1)   # grass / other side
        ph = t % 4.5
        if ph < 0.05: trail = []
        # car path: drifts right at ~12 deg, touches at ph=1.6, turned back parallel then left
        if ph < 1.6: x = 470 + (bx - 105 - 470) * ease(ph / 1.6) ; yaw = math.radians(12) * (1 - ease((ph - 1.2) / 0.4) * 0.3 if ph > 1.2 else 1)
        elif ph < 2.6:
            k = (ph - 1.6) / 1.0; x = bx - 105 - 12 * math.sin(k * math.pi) * 0 - 60 * ease(k); yaw = math.radians(12) * (1 - 2.0 * ease(k))
        else: x = bx - 165 - 220 * ease((ph - 2.6) / 1.9); yaw = math.radians(-12) * (1 - ease((ph - 2.6) / 1.9))
        y = 1150
        trail.append((x, y + 0)); trail = [(px, py + 900 / FPS) for px, py in trail][-200:]
        for i in range(1, len(trail)):
            cv2.line(img, (int(trail[i - 1][0]), int(trail[i - 1][1])), (int(trail[i][0]), int(trail[i][1])), (0, 214, 255), 10, cv2.LINE_AA)
        L, Wc = 400, 175
        pts = [(-Wc / 2, -L / 2), (Wc / 2, -L / 2), (Wc / 2, L / 2), (-Wc / 2, L / 2)]
        R = lambda P: [(x + px * math.cos(yaw) - py * math.sin(yaw), y + px * math.sin(yaw) + py * math.cos(yaw)) for px, py in P]
        for wx, wy in ((-Wc / 2 - 6, -L * 0.3), (Wc / 2 + 6, -L * 0.3), (-Wc / 2 - 6, L * 0.3), (Wc / 2 + 6, L * 0.3)):
            poly(img, R([(wx - 14, wy - 38), (wx + 14, wy - 38), (wx + 14, wy + 38), (wx - 14, wy + 38)]), (20, 20, 22))
        poly(img, R(pts), (40, 40, 190), (20, 20, 110), 4)
        poly(img, R([(-Wc / 2 + 18, -L / 2 + 70), (Wc / 2 - 18, -L / 2 + 70), (Wc / 2 - 26, -L / 2 + 140), (-Wc / 2 + 26, -L / 2 + 140)]), (70, 55, 40))
        poly(img, R([(-Wc / 2 + 22, L / 2 - 110), (Wc / 2 - 22, L / 2 - 110), (Wc / 2 - 26, L / 2 - 70), (-Wc / 2 + 26, L / 2 - 70)]), (70, 55, 40))
        if 1.5 < ph < 2.3:                                        # contact glow on the sloped strip
            k = 1 - abs(ph - 1.9) / 0.4
            cv2.circle(img, (bx + 20, int(y - 120)), int(40 + 30 * k), (0, 214, 255), 6, cv2.LINE_AA)
        wr.stdin.write(img.tobytes())
    wr.stdin.close(); wr.wait()

if __name__ == '__main__':
    import sys
    which = sys.argv[1:] or ['c1', 'c2', 'c3', 'c4']
    if 'c1' in which: rear('c1', False)
    if 'c2' in which: blueprint()
    if 'c3' in which: top()
    if 'c4' in which: rear('c4', True)
    print('anim ok')
