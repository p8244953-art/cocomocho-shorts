"""Original Eng Fact animations for 2027-01-02-s4 (why a ship's lifeboat hangs slanted at the stern: free-fall lifeboat).
Illustrations, not footage (Commons API answered 429 to every request this evening, 17:13-17:30 UTC).
a1 (14 s): side view at sea: a ship's stern on the right, an orange enclosed free-fall lifeboat on a slanted ramp, nose
           down towards the sea. At 3.0 s the hook opens, it slides, falls nose-first, splashes, comes up well clear of
           the ship and motors away with a wake.
a2 (12 s): cut-away of the lifeboat: seats facing backward, strapped people; it tilts nose-down, falls, hits the water,
           the 'jolt' arrow pushes them back into their seat backs (backs take the shock), then it levels out."""
import os, sys, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
ORANGE = (0, 110, 255); ORANGE_D = (0, 75, 200); WHITE = (255, 255, 255); YEL = (0, 215, 255)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def grad(top, bottom, h, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.ascontiguousarray(np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).astype(np.uint8))
def poly(img, pts, col, closed=True, fill=True, th=3):
    p = np.int32(np.round(pts)).reshape(-1, 1, 2)
    if fill: cv2.fillPoly(img, [p], col, cv2.LINE_AA)
    else: cv2.polylines(img, [p], closed, col, th, cv2.LINE_AA)
def xf(pts, cx, cy, a, s=1.0):
    pts = np.asarray(pts, np.float32) * s; c, si = math.cos(a), math.sin(a)
    return np.stack([cx + pts[:, 0] * c - pts[:, 1] * si, cy + pts[:, 0] * si + pts[:, 1] * c], 1)

# boat in local coords: bow at -x (left), keel at +y. length ~300, height ~120
def boat_shape():
    top = [(-150, 0), (-120, -30), (-60, -55), (60, -58), (130, -45), (150, -20), (150, 10)]
    bot = [(140, 40), (60, 60), (-40, 58), (-110, 40), (-150, 10)]
    return top + bot
HULL = boat_shape()
CANOPY = [(-95, -38), (-50, -56), (60, -58), (110, -50), (110, -30), (-95, -30)]
WINDOWS = [[(x, -46), (x + 22, -46), (x + 22, -36), (x, -36)] for x in (-60, -25, 10, 45, 80)]
def draw_boat(img, cx, cy, a, s=1.0, sub=0.0):
    poly(img, xf(HULL, cx, cy, a, s), ORANGE)
    poly(img, xf([(150, 10), (140, 40), (60, 60), (-40, 58), (-110, 40), (-150, 10)], cx, cy, a, s), (245, 245, 245))
    poly(img, xf([(-150, 10), (150, 10)], cx, cy, a, s), ORANGE_D, closed=False, fill=False, th=4)
    for w_ in WINDOWS: poly(img, xf(w_, cx, cy, a, s), (70, 45, 30))
    poly(img, xf(HULL, cx, cy, a, s), (0, 60, 150), fill=False, th=3)

SEA_Y = 1180
SKY = grad((205, 160, 110), (235, 215, 190), SEA_Y)
def sea(img, t):
    img[SEA_Y:] = grad((140, 95, 30), (80, 45, 10), H - SEA_Y)
    for k in range(14):
        y = SEA_Y + 18 + k * k * 4.2
        xs = np.arange(0, W + 40, 40)
        ys = y + 6 * np.sin(xs / 90.0 + t * 1.8 + k)
        cv2.polylines(img, [np.int32(np.stack([xs, ys], 1)).reshape(-1, 1, 2)], False, (175, 130, 70), 2, cv2.LINE_AA)
def surface(x, t): return SEA_Y + 6 * math.sin(x / 90.0 + t * 1.8)

# ship stern on the right. stern edge x=640, deck y=760
def ship(img, t):
    bob = 3 * math.sin(t * 1.2)
    hull = [(640, 760), (1080, 760), (1080, 1320), (700, 1320), (660, 1100)]
    poly(img, [(x, y + bob) for x, y in hull], (60, 55, 50))
    poly(img, [(655, 1060 + bob), (1080, 1060 + bob), (1080, 1320), (700, 1320)], (40, 30, 150))  # red anti-fouling
    cv2.line(img, (640, int(760 + bob)), (1080, int(760 + bob)), (230, 230, 230), 6, cv2.LINE_AA)
    # superstructure
    poly(img, [(790, 420 + bob), (1080, 420 + bob), (1080, 760 + bob), (790, 760 + bob)], (235, 235, 230))
    for r in range(3):
        for c in range(4): cv2.rectangle(img, (815 + c * 66, int(460 + r * 90 + bob)), (855 + c * 66, int(495 + r * 90 + bob)), (90, 70, 50), -1)
    poly(img, [(900, 300 + bob), (980, 300 + bob), (990, 420 + bob), (890, 420 + bob)], (50, 50, 180))  # funnel
    # railings
    for x in range(650, 790, 22): cv2.line(img, (x, int(735 + bob)), (x, int(760 + bob)), (200, 200, 200), 3)
    cv2.line(img, (645, int(735 + bob)), (790, int(735 + bob)), (200, 200, 200), 3)
    return bob

OX = 100
RA, RB = np.array([840.0 + OX, 585.0]), np.array([560.0 + OX, 781.0])   # ramp top / lip (overhangs the stern)
RDIR = (RB - RA) / np.linalg.norm(RB - RA); RANG = math.atan2(-RDIR[1], -RDIR[0])  # boat angle so bow points down-ramp
RNORM = np.array([RDIR[1], -RDIR[0]])  # points up-left (above ramp)
def ramp(img, bob):
    a = RA + (0, bob); b = RB + (0, bob)
    cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (40, 40, 40), 14, cv2.LINE_AA)
    for k in np.linspace(0.1, 0.95, 5):
        p = a + (b - a) * k
        cv2.line(img, tuple(np.int32(p)), (int(p[0]), int(760 + bob)), (70, 70, 70), 8, cv2.LINE_AA)
    # davit/frame arch over the boat
    p1 = a + (b - a) * 0.15; p2 = a + (b - a) * 0.75
    cv2.line(img, tuple(np.int32(p1)), tuple(np.int32(p1 - RNORM * 170)), (30, 30, 30), 10, cv2.LINE_AA)
    cv2.line(img, tuple(np.int32(p2)), tuple(np.int32(p2 - RNORM * 60)), (30, 30, 30), 10, cv2.LINE_AA)
    cv2.line(img, tuple(np.int32(p1 - RNORM * 170)), tuple(np.int32(p2 - RNORM * 60)), (30, 30, 30), 10, cv2.LINE_AA)

T0 = 3.0
START_S = 0.30  # boat centre position along ramp (fraction)
LRAMP = float(np.linalg.norm(RB - RA))
def boat_state(t):
    """returns cx, cy, angle, phase"""
    bob = 3 * math.sin(t * 1.2)
    if t < T0:
        p = RA + (RB - RA) * START_S + RNORM * 62 + (0, bob)
        return p[0], p[1], RANG, 'rest'
    acc = 900.0; tau = t - T0
    s0 = START_S * LRAMP; s = s0 + 0.5 * acc * tau * tau; send = LRAMP + 60
    if s < send:
        p = RA + RDIR * s + RNORM * 62 + (0, bob)
        return p[0], p[1], RANG, 'slide'
    t1 = math.sqrt(2 * (send - s0) / acc); v0 = acc * t1
    p0 = RA + RDIR * send + RNORM * 62
    tf = tau - t1; g = 1500.0
    vx, vy = RDIR[0] * v0, RDIR[1] * v0
    x = p0[0] + vx * tf; y = p0[1] + vy * tf + 0.5 * g * tf * tf
    ang = RANG - 0.35 * ease(tf / 0.5)
    # water entry time
    if y < SEA_Y - 10:
        return x, y, ang, 'fall'
    # solve entry time
    A, B, C = 0.5 * g, vy, p0[1] - (SEA_Y - 10)
    te = (-B + math.sqrt(B * B - 4 * A * C)) / (2 * A)
    xe = p0[0] + vx * te; ae = RANG - 0.35 * ease(te / 0.5)
    u = tf - te
    # dive then surface: plunge depth, forward glide, level out
    d = 170 * math.sin(min(1, u / 1.2) * math.pi) * math.exp(-u * 0.3)
    xg = xe - 160 * (1 - math.exp(-u * 1.3))
    ang2 = ae * (1 - ease(u / 1.4)) + 0.0 * ease(u / 1.4)
    if u > 1.4:
        w = u - 1.4
        xg -= 22 * w
        ang2 = 0.05 * math.sin(w * 2.0)
        yy = surface(xg, t) - 8 + 4 * math.sin(w * 2.2)
        return xg, yy, ang2, 'away'
    yy = SEA_Y - 10 + d if u < 1.2 else SEA_Y - 10 + (surface(xg, t) - SEA_Y) * ease((u - 1.2) / 0.2)
    return xg, yy, ang2, 'dive'

rng = np.random.default_rng(7)
SPL = [(rng.uniform(-1, 1), rng.uniform(0.5, 1.6), rng.uniform(4, 14)) for _ in range(140)]
def a1(t):
    img = np.zeros((H, W, 3), np.uint8); img[:SEA_Y] = SKY
    cv2.circle(img, (200, 330), 60, (215, 235, 250), -1, cv2.LINE_AA)
    sea(img, t)
    bg = img.copy(); lay = img.copy(); bob = ship(lay, t)
    m = np.any(lay != bg, axis=2); ms = np.zeros_like(m); ms[:, OX:] = m[:, :W - OX]
    sh = np.zeros_like(lay); sh[:, OX:] = lay[:, :W - OX]; img[ms] = sh[ms]
    ramp(img, bob)
    cx, cy, a, ph = boat_state(t)
    # boat partly under water: draw, then overdraw translucent sea below surface
    layer = img.copy(); draw_boat(layer, cx, cy, a)
    if ph in ('dive', 'away'):
        under = np.zeros((H, W), np.uint8); under[SEA_Y + 4:] = 1
        m = under.astype(bool)
        mix = cv2.addWeighted(layer, 0.35, img, 0.65, 0)
        layer[m] = mix[m]
    img = layer
    # splash
    if t > T0:
        # find entry time numerically (first frame where phase becomes dive)
        te = next((k / 100 for k in range(int(T0 * 100), 1400) if boat_state(k / 100)[3] in ('dive', 'away')), None)
        if te is not None and t >= te:
            u = t - te; xe = boat_state(te)[0]
            for dx, sp, r in SPL:
                vx = dx * 380 * sp; vy = -900 * sp * (0.6 + 0.4 * abs(dx))
                x = xe + 60 + vx * u; y = SEA_Y + vy * u + 0.5 * 1700 * u * u
                if y < SEA_Y + 5 and u < 1.6:
                    cv2.circle(img, (int(x), int(y)), int(r * (1 - u / 1.8)) + 1, (250, 245, 240), -1, cv2.LINE_AA)
            if u < 2.5:
                rr = int(40 + 420 * u); k = max(0, 1 - u / 2.5)
                cv2.ellipse(img, (int(xe + 60), SEA_Y + 14), (rr, int(rr * 0.08) + 4), 0, 0, 360, (240, 235, 225), max(1, int(6 * k)), cv2.LINE_AA)
        if ph == 'away':
            for k in range(8):
                x0 = cx + 150 + k * 55
                cv2.line(img, (int(x0), int(surface(x0, t) + 2)), (int(x0 + 45), int(surface(x0 + 45, t) + 8 + k * 2)), (245, 240, 235), 4, cv2.LINE_AA)
    return img

# ---------------------------------------------------------------- a2: cut-away, backward seats
def person(img, hip, a, s, lean):
    """seated stick person facing right (towards the boat's stern) in boat frame; back against seat on the left"""
    pts = lambda P: xf(P, hip[0], hip[1], a, s)
    torso = pts([(0, 0), (-lean, -70)])
    head = pts([(-lean - 2, -98)])[0]
    knee = pts([(45, 0)])[0]; foot = pts([(48, 45)])[0]
    col = (60, 60, 60)
    cv2.line(img, tuple(np.int32(torso[0])), tuple(np.int32(torso[1])), col, 14, cv2.LINE_AA)
    cv2.circle(img, tuple(np.int32(head)), int(20 * s), (150, 190, 230), -1, cv2.LINE_AA)
    cv2.line(img, tuple(np.int32(torso[0])), tuple(np.int32(knee)), col, 12, cv2.LINE_AA)
    cv2.line(img, tuple(np.int32(knee)), tuple(np.int32(foot)), col, 12, cv2.LINE_AA)
    # strap
    st = pts([(-lean * 0.5 - 8, -55), (-lean * 0.2 + 10, -20)])
    cv2.line(img, tuple(np.int32(st[0])), tuple(np.int32(st[1])), YEL, 6, cv2.LINE_AA)

BIG = 3.0
def a2(t):
    img = grad((70, 40, 20), (35, 20, 10), H)
    # phases: 0-2 tilted on ramp, 2-3.2 falling (slight rotate), 3.2 impact, 3.2-5 jolt, 5-12 level, calm
    if t < 2.0: a = -0.61; y = 880
    elif t < 3.2: u = (t - 2) / 1.2; a = -0.61 - 0.35 * ease(u); y = 880 + 60 * u
    else:
        u = t - 3.2; a = (-0.96) * (1 - ease(u / 1.8)); y = 940 - 20 * ease(u / 1.8)
    shake = 0
    if 3.2 <= t < 4.0: shake = 18 * math.sin((t - 3.2) * 60) * (1 - (t - 3.2) / 0.8)
    cx, cy = 540 + shake, y
    s = BIG
    # water line for after impact
    if t >= 3.0:
        wy = int(1030 + 20 * math.sin(t * 1.5))
        img[wy:] = (img[wy:] * 0.4 + np.array([160, 110, 40]) * 0.6).astype(np.uint8)
        xs = np.arange(0, W + 40, 30); ys = wy + 8 * np.sin(xs / 60.0 + t * 3)
        cv2.polylines(img, [np.int32(np.stack([xs, ys], 1)).reshape(-1, 1, 2)], False, (240, 230, 220), 5, cv2.LINE_AA)
    # hull outline (cut-away): orange shell, inner cabin pale
    poly(img, xf(HULL, cx, cy, a, s), ORANGE)
    inner = [(-128, -8), (-100, -30), (-55, -44), (60, -47), (122, -36), (135, -14), (130, 25), (60, 43), (-40, 42), (-105, 28)]
    poly(img, xf(inner, cx, cy, a, s), (215, 230, 240))
    poly(img, xf(HULL, cx, cy, a, s), (0, 60, 150), fill=False, th=5)
    # seats facing the stern (right), backrest on the bow side (left)
    lean = 8
    jolt = 0.0
    if 3.2 <= t < 4.2: jolt = math.sin((t - 3.2) / 1.0 * math.pi)
    for k, bx in enumerate((-85, -35, 15, 65)):
        seat_b = xf([(bx - 6, 30), (bx - 6, -30), (bx + 2, -32), (bx + 2, 30)], cx, cy, a, s)
        poly(img, seat_b, (90, 90, 120))
        poly(img, xf([(bx - 6, 30), (bx + 30, 30), (bx + 30, 36), (bx - 6, 36)], cx, cy, a, s), (90, 90, 120))
        hip = xf([(bx + 12, 26)], cx, cy, a, s)[0]
        person(img, hip, a, s * 0.42, lean + 6 * jolt)
    # jolt arrows: from the bow pushing back into the seat
    if 3.15 <= t < 5.5:
        k = min(1, (t - 3.15) / 0.3) * (1 - max(0, (t - 4.8) / 0.7))
        for dy in (-10, 10):
            p0 = xf([(-175, dy)], cx, cy, a, s)[0]; p1 = xf([(-120, dy)], cx, cy, a, s)[0]
            # arrow points from front towards the seats (direction of pressure on people = backwards)
            q0 = xf([(-40, -60 + dy * 2)], cx, cy, a, s)[0]; q1 = xf([(-95, -60 + dy * 2)], cx, cy, a, s)[0]
        col = tuple(int(c * k + (1 - k) * 60) for c in (40, 40, 235))
        for bx in (-85, -35, 15, 65):
            q0 = xf([(bx + 30, -14)], cx, cy, a, s)[0]; q1 = xf([(bx + 4, -14)], cx, cy, a, s)[0]
            cv2.arrowedLine(img, tuple(np.int32(q0)), tuple(np.int32(q1)), col, 9, cv2.LINE_AA, tipLength=0.5)
    return img

if __name__ == '__main__':
    import sys
    for name, fn, dur in [c for c in (('a1', a1, 14), ('a2', a2, 12)) if c[0] in sys.argv[1:] or len(sys.argv) == 1]:
        if len(sys.argv) > 2 and sys.argv[1] == 'still':
            break
        p = writer(name)
        for i in range(int(dur * FPS)):
            p.stdin.write(fn(i / FPS).tobytes())
        p.stdin.close(); p.wait(); print('ok', name)
    if len(sys.argv) > 2 and sys.argv[1] == 'still':
        fn = {'a1': a1, 'a2': a2}[sys.argv[2]]
        ts = [float(x) for x in sys.argv[3:]]
        row = [cv2.resize(fn(t), (270, 480)) for t in ts]
        cv2.imwrite(os.path.join(HERE, 'still.jpg'), np.hstack(row))
