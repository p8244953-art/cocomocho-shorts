"""Original Eng Fact animations for 2026-12-30-s1 (rolling barrier on hill roads). Illustrations, not footage.
c1 (10 s): elevation close-up of a rolling barrier on a hill road: tall yellow EVA rollers with reflective bands between two
    steel rails, a valley and mountains behind. A car slides along the barrier from the left; the rollers it touches spin fast.
c2 (8 s): top view of a sharp hill curve with a plain steel railing: a car runs wide, hits it and stops dead (red jolt flash).
c3 (9 s): same curve with a rolling barrier: the car runs wide, touches the rollers, they spin and the car is steered back
    into its lane and drives on."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
YEL = (0, 205, 255); YEL_D = (0, 140, 200); STEEL = (170, 170, 165); STEEL_D = (110, 110, 105)
ASPH = (70, 68, 66); RED = (40, 40, 210)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def lerp(a, b, u): return a + (b - a) * u
def grad(top, bottom, h=H, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).copy()

# ------------------------------------------------------------------ shared: one roller in elevation
def roller(img, cx, ytop, ybot, r, phase):
    """Vertical cylinder of radius r (px) centred at cx, rotated by phase (rad). Shading + grooves show the spin."""
    x0, x1 = int(cx - r), int(cx + r)
    xs = np.arange(x0, x1 + 1)
    u = np.clip((xs - cx) / r, -1, 1)
    shade = 0.45 + 0.55 * np.sqrt(1 - u * u)
    col = (np.array(YEL, np.float32)[None, :] * shade[:, None]).astype(np.uint8)
    xa, xb = max(0, x0), min(W - 1, x1)
    if xb <= xa: return
    img[ytop:ybot, xa:xb + 1] = col[xa - x0:xb - x0 + 1][None, :, :]
    # grooves every 30 deg on the surface
    for k in range(12):
        a = phase + k * math.pi / 6
        if math.cos(a) <= 0.05: continue
        gx = int(cx + r * math.sin(a))
        cv2.line(img, (gx, ytop + 6), (gx, ybot - 6), YEL_D, max(2, int(6 * math.cos(a))), cv2.LINE_AA)
    # reflective bands (silver with red stripe), wrap round the barrel
    for yb in (ytop + int((ybot - ytop) * 0.18), ybot - int((ybot - ytop) * 0.30)):
        bh = int((ybot - ytop) * 0.11)
        band = (np.array((215, 215, 225), np.float32)[None, :] * shade[:, None]).astype(np.uint8)
        img[yb:yb + bh, xa:xb + 1] = band[xa - x0:xb - x0 + 1][None, :, :]
        for k in range(6):
            a = phase + k * math.pi / 3
            if math.cos(a) <= 0.1: continue
            gx = int(cx + r * math.sin(a))
            cv2.rectangle(img, (gx - 9, yb), (gx + 9, yb + bh), (40, 40, 200), -1)
    cv2.ellipse(img, (int(cx), ytop), (int(r), max(4, r // 7)), 0, 0, 360, (0, 230, 255), -1, cv2.LINE_AA)

def scenery():
    img = grad((235, 200, 150), (250, 235, 215))          # sky (BGR)
    rng = np.random.default_rng(4)
    for layer, (base, amp, col) in enumerate([(760, 160, (175, 160, 140)), (880, 120, (120, 125, 100)), (1000, 90, (70, 95, 60))]):
        xs = np.arange(W + 1)
        ph = rng.uniform(0, 6, 3)
        ys = base - amp * (0.6 * np.sin(xs / 210 + ph[0]) + 0.3 * np.sin(xs / 90 + ph[1]) + 0.1 * np.sin(xs / 37 + ph[2]))
        pts = np.array([[0, H]] + [[x, int(y)] for x, y in zip(xs, ys)] + [[W, H]], np.int32)
        cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
    return img.astype(np.uint8)

# ------------------------------------------------------------------ c1: elevation close-up with car sliding along
def car_side(img, x, y, scale=1.0, t=0.0):
    """Simple hatchback, side view, facing right. (x, y) = rear-bottom corner of the body."""
    s = scale
    body = np.array([[0, 0], [0, -95], [40, -110], [120, -175], [330, -180], [430, -115], [560, -100], [580, -60], [580, 0]], np.float32)
    pts = (body * s + [x, y]).astype(np.int32)
    cv2.fillPoly(img, [pts], (45, 45, 190), cv2.LINE_AA)
    win = np.array([[135, -160], [320, -164], [405, -112], [70, -108]], np.float32)
    cv2.fillPoly(img, [(win * s + [x, y]).astype(np.int32)], (90, 60, 40), cv2.LINE_AA)
    cv2.line(img, (int(x + 230 * s), int(y - 162 * s)), (int(x + 230 * s), int(y - 108 * s)), (45, 45, 190), int(10 * s))
    cv2.rectangle(img, (int(x + 545 * s), int(y - 85 * s)), (int(x + 578 * s), int(y - 62 * s)), (180, 240, 255), -1)
    for wx in (110, 460):
        c = (int(x + wx * s), int(y + 5 * s))
        cv2.circle(img, c, int(58 * s), (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(img, c, int(32 * s), (150, 150, 150), -1, cv2.LINE_AA)
        for k in range(5):
            a = -t * 14 + k * 2 * math.pi / 5
            cv2.line(img, c, (int(c[0] + 30 * s * math.cos(a)), int(c[1] + 30 * s * math.sin(a))), (80, 80, 80), int(6 * s))

def c1():
    w = writer('c1'); n = 10 * FPS
    bg = scenery()
    R, PITCH = 88, 214
    ytop, ybot = 1010, 1420
    nroll = 12
    phases = np.zeros(nroll)
    for f in range(n):
        t = f / FPS
        cam = 120 * t                                  # slow pan to the right
        img = bg.copy()
        # road shoulder and asphalt in front
        img[1420:] = ASPH
        cv2.rectangle(img, (0, 1430), (W, 1446), (230, 230, 230), -1)
        # car position (world x of its front)
        carx = lerp(520, 1900, t / 9.5)
        for i in range(nroll):
            wx = 60 + i * PITCH - (cam % PITCH) - PITCH
            sx = wx
            # car body spans [carx-580, carx] in screen space; rollers in contact spin with the car's speed
            v = 0.0
            if carx - 940 < sx < carx + 20: v = 9.0
            phases[i] += (0.6 + v) / FPS
            roller(img, sx, ytop, ybot, R, phases[i] + i)
        # steel rails top and bottom + posts
        for yy in (ytop - 30, ybot - 10):
            cv2.rectangle(img, (0, yy), (W, yy + 34), STEEL, -1)
            cv2.rectangle(img, (0, yy + 26), (W, yy + 34), STEEL_D, -1)
        for i in range(nroll):
            px = 60 + i * PITCH - (cam % PITCH) - PITCH + PITCH // 2
            cv2.rectangle(img, (int(px - 14), ytop - 60), (int(px + 14), 1430), STEEL_D, -1)
        # car in front, sliding along
        car_side(img, carx - 580 * 1.6, 1560, 1.6, t)
        # sparks of contact: light streak
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ top view curve (c2 steel, c3 rollers)
CX, CY = -250, 1250            # centre of the curve (off screen left)
R_IN, R_OUT = 620, 900         # road edges; barrier just outside R_OUT
LANE = (R_IN + R_OUT) / 2
def topview_bg(rollers):
    img = np.zeros((H, W, 3), np.uint8); img[:] = (60, 110, 70)       # grass/hillside
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - CX, yy - CY)
    img[(d > R_OUT + 60)] = (40, 70, 50)                              # valley side, darker
    img[(d >= R_IN) & (d <= R_OUT)] = ASPH
    cv2.ellipse(img, (CX, CY), (int(LANE), int(LANE)), 0, -80, 80, (235, 235, 235), 6, cv2.LINE_AA)
    if not rollers:
        cv2.ellipse(img, (CX, CY), (R_OUT + 22, R_OUT + 22), 0, -80, 80, STEEL, 24, cv2.LINE_AA)
        cv2.ellipse(img, (CX, CY), (R_OUT + 32, R_OUT + 32), 0, -80, 80, STEEL_D, 6, cv2.LINE_AA)
    return img

def car_top(img, x, y, ang, crush=0.0, scale=1.0):
    """Car seen from above, centred at (x, y), heading ang (rad, 0 = right)."""
    scale = 1.35; L, Wd = 230 * scale, 110 * scale
    front = L / 2 - crush * 40
    pts = np.array([[-L / 2, -Wd / 2], [front, -Wd / 2 + 8], [front, Wd / 2 - 8], [-L / 2, Wd / 2]])
    c, s = math.cos(ang), math.sin(ang)
    rot = lambda p: (int(x + p[0] * c - p[1] * s), int(y + p[0] * s + p[1] * c))
    cv2.fillPoly(img, [np.array([rot(p) for p in pts], np.int32)], (45, 45, 190), cv2.LINE_AA)
    ws = np.array([[front - 70, -Wd / 2 + 14], [front - 30, -Wd / 2 + 18], [front - 30, Wd / 2 - 18], [front - 70, Wd / 2 - 14]])
    cv2.fillPoly(img, [np.array([rot(p) for p in ws], np.int32)], (90, 60, 40), cv2.LINE_AA)
    rw = np.array([[-L / 2 + 20, -Wd / 2 + 14], [-L / 2 + 45, -Wd / 2 + 14], [-L / 2 + 45, Wd / 2 - 14], [-L / 2 + 20, Wd / 2 - 14]])
    cv2.fillPoly(img, [np.array([rot(p) for p in rw], np.int32)], (90, 60, 40), cv2.LINE_AA)

def path_point(theta, rad):
    return CX + rad * math.cos(theta), CY + rad * math.sin(theta)

def c2():
    w = writer('c2'); n = 8 * FPS
    bg = topview_bg(False)
    hit_t = 3.0
    for f in range(n):
        t = f / FPS
        img = bg.copy()
        if t < hit_t:
            u = t / hit_t
            th = lerp(-1.05, -0.35, u); rad = lerp(LANE, R_OUT - 78, ease(u))
            x, y = path_point(th, rad); ang = th + math.pi / 2 - 0.35 * ease(u)
            crush = 0
        else:
            th = -0.35; rad = R_OUT - 78; x, y = path_point(th, rad); ang = th + math.pi / 2 - 0.35
            k = min(1, (t - hit_t) / 0.2); crush = k
            shake = 14 * math.exp(-(t - hit_t) * 5) * math.sin((t - hit_t) * 60)
            x += shake
        car_top(img, x, y, ang, crush)
        if t >= hit_t:
            a = max(0, 1 - (t - hit_t) / 1.2)
            hx, hy = path_point(-0.33, R_OUT + 10)
            ov = img.copy()
            cv2.circle(ov, (int(hx), int(hy)), int(80 + 220 * (1 - a)), (30, 30, 255), -1, cv2.LINE_AA)
            img = cv2.addWeighted(ov, 0.55 * a, img, 1 - 0.55 * a, 0)
            for k in range(10):
                aa = k * math.pi / 5 + 0.3
                r1, r2 = 70 + 160 * (1 - a), 120 + 220 * (1 - a)
                cv2.line(img, (int(hx + r1 * math.cos(aa)), int(hy + r1 * math.sin(aa))),
                         (int(hx + r2 * math.cos(aa)), int(hy + r2 * math.sin(aa))), (0, 230, 255), 8, cv2.LINE_AA)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

def c3():
    w = writer('c3'); n = 9 * FPS
    bg = topview_bg(True)
    NR = 40
    thetas = np.linspace(-1.35, 1.35, NR)
    phases = np.zeros(NR)
    RR = R_OUT + 26
    hit, leave = 2.6, 4.2
    for f in range(n):
        t = f / FPS
        img = bg.copy()
        # car trajectory: runs wide, rides along the rollers, is steered back to the lane
        if t < hit:
            u = t / hit; th = lerp(-1.1, -0.45, u); rad = lerp(LANE, R_OUT - 82, ease(u)); yaw = -0.35 * ease(u)
        elif t < leave:
            u = (t - hit) / (leave - hit); th = lerp(-0.45, -0.05, u); rad = R_OUT - 82; yaw = lerp(-0.35, 0.05, ease(u))
        else:
            u = (t - leave) / 3.5; th = lerp(-0.05, 0.85, u); rad = lerp(R_OUT - 82, LANE, ease(min(1, u * 1.6))); yaw = lerp(0.05, 0.12, ease(u)) * (1 - ease(u))
        x, y = path_point(th, rad)
        car_top(img, x, y, th + math.pi / 2 + yaw)
        for i, tt in enumerate(thetas):
            touching = hit - 0.1 <= t <= leave + 0.1 and abs(tt - th) < 0.16
            phases[i] += (0.5 + (14 if touching else 0)) / FPS
            px, py = path_point(tt, RR)
            cv2.circle(img, (int(px), int(py)), 25, YEL, -1, cv2.LINE_AA)
            cv2.circle(img, (int(px), int(py)), 25, YEL_D, 3, cv2.LINE_AA)
            a = phases[i]
            cv2.line(img, (int(px - 20 * math.cos(a)), int(py - 20 * math.sin(a))), (int(px + 20 * math.cos(a)), int(py + 20 * math.sin(a))), (40, 40, 200), 6, cv2.LINE_AA)
            if touching:
                cv2.ellipse(img, (int(px), int(py)), (36, 36), 0, math.degrees(a), math.degrees(a) + 120, (255, 255, 255), 5, cv2.LINE_AA)
        # rails either side of the roller line
        cv2.ellipse(img, (CX, CY), (RR + 30, RR + 30), 0, -78, 78, STEEL, 8, cv2.LINE_AA)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['c1', 'c2', 'c3']): globals()[name](); print('ok', name)
