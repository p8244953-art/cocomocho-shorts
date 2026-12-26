"""Original Eng Fact animations for 2026-12-26-s1 (runway approach lights: sequenced flashers, 'the rabbit').
Writes clips/c1..c4.mp4 (1080x1920, 30 fps). Geometry follows FAA ALSF-2: barrettes every 100 ft (30 m) out to
2400 ft (~730 m), 15 sequenced flashers on the outer part, flashing farthest -> nearest, twice a second."""
import os, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
MUKTA = os.path.join(HERE, '..', '..', 'fonts', 'Mukta-ExtraBold.ttf')
rng = np.random.default_rng(26)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)

def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)

def label(img, text, xy, size=54, col=(255, 255, 255), bg=(0, 0, 0), anchor='mm'):
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(MUKTA, size, layout_engine=ImageFont.Layout.RAQM)
    bb = d.textbbox(xy, text, font=f, anchor=anchor)
    if bg is not None: d.rounded_rectangle((bb[0] - 18, bb[1] - 10, bb[2] + 18, bb[3] + 10), 14, fill=bg)
    d.text(xy, text, font=f, fill=col, anchor=anchor)
    img[:] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

# ---------------------------------------------------------------- the light field (metres; z = distance past threshold, negative = before)
FLASH_Z = [-(305 + 30 * k) for k in range(14, -1, -1)]          # 15 flashers, 1000..2400 ft out (farthest first)
FLASH_Z = sorted(FLASH_Z)                                         # -725 ... -305, farthest first
STARS = [(int(rng.uniform(0, W)), int(rng.uniform(0, 800)), rng.uniform(0.3, 1)) for _ in range(160)]
CITY = [(rng.uniform(-3000, 3000), rng.uniform(1500, 5000), rng.uniform(0.3, 1), int(rng.integers(0, 3))) for _ in range(500)]

def lights():
    L = []   # (x, z, colour BGR, size)
    for z in range(-720, 0, 30):                                   # centreline barrettes (5 lamps across ~4 m)
        for dx in (-2, -1, 0, 1, 2): L.append((dx * 1.0, z, (235, 245, 255), 1.0))
    for dx in range(-15, 16, 1): L.append((dx * 1.0, -305, (235, 245, 255), 1.0))   # 1000 ft crossbar
    for z in range(-270, 0, 30):                                   # red side row barrettes (first 300 m)
        for s in (-1, 1):
            for k in range(3): L.append((s * (7 + k * 1.2), z, (40, 40, 255), 1.0))
    for dx in range(-24, 25, 2): L.append((dx * 1.0, 0, (90, 255, 90), 1.3))        # green threshold bar
    for z in range(0, 3200, 60):                                   # runway edge lights
        for s in (-1, 1): L.append((s * 23.0, z, (200, 235, 255), 0.9))
    for z in range(15, 3200, 15): L.append((0.0, z, (230, 240, 255), 0.6))         # runway centreline
    return L
LIGHTS = lights()

def rabbit_index(t):
    """which flasher is lit at time t: a full run farthest->nearest every 0.5 s (twice a second)"""
    ph = (t % 0.5) / 0.5
    return int(ph * 15) if ph < 15 / 16.0 else None

def pilot_view(t, cam_z, cam_h, fog=0.0, yaw=0.0, hz=620):
    img = np.zeros((H, W, 3), np.float32)
    a = np.linspace(0, 1, hz)[:, None]
    img[:hz] = (np.array([45, 18, 8])[None, None, :] * (1 - a[..., None]) + np.array([95, 55, 35])[None, None, :] * a[..., None])
    b = np.linspace(0, 1, H - hz)[:, None]
    img[hz:] = (np.array([22, 26, 20])[None, None, :] * (1 - b[..., None]) + np.array([8, 10, 8])[None, None, :] * b[..., None])
    for x, y, b in STARS: img[y, x] = (200 * b, 200 * b, 220 * b)
    f = 3000.0
    glow = np.zeros_like(img)
    def proj(x, z):
        dz = z - cam_z
        if dz < 8: return None
        return (W / 2 + f * (x - yaw) / dz, hz + f * cam_h / dz, dz)
    # runway surface
    q = [proj(-23, 0), proj(23, 0), proj(23, 3200), proj(-23, 3200)]
    if all(q):
        cv2.fillPoly(img, [np.array([[p[0], p[1]] for p in q], np.int32)], (30, 28, 26), cv2.LINE_AA)
    for cx, cz, b, c in CITY:
        p = proj(cx, cz)
        if p and p[1] < H:
            col = [(80, 170, 255), (220, 220, 255), (60, 120, 255)][c]
            cv2.circle(glow, (int(p[0]), int(p[1])), 2, tuple(v * b * 0.7 for v in col), -1)
    vis = 1e9 if fog <= 0 else 1.0 / fog
    for x, z, col, s in LIGHTS:
        p = proj(x, z)
        if not p or p[1] > H + 20: continue
        k = math.exp(-p[2] / vis)
        if k < 0.03: continue
        r = max(1, int(s * 1500 / p[2]))
        cv2.circle(glow, (int(p[0]), int(p[1])), r, tuple(v * k for v in col), -1, cv2.LINE_AA)
    i = rabbit_index(t)
    if i is not None:
        for j, tail in ((i, 1.0), (i - 1, 0.35)):
            if j < 0: continue
            p = proj(0, FLASH_Z[j])
            if not p: continue
            k = math.exp(-p[2] / (vis * 3.5))          # strobes punch much further through fog
            r = max(5, int(9000 / p[2]))
            cv2.circle(glow, (int(p[0]), int(p[1])), r, (255 * k * tail, 255 * k * tail, 255 * k * tail), -1, cv2.LINE_AA)
    g1 = cv2.GaussianBlur(glow, (0, 0), 3); g2 = cv2.GaussianBlur(glow, (0, 0), 18)
    img = img + glow + g1 * 1.6 + g2 * 2.2
    if fog > 0:
        fogc = np.array([110, 105, 100], np.float32)
        yy = np.arange(H, dtype=np.float32)[:, None, None]
        amt = np.clip(0.55 + 0.35 * (1 - np.abs(yy - hz) / 900), 0, 0.92) * min(1, fog * 800)
        img = img * (1 - amt * 0.65) + fogc * amt * 0.65
    return np.clip(img, 0, 255).astype(np.uint8)

def c1(dur=9.0):
    """pilot's-eye night approach on a 3 degree path, the rabbit running at the runway"""
    p = writer('c1'); n = int(dur * FPS)
    for fi in range(n):
        t = fi / FPS
        d = 950 - t * 62                      # metres before the threshold
        img = pilot_view(t, -d, d * 0.0524 + 3, yaw=1.5 * math.sin(t * 0.7))
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

def c3(dur=9.0):
    """the same approach in thick fog: only the strobes and then the near lights show"""
    p = writer('c3'); n = int(dur * FPS)
    for fi in range(n):
        t = fi / FPS
        d = 820 - t * 55
        fog = 1 / 260.0
        img = pilot_view(t, -d, d * 0.0524 + 3, fog=fog, yaw=0.8 * math.sin(t * 0.6))
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

# ---------------------------------------------------------------- top-view diagram
def c2(dur=13.0, slow=6.0):
    """plan view: runway at the top, the approach light line below it with a ruler; flashers light one by one.
    First half slowed down (labelled), then real speed."""
    p = writer('c2'); n = int(dur * FPS)
    TH_Y, END_Y, CX = 470, 1320, 540          # threshold y, 730 m out y
    m2px = (END_Y - TH_Y) / 730.0
    for fi in range(n):
        t = fi / FPS
        img = np.zeros((H, W, 3), np.uint8); img[:] = (40, 22, 12)
        for gx in range(0, W, 60): cv2.line(img, (gx, 0), (gx, H), (55, 35, 22), 1)
        for gy in range(0, H, 60): cv2.line(img, (0, gy), (W, gy), (55, 35, 22), 1)
        cv2.rectangle(img, (CX - 95, 40), (CX + 95, TH_Y), (60, 58, 56), -1)               # runway
        for y in range(60, TH_Y - 90, 70): cv2.rectangle(img, (CX - 5, y), (CX + 5, y + 35), (230, 230, 230), -1)
        for k in range(8): cv2.rectangle(img, (CX - 85 + k * 22, TH_Y - 70), (CX - 75 + k * 22, TH_Y - 20), (230, 230, 230), -1)
        label(img, 'रनवे', (CX, 300), 56, col=(255, 255, 255), bg=(60, 58, 56))
        for x in range(CX - 95, CX + 96, 14): cv2.circle(img, (x, TH_Y), 6, (90, 255, 90), -1, cv2.LINE_AA)
        bars = list(range(30, 731, 30))
        reveal = ease(t / 1.6)
        for zm in bars:
            if zm / 730 > reveal: continue
            y = int(TH_Y + zm * m2px)
            for dx in (-2, -1, 0, 1, 2): cv2.circle(img, (CX + dx * 13, y), 5, (230, 240, 255), -1, cv2.LINE_AA)
            if zm <= 270:
                for s in (-1, 1): cv2.circle(img, (CX + s * 70, y), 5, (40, 40, 255), -1, cv2.LINE_AA)
            if zm == 300:
                for dx in range(-9, 10): cv2.circle(img, (CX + dx * 13, y), 5, (230, 240, 255), -1, cv2.LINE_AA)
        # ruler
        rx = CX + 260
        cv2.line(img, (rx, TH_Y), (rx, int(TH_Y + (END_Y - TH_Y) * reveal)), (0, 214, 255), 6)
        cv2.line(img, (rx - 25, TH_Y), (rx + 25, TH_Y), (0, 214, 255), 6)
        if reveal >= 1:
            cv2.line(img, (rx - 25, END_Y), (rx + 25, END_Y), (0, 214, 255), 6)
            label(img, '~730 मीटर', (rx + 10, (TH_Y + END_Y) // 2), 56, col=(0, 0, 0), bg=(0, 214, 255))
        # flashers
        if t > 1.8:
            tt = t - 1.8
            sp = slow if tt < 6.0 else 1.0
            tt2 = tt / slow if tt < 6.0 else (6.0 / slow + (tt - 6.0))
            i = rabbit_index(tt2)
            for j, z in enumerate(FLASH_Z):
                y = int(TH_Y + (-z) * m2px)
                cv2.circle(img, (CX, y), 9, (120, 120, 120), 2, cv2.LINE_AA)
            if i is not None:
                glow = np.zeros_like(img, dtype=np.float32)
                for j, a in ((i, 1.0), (i - 1, 0.4), (i - 2, 0.15)):
                    if j < 0: continue
                    y = int(TH_Y + (-FLASH_Z[j]) * m2px)
                    cv2.circle(glow, (CX, y), 26, (255 * a, 255 * a, 255 * a), -1, cv2.LINE_AA)
                img = np.clip(img + cv2.GaussianBlur(glow, (0, 0), 10) * 1.8 + glow * 0.8, 0, 255).astype(np.uint8)
                y = int(TH_Y + (-FLASH_Z[i]) * m2px)
                label(img, '%d' % (15 - i), (CX - 150, y), 50, col=(0, 0, 0), bg=(255, 255, 255))
            cv2.arrowedLine(img, (CX - 300, END_Y - 40), (CX - 300, TH_Y + 300), (0, 214, 255), 10, cv2.LINE_AA, tipLength=0.08)
            label(img, '15 फ़्लैशर', (CX - 300, END_Y + 30), 50, col=(0, 0, 0), bg=(0, 214, 255))
            label(img, 'धीमा करके' if tt < 6.0 else 'असली रफ़्तार: सेकंड में 2 बार', (CX, 1640), 52, col=(255, 255, 255), bg=(30, 30, 200))
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

# ---------------------------------------------------------------- side view: a jet comes down over the lights and lands
def jet(img, x, y, s=1.0, pitch=-3.0):
    pts = np.array([[-200, 0], [-170, -22], [150, -26], [205, -8], [210, 6], [150, 22], [-170, 18]], np.float32)
    fin = np.array([[-170, -22], [-205, -110], [-150, -110], [-100, -24]], np.float32)
    wing = np.array([[-20, 8], [40, 8], [-40, 46], [-75, 46]], np.float32)
    c, si = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    def tr(a): return np.array([[x + s * (px * c - py * si), y + s * (px * si + py * c)] for px, py in a], np.int32)
    for poly, col in ((pts, (210, 205, 200)), (fin, (60, 60, 200)), (wing, (170, 165, 160))):
        cv2.fillPoly(img, [tr(poly)], col, cv2.LINE_AA)
    for k in range(9):
        wx, wy = tr([[110 - k * 30, -10]])[0]; cv2.circle(img, (int(wx), int(wy)), int(4 * s), (80, 200, 255), -1)
    return tr([[205, 10]])[0]

def c4(dur=10.0):
    p = writer('c4'); n = int(dur * FPS)
    GY = 1380
    for fi in range(n):
        t = fi / FPS
        img = np.zeros((H, W, 3), np.float32)
        a = np.linspace(0, 1, GY)[:, None]
        img[:GY] = (np.array([45, 18, 8])[None, None, :] * (1 - a[..., None]) + np.array([90, 50, 30])[None, None, :] * a[..., None])
        img[GY:] = (16, 14, 12)
        for x, y, b in STARS: img[y, x] = (200 * b, 200 * b, 220 * b)
        glow = np.zeros_like(img)
        TH_X = 760                                          # threshold x on screen; approach to the left
        sc = 0.9                                            # px per metre (scroll)
        off = t * 70
        for zm in range(-1200, 1500, 30):
            x = TH_X + (zm) * sc - off
            if -20 < x < W + 20:
                col = (90, 255, 90) if zm == 0 else ((235, 245, 255) if zm < 0 else (200, 235, 255))
                cv2.circle(glow, (int(x), GY), 5 if zm >= 0 else 6, col, -1, cv2.LINE_AA)
        cv2.rectangle(img, (int(TH_X - off), GY - 4), (W + 50, GY + 6), (45, 43, 40), -1)
        i = rabbit_index(t)
        if i is not None:
            x = TH_X + FLASH_Z[i] * sc - off
            cv2.circle(glow, (int(x), GY - 4), 20, (255, 255, 255), -1, cv2.LINE_AA)
        # jet on a 3 degree path; touches down ~ t = 7.5 s
        td = 7.5
        jx = 300 + min(t, td) * 22 + max(0, t - td) * 10
        jy = GY - 60 - max(0, td - t) * 46 - 0 * t
        pitch = -3 if t < td - 1.2 else -3 + 6 * ease((t - td + 1.2) / 1.0)
        nose = jet(img, jx, jy, 1.05, pitch)
        beam = np.array([[nose[0], nose[1]], [nose[0] + 520, nose[1] + 90 + max(0, td - t) * 20], [nose[0] + 520, nose[1] + 210]], np.int32)
        bl = np.zeros_like(img); cv2.fillPoly(bl, [beam], (60, 70, 80), cv2.LINE_AA)
        img = img + cv2.GaussianBlur(bl, (0, 0), 25)
        cv2.circle(glow, (int(nose[0]), int(nose[1])), 10, (255, 255, 255), -1, cv2.LINE_AA)
        img = img + glow + cv2.GaussianBlur(glow, (0, 0), 6) * 1.6 + cv2.GaussianBlur(glow, (0, 0), 22) * 1.8
        img = np.clip(img, 0, 255).astype(np.uint8)
        if t > td: label(img, 'टचडाउन!', (W // 2, GY + 140), 64, col=(0, 0, 0), bg=(0, 214, 255))
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

if __name__ == '__main__':
    import sys
    which = sys.argv[1:] or ['c1', 'c2', 'c3', 'c4']
    for w in which: globals()[w](); print('ok', w)
