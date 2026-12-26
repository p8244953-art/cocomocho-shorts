"""Original Eng Fact animations for 2026-12-26-s3 (why tall chimneys have red/orange and white bands).
Writes clips/c1..c4.mp4 (1080x1920, 30 fps). Band rules follow ICAO Annex 14 Vol I 6.2.3.3 / Table 6-4
(bands ~1/7 of the height up to 210 m, max 30 m, odd number, darker colour at both ends) and FAA AC 70/7460-1M."""
import os, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
MUKTA = os.path.join(HERE, '..', '..', 'fonts', 'Mukta-ExtraBold.ttf')
rng = np.random.default_rng(263)
RED = np.array([40, 45, 215], np.float32)      # BGR aviation red/orange
ORANGE = np.array([20, 95, 235], np.float32)
WHITE = np.array([235, 238, 240], np.float32)
GREY = np.array([150, 150, 148], np.float32)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)

def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)

def label(img, text, xy, size=54, col=(255, 255, 255), bg=(0, 0, 0), anchor='mm'):
    im = Image.fromarray(cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(MUKTA, size, layout_engine=ImageFont.Layout.RAQM)
    bb = d.textbbox(xy, text, font=f, anchor=anchor)
    if bg is not None: d.rounded_rectangle((bb[0] - 18, bb[1] - 10, bb[2] + 18, bb[3] + 10), 14, fill=bg)
    d.text(xy, text, font=f, fill=col, anchor=anchor)
    img[:] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR).astype(img.dtype)

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

def sky(top, bottom):
    k = (YY / H)[..., None]
    return np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k

def chimney(img, cx, ybase, ytop, wb, wt, bands=7, dark=RED, light=WHITE, plain=False, fog=0.0, fogc=None, shown=None, light_k=1.0):
    """tapered cylinder; bands from the top: dark, light, dark ... (odd count -> both ends dark)"""
    hgt = ybase - ytop
    y0, y1 = int(max(0, ytop)), int(min(H, ybase))
    if y1 <= y0: return
    ys = np.arange(y0, y1, dtype=np.float32)
    half = (wt + (wb - wt) * (ys - ytop) / hgt) / 2
    x0, x1 = int(max(0, cx - wb / 2 - 2)), int(min(W, cx + wb / 2 + 2))
    xs = np.arange(x0, x1, dtype=np.float32)
    u = (xs[None, :] - cx) / half[:, None]                      # -1..1 across the cylinder
    inside = np.clip((1 - np.abs(u)) * half[:, None] * 0.8, 0, 1)
    band = np.clip(((ys - ytop) / hgt * bands).astype(int), 0, bands - 1)
    col = np.where((band % 2 == 0)[:, None, None], dark[None, None, :], light[None, None, :])
    if plain: col = np.broadcast_to(GREY, (len(ys), 1, 3))
    if shown is not None:                                      # bands painted so far (from the bottom)
        painted = (bands - 1 - band) < shown
        col = np.where(painted[:, None, None], col, GREY[None, None, :])
    shade = (0.55 + 0.55 * np.cos(np.clip(u + 0.35, -1.6, 1.6) * 1.0)) * light_k
    c = col * shade[..., None]
    if fog > 0: c = c * (1 - fog) + np.array(fogc, np.float32) * fog
    reg = img[y0:y1, x0:x1]
    reg[:] = reg * (1 - inside[..., None]) + c * inside[..., None]
    # top lip
    cv2.ellipse(img, (int(cx), int(ytop)), (int(wt / 2), int(max(3, wt * 0.08))), 0, 0, 360,
                tuple(float(v) for v in (np.array([30, 30, 32]) * (1 - fog) + (np.array(fogc) * fog if fog > 0 else 0))), -1, cv2.LINE_AA)

class Smoke:
    def __init__(self, x, y, n=60, drift=40.0, seed=1):
        r = np.random.default_rng(seed); self.x, self.y = x, y
        self.p = [(r.uniform(0, 6), r.uniform(-8, 8), r.uniform(0.6, 1.2)) for _ in range(n)]; self.drift = drift
    def draw(self, img, t, x=None, y=None, col=(205, 205, 210), alpha=0.55):
        x = self.x if x is None else x; y = self.y if y is None else y
        lay = np.zeros((H // 4, W // 4), np.float32)
        for (t0, dx, s) in self.p:
            age = (t + t0) % 6.0
            px = (x + dx + self.drift * age * 1.6 * s + 25 * math.sin(age * 1.3 + dx)) / 4
            py = (y - 70 * age * s) / 4
            rad = (10 + 16 * age * s) / 4
            cv2.circle(lay, (int(px), int(py)), int(rad), float(max(0, 1 - age / 6.0)), -1)
        lay = cv2.GaussianBlur(lay, (0, 0), 6)
        lay = cv2.resize(lay, (W, H))[..., None] * alpha
        img[:] = img * (1 - lay) + np.array(col, np.float32) * lay

def plane(img, x, y, s=1.0, ang=-4.0, col=(25, 25, 30), lights=None):
    c, si = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    def tr(a): return np.array([[x + s * (px * c - py * si), y + s * (px * si + py * c)] for px, py in a], np.int32)
    body = [(-60, -4), (40, -6), (58, -2), (60, 2), (40, 6), (-60, 5)]
    wing = [(-5, 0), (15, 0), (-15, 40), (-28, 40)]
    wing2 = [(-5, 0), (15, 0), (-12, -26), (-22, -26)]
    tail = [(-60, -4), (-46, -4), (-58, -26), (-66, -26)]
    for poly in (body, wing, wing2, tail): cv2.fillPoly(img, [tr(poly)], col, cv2.LINE_AA)
    if lights:
        for (px, py), lc in zip([(-26, 40), (-22, -26), (-66, -26)], lights):
            q = tr([(px, py)])[0]; cv2.circle(img, (int(q[0]), int(q[1])), max(3, int(5 * s)), lc, -1, cv2.LINE_AA)

def buildings(img, ybase, col, seed=3):
    r = np.random.default_rng(seed); x = 0
    while x < W:
        w = int(r.uniform(90, 220)); h = int(r.uniform(60, 200))
        cv2.rectangle(img, (x, ybase - h), (x + w, H), col, -1); x += w
    cv2.rectangle(img, (0, ybase), (W, H), col, -1)

def zoom(img, z, cx=W / 2, cy=H / 2):
    M = np.float32([[z, 0, cx * (1 - z)], [0, z, cy * (1 - z)]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def emit(p, img): p.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())

def c1(dur=9.0):
    """hook: low-angle dusk view of a banded chimney, smoke pouring out, a plane crossing behind it"""
    p = writer('c1'); base = sky((120, 70, 40), (120, 170, 245))
    sm = Smoke(560, 260, seed=5)
    for f in range(int(dur * FPS)):
        t = f / FPS; img = base.copy()
        cv2.circle(img, (860, 1150), 70, (170, 225, 255), -1, cv2.LINE_AA)
        plane(img, -150 + 150 * t, 470 + 8 * t, s=1.5, ang=-3, col=(40, 32, 30), lights=[(60, 60, 255), (80, 255, 80), (255, 255, 255)] if int(t * 2) % 2 else None)
        chimney(img, 560, 1750, 250, 230, 120, bands=7)
        sm.draw(img, t, 560, 250)
        buildings(img, 1640, (40, 35, 35))
        cv2.ellipse(img, (220, 1530), (110, 150), 0, 180, 360, (55, 50, 50), -1)    # cooling tower silhouettes
        cv2.rectangle(img, (110, 1530), (330, 1700), (55, 50, 50), -1)
        emit(p, zoom(img, 1.0 + 0.10 * ease(t / dur), 560, 800))
    p.stdin.close(); p.wait()

def c2(dur=9.0):
    """contrast test: in growing haze a plain grey chimney vanishes, the banded one stays visible"""
    p = writer('c2'); fogc = (178, 176, 172)
    base = sky((150, 140, 130), (190, 188, 184))
    for f in range(int(dur * FPS)):
        t = f / FPS; img = base.copy()
        fog = 0.25 + 0.6 * ease(t / (dur * 0.8))
        chimney(img, 300, 1700, 330, 170, 90, plain=True, fog=min(0.93, fog * 1.15), fogc=fogc)
        chimney(img, 780, 1700, 330, 170, 90, bands=7, dark=ORANGE, fog=fog * 0.55, fogc=fogc)
        buildings(img, 1660, tuple(int(v) for v in np.array([70, 70, 70]) * (1 - fog) + np.array(fogc) * fog))
        plane(img, 1180 - 170 * t, 260 + 6 * t, s=1.2, ang=180 + 4, col=tuple(int(v) for v in np.array([40, 40, 45]) * (1 - fog * 0.6) + np.array(fogc) * fog * 0.6))
        haze = np.clip(fog * 0.35, 0, 0.4)
        img = img * (1 - haze) + np.array(fogc, np.float32) * haze
        if t > 1.0:
            label(img, 'बिना पट्टी', (300, 1780), 52, (255, 255, 255), (60, 60, 60))
            label(img, 'पट्टियों वाली', (780, 1780), 52, (0, 0, 0), (0, 214, 255))
        emit(p, img)
    p.stdin.close(); p.wait()

def c3(dur=9.0):
    """blueprint: bands painted one by one from the bottom, numbered 1..7, darker colour at both ends"""
    p = writer('c3'); base = np.zeros((H, W, 3), np.float32); base[:] = (70, 40, 18)
    for gx in range(0, W, 60): cv2.line(base, (gx, 0), (gx, H), (95, 62, 35), 1)
    for gy in range(0, H, 60): cv2.line(base, (0, gy), (W, gy), (95, 62, 35), 1)
    top, bot = 330, 1650; hb = (bot - top) / 7
    for f in range(int(dur * FPS)):
        t = f / FPS; img = base.copy()
        shown = min(7, int(t / 0.75) + 1)
        chimney(img, 470, bot, top, 260, 150, bands=7, dark=ORANGE, shown=shown, light_k=1.05)
        for k in range(shown):
            yc = int(bot - hb * (k + 0.5))
            cv2.line(img, (640, yc), (700, yc), (255, 255, 255), 3, cv2.LINE_AA)
            label(img, str(k + 1), (745, yc), 58, (255, 255, 255), None)
        # height bracket
        cv2.line(img, (190, top), (190, bot), (0, 214, 255), 4, cv2.LINE_AA)
        for yy in (top, bot): cv2.line(img, (170, yy), (210, yy), (0, 214, 255), 4, cv2.LINE_AA)
        y1 = int(bot - hb); cv2.line(img, (250, y1), (250, bot), (255, 255, 255), 3, cv2.LINE_AA)
        if t > 1.0: label(img, 'ऊँचाई ÷ 7', (190, top - 70), 56, (0, 0, 0), (0, 214, 255))
        if shown == 7 and t > 6.0:
            label(img, 'ऊपर: गहरा रंग', (800, top + 40), 50, (255, 255, 255), (30, 60, 200))
            label(img, 'नीचे: गहरा रंग', (800, bot + 90), 50, (255, 255, 255), (30, 60, 200))
        emit(p, img)
    p.stdin.close(); p.wait()

def c4(dur=11.0):
    """night: paint can't be seen, red obstacle lights blink at the top and middle; a plane passes with its own lights"""
    p = writer('c4'); base = sky((40, 15, 8), (75, 45, 30))
    stars = [(int(rng.uniform(0, W)), int(rng.uniform(0, 1100)), rng.uniform(0.3, 1)) for _ in range(140)]
    for (x, y, b) in stars: cv2.circle(base, (x, y), 2, (255 * b, 255 * b, 255 * b), -1)
    for f in range(int(dur * FPS)):
        t = f / FPS; img = base.copy()
        chimney(img, 600, 1750, 380, 220, 120, bands=7, light_k=0.16)
        on = (t % 1.5) < 0.75
        for yy, wv in ((395, 60), (1060, 85)):
            for dx in (-wv / 2, 0, wv / 2):
                col = (40, 40, 255) if on else (20, 20, 90)
                if on:
                    glow = np.zeros((H, W), np.float32); cv2.circle(glow, (int(600 + dx), yy), 40, 1.0, -1)
                    glow = cv2.GaussianBlur(glow, (0, 0), 18)[..., None] * 0.7
                    img = img * (1 - glow) + np.array([60, 60, 255], np.float32) * glow
                cv2.circle(img, (int(600 + dx), yy), 9, col, -1, cv2.LINE_AA)
        # a far, taller mast with a white strobe
        cv2.line(img, (140, 1650), (140, 520), (60, 45, 40), 6)
        if (t % 1.2) < 0.12:
            glow = np.zeros((H, W), np.float32); cv2.circle(glow, (140, 520), 70, 1.0, -1)
            glow = cv2.GaussianBlur(glow, (0, 0), 30)[..., None]
            img = img * (1 - glow) + np.array([255, 255, 255], np.float32) * glow
        buildings(img, 1700, (25, 18, 15), seed=9)
        px = -200 + 150 * t
        plane(img, px, 700 - 25 * t, s=1.4, ang=-8, col=(20, 15, 12),
              lights=[(60, 60, 255), (80, 255, 80), (255, 255, 255) if (t % 1.0) < 0.15 else (60, 60, 60)])
        emit(p, img)
    p.stdin.close(); p.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['c1', 'c2', 'c3', 'c4']): globals()[name](); print('ok', name)
