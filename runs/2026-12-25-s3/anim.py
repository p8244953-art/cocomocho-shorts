"""Original Eng Fact animations for 2026-12-25-s3 (Kashi ropeway: detachable gondola). Writes clips/c1..c4.mp4 (1080x1920, 30 fps)."""
import os, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
MUKTA = os.path.join(HERE, '..', '..', 'fonts', 'Mukta-ExtraBold.ttf')
rng = np.random.default_rng(11)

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

def sky(img, top=(90, 40, 30), bot=(120, 170, 245)):
    h = img.shape[0]
    a = np.linspace(0, 1, h)[:, None]
    img[:] = (np.array(top)[None, None, :] * (1 - a[..., None]) + np.array(bot)[None, None, :] * a[..., None]).astype(np.uint8)

def city(img, y0, off=0.0):
    """Varanasi-style skyline silhouette: houses, temple spires, ghats, river."""
    col = (60, 45, 55)
    xs = 0; k = 0
    while xs < W + 300:
        w = 70 + (k * 37) % 90; h = 90 + (k * 53) % 170
        x = int(xs - off % 300)
        cv2.rectangle(img, (x, y0 - h), (x + w, y0), col, -1)
        for wy in range(y0 - h + 25, y0 - 20, 45):
            for wx in range(x + 12, x + w - 15, 28):
                if (wx * 7 + wy * 3 + k) % 5 == 0: cv2.rectangle(img, (wx, wy), (wx + 10, wy + 16), (80, 200, 255), -1)
        if k % 4 == 1:   # temple shikhara
            cx = x + w // 2
            pts = np.array([[x - 10, y0 - h], [cx, y0 - h - 170], [x + w + 10, y0 - h]], np.int32)
            cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
            cv2.line(img, (cx, y0 - h - 170), (cx, y0 - h - 215), col, 5)
            cv2.fillPoly(img, [np.array([[cx, y0 - h - 215], [cx + 34, y0 - h - 203], [cx, y0 - h - 191]], np.int32)], (40, 120, 255), cv2.LINE_AA)
        xs += w + 6; k += 1
    cv2.rectangle(img, (0, y0), (W, H), (70, 55, 60), -1)
    # river band with shimmer
    cv2.rectangle(img, (0, y0 + 120), (W, H), (120, 95, 60), -1)
    for i in range(40):
        yy = y0 + 140 + (i * 47) % (H - y0 - 150); xx = int((i * 211 + off * 0.5) % W)
        cv2.line(img, (xx, yy), (xx + 60, yy), (170, 150, 120), 3)

def tower(img, xb, yb, xt, yt, col=(150, 150, 160)):
    """tapered lattice pylon from base (xb, yb) to top (xt, yt), with a crossarm."""
    hw_b, hw_t = 48, 16
    L = [(xb - hw_b, yb), (xt - hw_t, yt)]; R = [(xb + hw_b, yb), (xt + hw_t, yt)]
    cv2.line(img, L[0], L[1], col, 9, cv2.LINE_AA); cv2.line(img, R[0], R[1], col, 9, cv2.LINE_AA)
    n = 9
    for i in range(n):
        a, b = i / n, (i + 1) / n
        pl = lambda s: (int(L[0][0] + (L[1][0] - L[0][0]) * s), int(L[0][1] + (L[1][1] - L[0][1]) * s))
        pr = lambda s: (int(R[0][0] + (R[1][0] - R[0][0]) * s), int(R[0][1] + (R[1][1] - R[0][1]) * s))
        cv2.line(img, pl(a), pr(b), col, 4, cv2.LINE_AA); cv2.line(img, pr(a), pl(b), col, 4, cv2.LINE_AA)
    cv2.rectangle(img, (xt - 130, yt - 14), (xt + 130, yt + 6), col, -1)

def rope_path(p0, p1, sag, n=60):
    xs = np.linspace(p0[0], p1[0], n); t = np.linspace(0, 1, n)
    ys = p0[1] + (p1[1] - p0[1]) * t + sag * 4 * t * (1 - t)
    return np.stack([xs, ys], 1)

def draw_rope(img, pts, phase, col=(40, 40, 40), th=7):
    cv2.polylines(img, [pts.astype(np.int32)], False, col, th, cv2.LINE_AA)
    # moving twist marks so you can SEE the rope run
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    for s in np.arange(phase % 40, cum[-1], 40):
        i = np.searchsorted(cum, s) - 1; i = max(0, min(i, len(seg) - 1)); a = (s - cum[i]) / max(seg[i], 1e-6)
        x, y = pts[i] + (pts[i + 1] - pts[i]) * a
        cv2.line(img, (int(x - 6), int(y - 5)), (int(x + 6), int(y + 5)), (200, 200, 200), 3, cv2.LINE_AA)

def at(pts, frac):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)]); s = frac * cum[-1]
    i = max(0, min(np.searchsorted(cum, s) - 1, len(seg) - 1)); a = (s - cum[i]) / max(seg[i], 1e-6)
    return pts[i] + (pts[i + 1] - pts[i]) * a

def cabin(img, gx, gy, s=1.0, sway=0.0, col=(40, 60, 220), door=0.0, jaw=1.0, people=0):
    """gondola hanging from grip point (gx, gy). jaw 1 = closed on rope, 0 = open."""
    hl = int(150 * s); ang = sway
    bx, by = int(gx + hl * math.sin(ang)), int(gy + hl * math.cos(ang))
    # grip head
    cv2.rectangle(img, (int(gx - 34 * s), int(gy - 30 * s)), (int(gx + 34 * s), int(gy - 8 * s)), (70, 70, 80), -1)
    o = (1 - jaw) * 22 * s
    for sg in (-1, 1):
        cv2.line(img, (int(gx + sg * 18 * s), int(gy - 10 * s)), (int(gx + sg * (14 * s + o)), int(gy + 14 * s - o * 0.4)), (30, 30, 30), max(3, int(8 * s)), cv2.LINE_AA)
    cv2.line(img, (int(gx), int(gy - 8 * s)), (bx, by), (90, 90, 100), max(3, int(10 * s)), cv2.LINE_AA)
    # cabin body
    cw, ch = int(170 * s), int(160 * s)
    x0, y0 = bx - cw // 2, by
    cv2.rectangle(img, (x0, y0), (x0 + cw, y0 + ch), col, -1)
    cv2.rectangle(img, (x0 - int(6 * s), y0 - int(10 * s)), (x0 + cw + int(6 * s), y0 + int(6 * s)), (230, 230, 235), -1)
    cv2.rectangle(img, (x0 + int(14 * s), y0 + int(22 * s)), (x0 + cw - int(14 * s), y0 + int(90 * s)), (230, 200, 150), -1)
    cv2.line(img, (bx, y0 + int(22 * s)), (bx, y0 + int(90 * s)), col, max(2, int(5 * s)))
    for p in range(people):
        px = x0 + int((30 + p * 34) * s)
        cv2.circle(img, (px, y0 + int(52 * s)), int(11 * s), (60, 90, 140), -1, cv2.LINE_AA)
    if door > 0:
        dw = int(cw * 0.5 * door)
        cv2.rectangle(img, (bx - dw // 2, y0 + int(20 * s)), (bx + dw // 2, y0 + ch - int(4 * s)), (30, 30, 30), -1)
    cv2.rectangle(img, (x0, y0 + ch - int(18 * s)), (x0 + cw, y0 + ch), (20, 160, 255), -1)

# --------------------------------------------------------------------------------------------- c1: hook
def c1(dur=10.0):
    p = writer('c1'); n = int(dur * FPS)
    for f in range(n):
        t = f / FPS; img = np.zeros((H, W, 3), np.uint8); sky(img)
        city(img, 1450, off=t * 20)
        T1 = (120, 640); T2 = (930, 560)
        tower(img, 120, 1460, *T1); tower(img, 930, 1400, *T2)
        up = rope_path((-200, 700), (W + 200, 590), 90); dn = rope_path((-200, 650), (W + 200, 540), 90)
        draw_rope(img, dn, -t * 330, col=(55, 55, 60), th=6)
        for k in range(3):   # far line, cabins going left, smaller
            fr = ((0.95 - t * 0.11 - k * 0.36) % 1.08) - 0.04
            if 0 <= fr <= 1:
                gx, gy = at(dn, fr); cabin(img, gx, gy, 0.55, sway=0.03 * math.sin(t * 2 + k), col=(40, 170, 240))
        draw_rope(img, up, t * 330)
        for k in range(3):
            fr = ((t * 0.12 + k * 0.38) % 1.12) - 0.06
            if 0 <= fr <= 1:
                gx, gy = at(up, fr); cabin(img, gx, gy, 1.0, sway=-0.05 + 0.03 * math.sin(t * 2.3 + k), col=(40, 60, 220))
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

# --------------------------------------------------------------------------------------------- c2: the loop (rope never stops)
def c2(dur=8.0):
    p = writer('c2'); n = int(dur * FPS)
    L, R, yT, yB, r = 220, 860, 780, 1020, 120
    straight = R - L; loop = 2 * straight + 2 * math.pi * r
    def pos(s):
        s %= loop
        if s < straight: return L + s, yT
        s -= straight
        if s < math.pi * r: a = -math.pi / 2 + s / r; return R + r * math.cos(a), (yT + yB) / 2 + r * math.sin(a)
        s -= math.pi * r
        if s < straight: return R - s, yB
        s -= straight; a = math.pi / 2 + s / r; return L + r * math.cos(a), (yT + yB) / 2 + r * math.sin(a)
    def in_station(s):
        x, y = pos(s); return x < L - 40 or x > R + 40
    N = 7; cab = [k * loop / N for k in range(N)]
    for f in range(n):
        t = f / FPS; img = np.full((H, W, 3), (60, 35, 25), np.uint8)
        for gx in range(0, W, 60): cv2.line(img, (gx, 0), (gx, H), (75, 48, 35), 1)
        for gy in range(0, H, 60): cv2.line(img, (0, gy), (W, gy), (75, 48, 35), 1)
        for cx, lab in ((L, 'स्टेशन'), (R, 'स्टेशन')):
            cv2.rectangle(img, (cx - r - 40, yT - 120), (cx + r + 40, yB + 120), (120, 90, 60), 4)
        # bull wheels
        for cx in (L, R):
            cy = (yT + yB) // 2
            cv2.circle(img, (cx, cy), r, (200, 200, 210), 6, cv2.LINE_AA)
            for k in range(6):
                a = k * math.pi / 3 + t * 3.2 * 330 / 40 / 6
                cv2.line(img, (cx, cy), (int(cx + r * math.cos(a)), int(cy + r * math.sin(a))), (150, 150, 160), 4, cv2.LINE_AA)
        # rope dashes moving
        ph = (t * 330) % 40
        for s in np.arange(ph, loop, 40):
            x, y = pos(s); cv2.circle(img, (int(x), int(y)), 5, (0, 214, 255), -1, cv2.LINE_AA)
        # cabins (fast on the line, slow in stations)
        for i in range(N):
            v = 150 if in_station(cab[i]) else 330
            cab[i] += v / FPS
            x, y = pos(cab[i])
            col = (40, 60, 220) if not in_station(cab[i]) else (60, 200, 80)
            cv2.rectangle(img, (int(x - 26), int(y + 10)), (int(x + 26), int(y + 52)), col, -1)
            cv2.line(img, (int(x), int(y)), (int(x), int(y + 10)), (220, 220, 220), 3)
        # arrows show direction
        for (x0, y0, dx) in ((480, yT - 40, 1), (600, yB + 90, -1)):
            cv2.arrowedLine(img, (x0, y0), (x0 + dx * 120, y0), (255, 255, 255), 6, cv2.LINE_AA, tipLength=0.35)
        label(img, '6 m/s', (W // 2, yT - 110), 70, col=(0, 214, 255), bg=(20, 20, 20))
        label(img, 'स्टेशन', (L, yB + 190), 52); label(img, 'स्टेशन', (R, yB + 190), 52)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

# --------------------------------------------------------------------------------------------- station close-up
RY = 720        # haul rope height
RAIL_Y = 660    # station rail (cabins roll on it with tyres when detached)
RAIL_X0 = 330

def station_bg(img, t, rope_phase, tyres_spin=0.0):
    img[:] = (70, 60, 55)
    cv2.rectangle(img, (0, 0), (W, 420), (90, 75, 65), -1)
    for x in range(0, W, 180): cv2.line(img, (x, 420), (x + 80, 0), (100, 85, 75), 10)
    cv2.rectangle(img, (0, 1310), (W, H), (95, 95, 100), -1)              # platform
    cv2.rectangle(img, (0, 1310), (W, 1332), (0, 214, 255), -1)          # yellow platform edge
    # station rail + tyre row
    cv2.rectangle(img, (RAIL_X0, RAIL_Y - 14), (W, RAIL_Y), (170, 170, 180), -1)
    cv2.line(img, (RAIL_X0 - 60, RAIL_Y + 18), (RAIL_X0, RAIL_Y), (170, 170, 180), 12, cv2.LINE_AA)
    for k, x in enumerate(range(RAIL_X0 + 40, W, 110)):
        cy = RAIL_Y - 60
        cv2.circle(img, (x, cy), 34, (30, 30, 30), -1, cv2.LINE_AA); cv2.circle(img, (x, cy), 12, (150, 150, 150), -1, cv2.LINE_AA)
        a = tyres_spin * (1.6 if x < 640 else 0.6)
        cv2.line(img, (int(x + 28 * math.cos(a)), int(cy + 28 * math.sin(a))), (int(x - 28 * math.cos(a)), int(cy - 28 * math.sin(a))), (90, 90, 90), 5)
    # haul rope keeps running
    pts = np.array([[-50, RY], [W + 50, RY + 40]], float); pts = rope_path(pts[0], pts[1], 0)
    draw_rope(img, pts, rope_phase, th=10)

def speed_box(img, v):
    col = (0, 214, 255) if v > 2 else (80, 220, 80)
    label(img, 'केबिन की स्पीड: %.1f m/s' % v, (W // 2, 495), 58, col=col, bg=(20, 20, 20))

def rope_y(x): return RY + 40 * (x + 50) / (W + 100)

def c3(dur=8.0):
    """cabin arrives at line speed, grip opens at the rail, tyres slow it down; rope keeps going."""
    p = writer('c3'); n = int(dur * FPS)
    x = -150.0; v = 6.0; spin = 0.0
    for f in range(n):
        t = f / FPS
        jaw = 1.0 if x < RAIL_X0 + 20 else max(0.0, 1 - (x - RAIL_X0 - 20) / 60)
        if jaw < 1: v = max(0.5, v - 7.5 / FPS)
        x += v * 60 / FPS if v > 0.5 else 0.5 * 60 / FPS
        spin += 0.25
        img = np.zeros((H, W, 3), np.uint8); station_bg(img, t, t * 360, spin)
        gy = rope_y(x) if jaw >= 1 else min(rope_y(x), RAIL_Y + 10) - (1 - jaw) * 20
        cabin(img, x, gy, 1.75, sway=(-0.06 if jaw >= 1 else 0.05 * math.sin(t * 3) * jaw), col=(40, 60, 220), jaw=jaw)
        if 0.05 < jaw < 1 or (jaw == 0 and t < 6.5):
            label(img, 'पकड़ खुली!', (int(min(max(x, 220), W - 220)), 1262), 48, col=(255, 255, 255), bg=(40, 40, 220))
        speed_box(img, v)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

def c4(dur=11.0):
    """slow cabin, people step in, grip closes on the running rope, cabin speeds out; next one comes in."""
    p = writer('c4'); n = int(dur * FPS)
    x = 560.0; v = 0.5; spin = 0.0; GRAB = 680
    for f in range(n):
        t = f / FPS
        door = ease(t / 0.6) if t < 2.6 else 1 - ease((t - 2.6) / 0.6)
        people = min(4, int(t / 0.55)) if t > 0.6 else 0
        if x < GRAB or t < 3.6: x += 0.5 * 60 / FPS; jaw = 0.0
        else:
            jaw = min(1.0, (x - GRAB) / 50 + 0.2)
            v = min(6.0, v + 6.0 / FPS); x += v * 60 / FPS
        if x > W + 250: x = W + 250
        spin += 0.25
        img = np.zeros((H, W, 3), np.uint8); station_bg(img, t, t * 360, spin)
        gy = (RAIL_Y + 10) if jaw < 1 else rope_y(x)
        if 0 < jaw < 1: gy = RAIL_Y + 10 + (rope_y(x) - RAIL_Y - 10) * jaw
        cabin(img, x, gy, 1.75, sway=-0.06 * jaw, col=(40, 60, 220), door=door, jaw=jaw, people=people)
        # little people walking in from the platform
        for k in range(4 - people):
            px = int(x - 260 - k * 70 + (t * 40) % 20); cv2.circle(img, (px, 1250), 18, (60, 90, 140), -1, cv2.LINE_AA)
            cv2.line(img, (px, 1268), (px, 1310), (60, 90, 140), 12)
        if 0.2 < jaw < 1 or (jaw >= 1 and x < W - 100):
            label(img, 'फिर पकड़ी रस्सी!', (int(min(max(x, 240), W - 240)), 1262), 48, col=(255, 255, 255), bg=(40, 160, 40))
        speed_box(img, v if jaw > 0 else 0.5)
        # next cabin appears at the far left late in the clip (loop)
        if t > 8.0:
            nx = -200 + (t - 8.0) * 360
            cabin(img, nx, rope_y(nx), 1.75, sway=-0.06, col=(40, 170, 240))
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

if __name__ == '__main__':
    import sys
    which = sys.argv[1:] or ['c1', 'c2', 'c3', 'c4']
    for w in which: globals()[w](); print('ok', w)
