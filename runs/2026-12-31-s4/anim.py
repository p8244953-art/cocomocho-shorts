"""Original Eng Fact animations for 2026-12-31-s4 (why hill roads have stone-filled wire cages: gabion walls).
Illustrations, not footage. Commons API answered 429 for the whole evening.
a1 (12 s): hill road, a stepped gabion wall holds the slope, a car and a truck drive past, slow push-in.
a2 (8 s): one gabion box: an empty hexagonal steel-mesh cage fills up with stones, the lid closes.
a3 (9 s): cross-section in rain: water from the hill soil runs THROUGH the gaps between the stones and out to the drain.
a4 (12 s): ground sinks under a concrete wall (it cracks, red X) and under a gabion wall (it bends, stays whole, green tick)."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
# BGR
WHITE = (240, 240, 240); BLACK = (25, 25, 25); YEL = (0, 205, 255); GREEN = (60, 190, 60); RED = (40, 40, 225)
MESH = (205, 205, 200); MESH_D = (120, 120, 118); ROAD = (70, 70, 74); SOIL = (50, 85, 125); GRASS = (60, 140, 70)
WATER = (230, 160, 40)

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def grad(top, bottom, h, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.ascontiguousarray(np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).astype(np.uint8))

def make_stones(w, h, seed, r0=None):
    """List of (x, y, poly, colour) stones packed in a w x h box (local coords), bottom rows first."""
    rng = np.random.default_rng(seed); r0 = r0 or max(14, int(min(w, h) / 6))
    out = []; y = h - r0 * 0.8
    while y > r0 * 0.6:
        x = r0 * (0.6 + rng.random() * 0.5)
        while x < w - r0 * 0.7:
            r = r0 * (0.75 + rng.random() * 0.45); n = rng.integers(6, 9)
            ang = np.sort(rng.random(n) * 2 * np.pi)
            pts = np.stack([np.cos(ang) * r * (0.8 + rng.random(n) * 0.3), np.sin(ang) * r * (0.75 + rng.random(n) * 0.3)], 1)
            g = int(rng.integers(105, 175)); tint = int(rng.integers(-12, 12))
            out.append((x, y, pts, (g + tint, g, g - tint // 2)))
            x += r0 * (1.55 + rng.random() * 0.35)
        y -= r0 * (1.35 + rng.random() * 0.25)
    return out

def hexmesh(img, x0, y0, w, h, cell, col=MESH, th=3, warp=None):
    """Double-twisted hexagonal mesh as zig-zag columns. warp(x, y) -> (x, y) optional deform."""
    a = cell * 0.28; nseg = int(h / (cell * 0.5)) + 2
    cols = int(w / cell) + 1
    for i in range(cols + 1):
        xc = x0 + i * w / cols
        pts = []
        for j in range(nseg + 1):
            yy = y0 + min(h, j * cell * 0.5)
            off = a if (j // 1 + i) % 2 == 0 else -a
            xx = min(x0 + w, max(x0, xc + off))
            p = (xx, yy) if warp is None else warp(xx, yy)
            pts.append(p)
        cv2.polylines(img, [np.array(pts, np.int32)], False, col, th, cv2.LINE_AA)

def gabion(img, x0, y0, w, h, stones, fill=1.0, cell=None, warp=None, frame=True, lid=True):
    cell = cell or max(30, w / 7)
    cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + w), int(y0 + h)), (55, 60, 62), -1)  # dark gaps
    lim = h * (1 - fill)
    for (sx, sy, pts, c) in stones:
        if sy < lim: continue
        p = pts + [x0 + sx, y0 + sy]
        if warp is not None: p = np.array([warp(px, py) for px, py in p])
        p = p.astype(np.int32)
        cv2.fillPoly(img, [p], c, cv2.LINE_AA)
        cv2.polylines(img, [p], True, (max(0, c[0] - 45), max(0, c[1] - 45), max(0, c[2] - 45)), 2, cv2.LINE_AA)
        hl = (p[:2].mean(0) * 0.35 + p.mean(0) * 0.65).astype(int)
        cv2.circle(img, tuple(hl), max(2, int(abs(pts[:, 0]).max() * 0.18)), (min(255, c[0] + 40),) * 3, -1, cv2.LINE_AA)
    hexmesh(img, x0, y0, w, h, cell, warp=warp)
    if frame:
        box = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        if warp is not None: box = [warp(*q) for q in box]
        cv2.polylines(img, [np.array(box, np.int32)], True, MESH, 6 if lid else 4, cv2.LINE_AA)

def mountains(img, sh=0):
    cv2.fillPoly(img, [np.array([[0, 640], [180, 380], [330, 520], [520, 300], [760, 560], [900, 420], [1080, 600], [1080, 900], [0, 900]], np.int32) + [0, sh]], (150, 140, 120), cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[500, 330], [520, 300], [545, 335]], np.int32) + [0, sh]], WHITE, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[0, 760], [260, 560], [520, 700], [800, 540], [1080, 720], [1080, 1000], [0, 1000]], np.int32) + [0, sh]], (90, 120, 80), cv2.LINE_AA)

def vehicle(img, x, yb, L, col, truck=False):
    h = 0.42 * L if truck else 0.3 * L; r = 0.1 * L
    if truck:
        cv2.rectangle(img, (int(x), int(yb - h - r)), (int(x + 0.7 * L), int(yb - r)), col, -1)
        cv2.rectangle(img, (int(x + 0.72 * L), int(yb - 0.75 * h - r)), (int(x + L), int(yb - r)), (40, 140, 230), -1)
        cv2.rectangle(img, (int(x + 0.8 * L), int(yb - 0.7 * h - r)), (int(x + 0.96 * L), int(yb - 0.4 * h - r)), (180, 140, 90), -1)
    else:
        body = np.array([[x, yb - r], [x, yb - h * 0.6], [x + 0.25 * L, yb - h * 0.65], [x + 0.35 * L, yb - h], [x + 0.72 * L, yb - h],
                         [x + 0.85 * L, yb - h * 0.6], [x + L, yb - h * 0.5], [x + L, yb - r]], np.int32)
        cv2.fillPoly(img, [body], col, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([[x + 0.38 * L, yb - h * 0.92], [x + 0.7 * L, yb - h * 0.92], [x + 0.8 * L, yb - h * 0.63], [x + 0.3 * L, yb - h * 0.63]], np.int32)], (140, 100, 60), cv2.LINE_AA)
    for wx in (x + 0.2 * L, x + 0.82 * L):
        cv2.circle(img, (int(wx), int(yb - r)), int(r), BLACK, -1, cv2.LINE_AA)
        cv2.circle(img, (int(wx), int(yb - r)), int(r * 0.45), (170, 170, 170), -1, cv2.LINE_AA)

def zoom(img, z, cx=0.5, cy=0.5):
    if z <= 1.001: return img
    w, h = int(W / z), int(H / z); x = int((W - w) * cx); y = int((H - h) * cy)
    return cv2.resize(img[y:y + h, x:x + w], (W, H), interpolation=cv2.INTER_LINEAR)

def tick(img, c, r, a):
    r = int(r * a)
    if r < 6: return
    cv2.circle(img, c, r, GREEN, -1, cv2.LINE_AA)
    s = r / 70
    cv2.polylines(img, [np.array([[c[0] - 32 * s, c[1]], [c[0] - 8 * s, c[1] + 26 * s], [c[0] + 36 * s, c[1] - 26 * s]], np.int32)], False, WHITE, max(4, int(12 * s)), cv2.LINE_AA)
def cross(img, c, r, a):
    r = int(r * a)
    if r < 6: return
    cv2.circle(img, c, r, RED, -1, cv2.LINE_AA); d = int(r * 0.45)
    cv2.line(img, (c[0] - d, c[1] - d), (c[0] + d, c[1] + d), WHITE, max(4, r // 6), cv2.LINE_AA)
    cv2.line(img, (c[0] + d, c[1] - d), (c[0] - d, c[1] + d), WHITE, max(4, r // 6), cv2.LINE_AA)

# ------------------------------------------------------------------ a1: hill road with stepped gabion wall
def a1():
    w = writer('a1'); T = 12
    base = grad((235, 200, 150), (225, 215, 200), H)
    mountains(base)
    # hill slope above the wall
    cv2.fillPoly(base, [np.array([[0, 820], [1080, 700], [1080, 1010], [0, 1010]], np.int32)], SOIL, cv2.LINE_AA)
    for k in range(70):
        rng = np.random.default_rng(k); x = int(rng.random() * W); y = int(760 + rng.random() * 230)
        if y > 820 - x * 0.11: cv2.circle(base, (x, y), int(8 + rng.random() * 18), (40 + k % 30, 120 + k % 40, 60), -1, cv2.LINE_AA)
    tiers = [(1010, 140, 0), (1150, 150, 0), (1300, 160, 0)]
    bw = 270
    for ti, (yt, hh, _) in enumerate(tiers):
        inset = (2 - ti) * 40
        cv2.rectangle(base, (0, yt - 14), (W, yt), (80, 80, 82), -1)  # step top shadow
        for b in range(5):
            x0 = -60 + inset + b * bw
            gabion(base, x0, yt, bw - 6, hh, make_stones(bw - 6, hh, 100 + ti * 10 + b, 22), cell=48)
    yroad = 1460
    cv2.rectangle(base, (0, yroad), (W, 1760), ROAD, -1)
    cv2.rectangle(base, (0, 1760), (W, H), (60, 120, 70), -1)
    cv2.rectangle(base, (0, 1756), (W, 1772), (200, 200, 200), -1)
    for i in range(T * FPS):
        t = i / FPS; img = base.copy()
        for k in range(8):
            x = int((k * 170 - t * 260) % 1360) - 140
            cv2.rectangle(img, (x, 1600), (x + 90, 1614), WHITE, -1)
        vehicle(img, (t * 330) % 1700 - 400, 1700, 300, (40, 40, 200))
        vehicle(img, 1300 - (t * 250 + 500) % 1900, 1560, 380, (60, 90, 150), truck=True)
        img = zoom(img, 1.0 + 0.12 * ease(t / T), 0.45, 0.55)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ a2: one box fills with stones, lid closes
def a2():
    w = writer('a2'); T = 8
    base = grad((70, 55, 40), (40, 35, 30), H)
    cv2.rectangle(base, (0, 1450), (W, H), (60, 85, 105), -1)
    bx, by, bw, bh = 90, 760, 900, 560
    stones = make_stones(bw, bh, 7, 46)
    n = len(stones)
    for i in range(T * FPS):
        t = i / FPS; img = base.copy()
        # back/top parallelogram (depth)
        dx, dy = 120, -110
        cv2.polylines(img, [np.array([[bx, by], [bx + dx, by + dy], [bx + bw + dx, by + dy], [bx + bw, by]], np.int32)], True, MESH_D, 4, cv2.LINE_AA)
        cv2.line(img, (bx + bw, by + bh), (bx + bw + dx, by + bh + dy), MESH_D, 4, cv2.LINE_AA)
        cv2.line(img, (bx + bw + dx, by + dy), (bx + bw + dx, by + bh + dy), MESH_D, 4, cv2.LINE_AA)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (45, 42, 38), -1)
        k = ease((t - 0.3) / 4.6) * n
        for si, (sx, sy, pts, c) in enumerate(stones):
            if si > k: break
            drop = max(0.0, min(1.0, k - si))
            yy = by + sy - (1 - ease(drop)) * 700
            p = (pts + [bx + sx, yy]).astype(np.int32)
            cv2.fillPoly(img, [p], c, cv2.LINE_AA)
            cv2.polylines(img, [p], True, (c[0] - 45, c[1] - 45, c[2] - 45), 3, cv2.LINE_AA)
        hexmesh(img, bx, by, bw, bh, 110, th=5)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), MESH, 8, cv2.LINE_AA)
        # lid swings down from 5.4 s
        u = ease((t - 5.4) / 1.0)
        if t > 5.4:
            ly = by + dy * (1 - u); lx = dx * (1 - u)
            lid = np.array([[bx, by], [bx + bw, by], [bx + bw + lx, ly + (1 - u) * -300], [bx + lx, ly + (1 - u) * -300]], np.int32)
            cv2.polylines(img, [lid], True, MESH, 7, cv2.LINE_AA)
            if u > 0.98:
                for q in range(9):
                    x = bx + 50 + q * (bw - 100) / 8
                    cv2.circle(img, (int(x), by), 10, YEL, -1, cv2.LINE_AA)  # lacing wire ties
        if t > 6.6: tick(img, (900, 560), 75, ease((t - 6.6) / 0.4))
        img = zoom(img, 1.0 + 0.06 * ease(t / T), 0.5, 0.5)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ a3: cross-section, rain water passes through
def a3():
    w = writer('a3'); T = 9
    base = grad((150, 130, 110), (120, 115, 105), H)
    # hill soil on the left, stepped gabion section, road on the right
    cv2.fillPoly(base, [np.array([[0, 520], [380, 560], [380, 1500], [0, 1500]], np.int32)], SOIL, cv2.LINE_AA)
    for k in range(60):
        rng = np.random.default_rng(k + 400); cv2.circle(base, (int(rng.random() * 370), int(580 + rng.random() * 900)), int(4 + rng.random() * 7), (40, 70, 105), -1)
    cols = [(380, 600, 200, 300), (380, 900, 330, 300), (380, 1200, 460, 300)]
    sts = [make_stones(c[2], c[3], 50 + j, 34) for j, c in enumerate(cols)]
    cv2.rectangle(base, (0, 1500), (W, H), (80, 95, 110), -1)
    cv2.rectangle(base, (840, 1440), (W, 1500), ROAD, -1)
    cv2.rectangle(base, (840, 1440), (880, 1500), (90, 70, 50), -1)  # drain
    for j, (x0, y0, bw, bh) in enumerate(cols):
        gabion(base, x0, y0, bw, bh, sts[j], cell=60)
    rng = np.random.default_rng(3); drops = [(rng.random() * W, rng.random() * H) for _ in range(220)]
    # water paths: from soil, zig-zag through the gaps, out of the front face, down to the drain
    paths = []
    for p in range(14):
        y = 650 + p * 60; x_out = 380 + (200 if y < 900 else 330 if y < 1200 else 460)
        pts = [(330, y)]
        x = 380; yy = y
        while x < x_out:
            x += 45; yy += 18 + (p * 7 + x) % 23
            pts.append((x, yy))
        pts += [(x_out + 40, yy + 30), (min(860, x_out + 120), 1440)]
        paths.append(np.array(pts, np.float32))
    for i in range(T * FPS):
        t = i / FPS; img = base.copy()
        k = min(1, max(0, (t - 0.3) / 0.8))
        for (dx, dy) in drops[: int(220 * k)]:
            y = (dy + t * 1800) % H
            if y < 560: cv2.line(img, (int(dx), int(y)), (int(dx - 6), int(y + 40)), (235, 215, 195), 3, cv2.LINE_AA)
        if t > 1.2:
            for pi, P in enumerate(paths):
                seg = np.linalg.norm(np.diff(P, axis=0), axis=1); L = seg.sum(); cum = np.concatenate([[0], np.cumsum(seg)])
                for m in range(5):
                    s = ((t - 1.2) * 260 + m * L / 5 + pi * 37) % L
                    j = min(len(seg) - 1, int(np.searchsorted(cum, s) - 1)); f = (s - cum[j]) / max(1e-6, seg[j])
                    q = P[j] * (1 - f) + P[j + 1] * f
                    cv2.circle(img, (int(q[0]), int(q[1])), 11, WATER, -1, cv2.LINE_AA)
                    cv2.circle(img, (int(q[0]) - 3, int(q[1]) - 3), 4, (255, 230, 200), -1, cv2.LINE_AA)
        if t > 5.6: tick(img, (900, 700), 80, ease((t - 5.6) / 0.4))
        img = zoom(img, 1.0 + 0.05 * ease(t / T), 0.4, 0.55)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ a4: settlement: concrete cracks, gabion bends
def a4():
    w = writer('a4'); T = 12
    base = grad((235, 205, 160), (220, 210, 195), H)
    mountains(base, 100)
    st = [make_stones(400, 230, 80 + j, 30) for j in range(3)]
    for i in range(T * FPS):
        t = i / FPS; img = base.copy()
        s = ease((t - 1.2) / 2.2) * 120  # settlement under the right half of each wall
        def ground(x, cx):
            return 1500 + s * ease((x - cx + 60) / 260)
        # ground
        pts = [(0, H)] + [(x, ground(x, 300) if x < 540 else ground(x, 840)) for x in range(0, W + 1, 20)] + [(W, H)]
        cv2.fillPoly(img, [np.array(pts, np.int32)], (60, 100, 130), cv2.LINE_AA)
        # LEFT: concrete wall 80..500 (cracks and tilts)
        cx = 290; yb = 1500
        if s < 40:
            cv2.rectangle(img, (90, 800), (490, int(yb + s * 0.2)), (170, 170, 165), -1)
        else:
            cv2.rectangle(img, (90, 800), (285, yb), (170, 170, 165), -1)
            ang = -math.degrees(math.atan2(s, 260)) * 0.6
            M = cv2.getRotationMatrix2D((295, yb), ang, 1.0)
            pr = cv2.transform(np.array([[[295, 800], [490, 800], [490, yb], [295, yb]]], np.float32), M)[0]
            pr[:, 1] += s * 0.55
            cv2.fillPoly(img, [pr.astype(np.int32)], (170, 170, 165), cv2.LINE_AA)
            crack = np.array([[290, 800], [270, 950], [305, 1080], [280, 1220], [300, 1360], [288, yb]], np.int32)
            cv2.polylines(img, [crack], False, (40, 40, 40), 9, cv2.LINE_AA)
        for yy in range(860, 1500, 130): cv2.line(img, (90, yy), (285, yy), (150, 150, 145), 3)
        # RIGHT: gabion stack 600..1000 follows the ground
        def warp(x, y):
            dyy = s * ease((x - 840 + 60) / 260)
            return (x, y + dyy * (0.55 + 0.45 * (y - 800) / 700))
        for j in range(3):
            gabion(img, 600, 800 + j * 235, 400, 230, st[j], cell=58, warp=warp)
        if t > 4.0:
            a = ease((t - 4.0) / 0.4)
            cross(img, (290, 660), 80, a); tick(img, (800, 660), 80, a)
        img = zoom(img, 1.0 + 0.05 * ease(t / T), 0.5, 0.5)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['a1', 'a2', 'a3', 'a4']): globals()[name]()
    print('anim ok')
