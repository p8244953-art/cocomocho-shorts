"""Original Eng Fact animations for 2026-12-29-s3 (ship draft marks). Illustrations, not footage.
c1 (10 s): close-up of a ship's bow with metric draft marks (numerals 10 cm high, 10 cm apart, "7M", 2, 4, 6, 8, "8M" ...),
    sea waves lapping at the marks, slow camera push-in; a yellow line flashes at the waterline from 5.5 s.
c2 (9 s): side view of a bulk carrier at a quay; a grab crane drops cargo into the hold three times, the ship settles lower,
    and the water climbs up the draft marks at the bow (big inset ladder on the right).
c3 (8 s): whole ship sailing slowly in side view; the three draft-mark ladders (aft, midships, forward) light up one by one,
    then a mirrored small ship below shows the other side's three marks: 6 readings in all."""
import os, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'clips'); os.makedirs(OUT, exist_ok=True)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
HULL = (48, 42, 38); HULL2 = (62, 55, 50); RED = (38, 38, 150); WHITE = (245, 245, 245); YEL = (0, 214, 255)
FONT = cv2.FONT_HERSHEY_DUPLEX

def writer(name):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                             '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def lerp(a, b, u): return a + (b - a) * u
def grad(top, bottom, y0=0, y1=H, h=H, w=W):
    yy = np.arange(h, dtype=np.float32)[:, None, None]
    k = np.clip((yy - y0) / max(1, (y1 - y0)), 0, 1)
    return np.broadcast_to(np.array(top, np.float32) * (1 - k) + np.array(bottom, np.float32) * k, (h, w, 3)).copy()

def numeral(img, text, x, ybottom, hpx, color=WHITE, thick=None):
    """Draw text whose BOTTOM edge sits at ybottom and whose height is hpx."""
    base = cv2.getTextSize('8', FONT, 1.0, 2)[0][1]
    sc = hpx / base; th = thick or max(2, int(hpx / 7))
    cv2.putText(img, text, (int(x), int(ybottom)), FONT, sc, color, th, cv2.LINE_AA)

def ladder(img, x, y_of_dm, d0, d1, dm_px, color=WHITE):
    """Metric draft marks: numeral every 20 cm, each 10 cm high; whole metres as 'nM'."""
    for d in range(d0, d1 + 1):
        if d % 2: continue
        yb = y_of_dm(d)
        txt = '%dM' % (d // 10) if d % 10 == 0 else str(d % 10)
        numeral(img, txt, x, yb, dm_px, color)

def water(img, y, t, amp=10, col_top=(150, 110, 45), col_bot=(80, 50, 20), x0=0, x1=W, phase=0.0):
    xs = np.arange(x0, x1)
    surf = y + amp * np.sin(xs / 55.0 + t * 2.2 + phase) + amp * 0.5 * np.sin(xs / 23.0 - t * 3.1)
    hgt = img.shape[0]
    mask = (np.arange(hgt)[:, None] >= surf[None, :])
    sea = grad(col_top, col_bot, y, hgt, hgt, x1 - x0).astype(np.uint8)
    sub = img[:, x0:x1]
    sub[mask] = (0.22 * sub[mask] + 0.78 * sea[mask]).astype(np.uint8)
    # foam line
    for i in range(0, len(xs) - 1, 2):
        cv2.line(img, (int(xs[i]), int(surf[i])), (int(xs[i]) + 2, int(surf[i + 1])), (230, 220, 210), 3, cv2.LINE_AA)
    return surf

# ------------------------------------------------------------------ c1: bow close-up
def c1():
    w = writer('c1'); n = 10 * FPS
    DM = 105                     # px per decimetre in the world image
    WH = 3400
    for f in range(n):
        t = f / FPS
        img = grad((215, 175, 120), (245, 225, 200), 0, 900, WH, W).astype(np.uint8)
        # bow shape: stem leans; hull to the left of the stem line
        def stem_x(y): return 760 + (y - 400) * 0.10
        poly = np.array([(-10, -10), (stem_x(-10), -10), (stem_x(WH), WH), (-10, WH)], np.int32)
        cv2.fillPoly(img, [poly], HULL, cv2.LINE_AA)
        # plate seams and red antifouling below 6.2 m
        ref = 2900                                   # y of 6.0 m
        def y_of_dm(d): return ref - (d - 60) * DM
        red_top = y_of_dm(62)
        poly2 = np.array([(-10, red_top), (stem_x(red_top), red_top), (stem_x(WH), WH), (-10, WH)], np.int32)
        cv2.fillPoly(img, [poly2], RED, cv2.LINE_AA)
        for yy in range(380, WH, 330): cv2.line(img, (0, yy), (int(stem_x(yy)), yy), HULL2, 3)
        for xx in (120, 420): cv2.line(img, (xx, 300), (xx, WH), HULL2, 3)
        # draft ladder near the stem
        for d in range(60, 96):
            if d % 2: continue
            yb = y_of_dm(d); x = stem_x(yb) - 300
            txt = '%dM' % (d // 10) if d % 10 == 0 else str(d % 10)
            numeral(img, txt, x, yb, DM)
        # water at ~7.45 m, slow swell
        wl = y_of_dm(74.5) + 14 * math.sin(t * 1.1)
        surf = water(img, wl, t, amp=9)
        if t > 5.5:
            a = min(1, (t - 5.5) / 0.4) * (0.6 + 0.4 * math.sin(t * 8))
            ov = img.copy()
            x0, x1 = int(stem_x(wl) - 340), int(stem_x(wl) - 60)
            cv2.line(ov, (x0, int(y_of_dm(74))), (x1, int(y_of_dm(74))), YEL, 10, cv2.LINE_AA)
            img = cv2.addWeighted(ov, a, img, 1 - a, 0)
        # camera: crop around the waterline, slow push in
        z = lerp(1.0, 1.22, ease(t / 10))
        ch, cw = int(H / z), int(W / z)
        cyc = int(y_of_dm(74.5)) - int(ch * 0.58)
        cx0 = int((W - cw) * 0.7)
        crop = img[max(0, cyc):max(0, cyc) + ch, cx0:cx0 + cw]
        frame = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
        w.stdin.write(frame.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ c2: loading at the quay
def c2():
    w = writer('c2'); n = 9 * FPS
    DM = 46
    drops = (0.6, 3.1, 5.6)
    for f in range(n):
        t = f / FPS
        img = grad((200, 160, 110), (240, 220, 195), 0, 1000).astype(np.uint8)
        # how much cargo has landed -> sink (decimetres)
        landed = sum(ease((t - d - 1.3) / 0.8) for d in drops)
        sink = 6.0 * landed                     # 0 .. 18 dm (1.8 m)
        base_wl = 1180
        sk = sink * DM * 0.12                  # hull drop on screen (side view is smaller scale)
        # quay + crane (left)
        cv2.rectangle(img, (0, 1060), (190, H), (150, 155, 160), -1)
        cv2.rectangle(img, (60, 360), (100, 1060), (40, 140, 230), -1)
        cv2.rectangle(img, (40, 330), (640, 370), (40, 140, 230), -1)
        for x in range(60, 640, 40): cv2.line(img, (x, 330), (x + 40, 370), (30, 110, 190), 4)
        # ship hull (right of quay)
        top = 900 + sk
        hull = np.array([(210, top), (W + 10, top - 40), (W + 10, 1700 + sk), (330, 1700 + sk), (230, 1300 + sk)], np.int32)
        cv2.fillPoly(img, [hull.astype(np.int32)], HULL, cv2.LINE_AA)
        redl = 1250 + sk
        cv2.fillPoly(img, [np.array([(222, redl), (W + 10, redl), (W + 10, 1700 + sk), (330, 1700 + sk), (230, 1300 + sk)], np.int32)], RED, cv2.LINE_AA)
        # hold coaming + cargo pile
        cv2.rectangle(img, (420, int(top - 70)), (860, int(top)), (60, 120, 170), -1)
        pile = int(10 + 22 * landed)
        cv2.ellipse(img, (640, int(top - 70)), (180, pile), 0, 180, 360, (60, 90, 120), -1, cv2.LINE_AA)
        # grab moves from quay to hold and drops
        for d in drops:
            u = t - d
            if -0.2 < u < 2.2:
                gx = lerp(150, 640, ease(u / 0.9)); gy = lerp(700, 760, ease(u / 0.9))
                cv2.line(img, (int(gx), 370), (int(gx), int(gy)), (30, 30, 30), 4)
                opened = u > 1.1
                col = (50, 50, 55)
                cv2.rectangle(img, (int(gx - 50), int(gy)), (int(gx + 50), int(gy + 50)), col, -1)
                if not opened:
                    cv2.ellipse(img, (int(gx), int(gy + 50)), (52, 30), 0, 0, 180, (60, 90, 120), -1)
                else:
                    k = min(1, (u - 1.1) / 0.5)
                    for j in range(14):
                        px = gx - 40 + (j * 37) % 80; py = gy + 60 + k * (top - 130 - gy) * ((j * 13 % 7 + 3) / 9)
                        cv2.circle(img, (int(px), int(py)), 9, (60, 90, 120), -1, cv2.LINE_AA)
        water(img, base_wl, t, amp=6, x0=190, x1=W)
        # inset: bow draft ladder, big, with water climbing
        ix0, iy0, iw, ih = 610, 400, 440, 480
        ins = grad((70, 62, 55), (70, 62, 55), 0, ih, ih, iw).astype(np.uint8)
        ref = 420; dm = 50
        wl_dm = 52 + sink                     # waterline in decimetres on the marks: 5.2 m -> 7.0 m
        def y_of(d): return ref - (d - wl_dm + 2.5) * dm
        for d in range(int(wl_dm) - 6, int(wl_dm) + 10):
            if d % 2: continue
            yb = y_of(d); txt = '%dM' % (d // 10) if d % 10 == 0 else str(d % 10)
            numeral(ins, txt, 150, yb, dm)
        water(ins, y_of(wl_dm), t, amp=6, x0=0, x1=iw)
        cv2.rectangle(ins, (0, 0), (iw - 1, ih - 1), YEL, 8)
        img[iy0:iy0 + ih, ix0:ix0 + iw] = ins
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

# ------------------------------------------------------------------ c3: six readings
def small_ship(img, x0, y_wl, L, t, mirror=False, lit=()):
    hgt = 160
    pts = [(x0, y_wl - hgt), (x0 + L, y_wl - hgt - 20), (x0 + L + 40, y_wl - hgt - 30), (x0 + L - 20, y_wl + 70), (x0 + 30, y_wl + 70)]
    if mirror: pts = [(2 * x0 + L - p[0], p[1]) for p in pts]
    cv2.fillPoly(img, [np.array(pts, np.int32)], HULL, cv2.LINE_AA)
    cv2.rectangle(img, (int(x0 + (L * 0.05 if not mirror else L * 0.8)), int(y_wl - hgt - 130)),
                  (int(x0 + (L * 0.2 if not mirror else L * 0.95)), int(y_wl - hgt)), (230, 230, 235), -1)
    marks = [0.07, 0.5, 0.93]
    for i, m in enumerate(marks):
        xm = x0 + L * (m if not mirror else 1 - m)
        for k in range(5):
            numeral(img, str((k * 2) % 10 if k else 6), xm - 12, y_wl + 40 - k * 34, 24)
        if i in lit:
            cv2.circle(img, (int(xm), int(y_wl - 30)), 80, YEL, 8, cv2.LINE_AA)

def c3():
    w = writer('c3'); n = 8 * FPS
    for f in range(n):
        t = f / FPS
        img = grad((210, 170, 120), (245, 228, 205), 0, 900).astype(np.uint8)
        dx = -30 * t
        lit_a = tuple(i for i in range(3) if t > 0.6 + i * 0.7)
        lit_b = tuple(i for i in range(3) if t > 3.4 + i * 0.6)
        yA = 900; yB = 1500
        small_ship(img, 120 + dx, yA, 820, t, False, lit_a)
        water(img, yA, t, amp=7, x0=0, x1=W)
        # mirrored other side (lower band)
        band = img[1050:]
        band[:] = grad((210, 170, 120), (245, 228, 205), 0, 400, H - 1050, W).astype(np.uint8)
        if t > 2.9:
            small_ship(img, 160 - dx, yB, 820, t, True, lit_b)
            water(img, yB, t, amp=7, x0=0, x1=W, phase=1.3)
        cv2.line(img, (0, 1050), (W, 1050), (255, 255, 255), 6)
        # counter dots top
        cnt = len(lit_a) + len(lit_b)
        for i in range(6):
            c = (60 + i * 120 + 210, 380)
            cv2.circle(img, (int(c[0]), c[1]), 34, YEL if i < cnt else (180, 180, 180), -1 if i < cnt else 5, cv2.LINE_AA)
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()

if __name__ == '__main__':
    import sys
    todo = sys.argv[1:] or ['c1', 'c2', 'c3']
    for c in todo: globals()[c]()
    for c in todo:
        cap = cv2.VideoCapture(os.path.join(OUT, c + '.mp4'))
        for tt in (0.3, 3.0, 6.0, 8.5):
            cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000); ok, fr = cap.read()
            if ok: cv2.imwrite(os.path.join(OUT, '%s_%.1f.jpg' % (c, tt)), cv2.resize(fr, (270, 480)))
