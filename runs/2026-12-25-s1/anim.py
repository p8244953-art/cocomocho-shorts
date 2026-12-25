"""Original Eng Fact animations for 2026-12-25-s1 (i-PAVe road scanning). Writes clips/c1..c4.mp4 (1080x1920, 30 fps)."""
import os, sys, math, subprocess
import numpy as np, cv2

W, H, FPS = 1080, 1920, 30
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clips')
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)

def writer(name):
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15',
                          '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '.mp4')], stdin=subprocess.PIPE)
    return p

def sky(img, top=(60, 30, 20), bot=(150, 110, 70)):
    for y in range(img.shape[0]):
        a = y / max(1, img.shape[0] - 1)
        img[y] = [int(top[i] * (1 - a) + bot[i] * a) for i in range(3)]

# layer colours (BGR): asphalt, base, subbase, soil
LAYERS = [(55, 55, 58), (95, 120, 140), (80, 140, 175), (50, 90, 125)]

def van(img, x, y, s=1.0, t=0.0):
    """side-view survey van, front facing right. (x, y) = rear-bottom on road."""
    L, Hh = int(430 * s), int(190 * s)
    body = np.array([[x, y - int(30*s)], [x, y - Hh], [x + int(300*s), y - Hh], [x + int(380*s), y - int(110*s)],
                     [x + L, y - int(95*s)], [x + L, y - int(30*s)]], np.int32)
    cv2.fillPoly(img, [body], (235, 235, 235), cv2.LINE_AA)
    cv2.rectangle(img, (x, y - int(95*s)), (x + L, y - int(75*s)), (0, 120, 255), -1)          # orange stripe
    cv2.fillPoly(img, [np.array([[x + int(310*s), y - int(175*s)], [x + int(370*s), y - int(115*s)], [x + int(310*s), y - int(115*s)]], np.int32)], (90, 60, 40), cv2.LINE_AA)
    cv2.rectangle(img, (x + int(40*s), y - int(170*s)), (x + int(290*s), y - int(120*s)), (90, 60, 40), -1)
    cv2.putText(img, 'i-PAVe', (x + int(70*s), y - int(42*s)), cv2.FONT_HERSHEY_DUPLEX, 1.3 * s, (40, 40, 40), max(2, int(3*s)), cv2.LINE_AA)
    # roof sensor pod + camera
    cv2.rectangle(img, (x + int(60*s), y - Hh - int(28*s)), (x + int(260*s), y - Hh), (60, 60, 60), -1)
    cv2.circle(img, (x + int(255*s), y - Hh - int(14*s)), int(12*s), (255, 200, 80), -1, cv2.LINE_AA)
    # rear radar box (low)
    cv2.rectangle(img, (x - int(45*s), y - int(55*s)), (x, y - int(15*s)), (40, 40, 40), -1)
    for wx in (x + int(85*s), x + int(345*s)):
        cv2.circle(img, (wx, y - int(5*s)), int(42*s), (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(img, (wx, y - int(5*s)), int(18*s), (160, 160, 160), -1, cv2.LINE_AA)
        a = -t * 12
        cv2.line(img, (int(wx + 16*s*math.cos(a)), int(y - 5*s + 16*s*math.sin(a))), (int(wx - 16*s*math.cos(a)), int(y - 5*s - 16*s*math.sin(a))), (60, 60, 60), max(2, int(4*s)))
    # headlight
    cv2.ellipse(img, (x + L, y - int(60*s)), (int(14*s), int(10*s)), 0, 0, 360, (180, 255, 255), -1, cv2.LINE_AA)

def strata(img, y0, off, crack_x=None, crack_hot=0.0):
    """road cross-section below y0, scrolling left by off."""
    ys = [y0, y0 + 90, y0 + 230, y0 + 400, H]
    for i, c in enumerate(LAYERS):
        cv2.rectangle(img, (0, ys[i]), (W, ys[i + 1]), c, -1)
    # gravel texture in base/subbase
    pts = rng.integers(0, W * 3, 900)
    for k, px in enumerate(pts):
        X = int((px - off) % (W + 200)) - 100
        Y = ys[1] + 8 + (k * 37) % (ys[3] - ys[1] - 16)
        cv2.circle(img, (X, Y), 4 + k % 5, (int(LAYERS[1 + (k % 2)][0] * 0.75), int(LAYERS[1 + (k % 2)][1] * 0.75), int(LAYERS[1 + (k % 2)][2] * 0.75)), -1)
    for yy in ys[1:4]:
        cv2.line(img, (0, yy), (W, yy), (30, 30, 30), 2)
    if crack_x is not None:
        cx = int(crack_x)
        pts = np.array([[cx, ys[0] + 120], [cx + 25, ys[0] + 160], [cx - 10, ys[0] + 200], [cx + 30, ys[0] + 250], [cx + 5, ys[0] + 300]], np.int32)
        col = (int(40 + 0 * crack_hot), int(40 + 0 * crack_hot), int(40 + 215 * crack_hot))
        cv2.polylines(img, [pts], False, col, 7 + int(5 * crack_hot), cv2.LINE_AA)
        if crack_hot > 0.05:
            ov = img.copy(); cv2.circle(ov, (cx + 10, ys[0] + 210), 120, (0, 0, 255), -1)
            cv2.addWeighted(ov, 0.25 * crack_hot, img, 1 - 0.25 * crack_hot, 0, img)
    return ys

def c1():
    """highway side view: van at speed, road scrolls, laser lines + radar pulses into layers, hidden crack lights up."""
    p = writer('c1'); n = int(11.5 * FPS); y0 = 1150
    for f in range(n):
        t = f / FPS; img = np.zeros((H, W, 3), np.uint8)
        sky(img[:y0])
        # far hills + poles scrolling slow/fast for parallax
        for k in range(8):
            hx = int((k * 260 - t * 60) % (W + 400)) - 200
            cv2.ellipse(img, (hx, y0 - 140), (260, 120), 0, 180, 360, (70, 95, 60), -1, cv2.LINE_AA)
        for k in range(6):
            px = int((k * 360 - t * 900) % (W + 360)) - 180
            cv2.line(img, (px, y0 - 520), (px, y0 - 10), (70, 70, 70), 10)
            cv2.line(img, (px - 60, y0 - 500), (px + 60, y0 - 500), (70, 70, 70), 8)
        off = t * 1400
        crack_x = (W + 900 - (t * 1400) % (W + 1800))
        ys = strata(img, y0, off, None)
        # lane dashes on top surface (thin strip)
        for k in range(10):
            dx = int((k * 240 - off) % (W + 240)) - 120
            cv2.rectangle(img, (dx, y0 - 8), (dx + 120, y0 + 4), (230, 230, 230), -1)
        vx, vy = 230, y0 - 4
        # crack under road, scrolling
        hot = max(0.0, 1 - abs(crack_x - (vx - 25)) / 260) if crack_x < vx + 200 else 0.0
        seen = 1.0 if crack_x < vx - 200 else hot
        strata_crack = crack_x
        cx = int(strata_crack)
        pts = np.array([[cx, ys[0] + 120], [cx + 25, ys[0] + 160], [cx - 10, ys[0] + 200], [cx + 30, ys[0] + 250], [cx + 5, ys[0] + 300]], np.int32)
        cv2.polylines(img, [pts], False, (40, 40, 40 + int(215 * seen)), 7 + int(6 * seen), cv2.LINE_AA)
        if seen > 0.05:
            ov = img.copy(); cv2.circle(ov, (cx + 10, ys[0] + 210), 120, (0, 0, 255), -1)
            cv2.addWeighted(ov, 0.28 * seen, img, 1 - 0.28 * seen, 0, img)
        # radar pulses from rear box down into the layers
        rx, ry = vx - 40, vy - 20
        for k in range(4):
            ph = ((t * 1.6 + k / 4) % 1.0)
            r = int(40 + ph * 520)
            a = int(255 * (1 - ph))
            ov = img.copy()
            cv2.ellipse(ov, (rx, ry), (int(r * 0.7), r), 0, 20, 160, (255, 230, 80), 6, cv2.LINE_AA)
            cv2.addWeighted(ov, a / 255 * 0.9, img, 1 - a / 255 * 0.9, 0, img)
        # laser fan from front to road
        for k in range(5):
            lx = vx + 330 + k * 55
            cv2.line(img, (vx + 330, vy - 280), (lx, vy), (60, 60, 255), 3, cv2.LINE_AA)
        # speed streaks
        for k in range(14):
            sx = int((k * 170 - t * 2200) % (W + 300)) - 150
            sy = 380 + (k * 53) % 600
            cv2.line(img, (sx, sy), (sx + 140, sy), (200, 200, 210), 2, cv2.LINE_AA)
        van(img, vx, vy, 1.45, t)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

def c2():
    """close-up: radar antenna sends pulses down, echoes come back from each layer boundary, trace drawn on right."""
    p = writer('c2'); n = int(7 * FPS); y0 = 700
    bounds = [y0, y0 + 220, y0 + 520, y0 + 860]
    cols = [(255, 255, 255), (80, 230, 255), (80, 255, 140), (255, 140, 255)]
    for f in range(n):
        t = f / FPS; img = np.zeros((H, W, 3), np.uint8); sky(img[:y0], (40, 25, 15), (90, 70, 50))
        ys = [bounds[0], bounds[1], bounds[2], bounds[3], H]
        for i, c in enumerate(LAYERS):
            cv2.rectangle(img, (0, ys[i]), (W, ys[i + 1]), c, -1)
            cv2.line(img, (0, ys[i]), (W, ys[i]), (25, 25, 25), 3)
        for k in range(700):
            X = int((k * 97 + t * 300) % W); Y = ys[1] + 10 + (k * 41) % (ys[3] - ys[1] - 20)
            cv2.circle(img, (X, Y), 4 + k % 6, (60, 80, 100), -1)
        ax, ay = 380, y0 - 70
        cv2.rectangle(img, (ax - 110, ay - 70), (ax + 110, ay), (45, 45, 45), -1)
        cv2.rectangle(img, (ax - 110, ay - 70), (ax + 110, ay), (0, 120, 255), 4)
        cv2.rectangle(img, (ax - 400, ay - 260), (ax + 500, ay - 90), (230, 230, 230), -1)   # van underside
        cv2.circle(img, (ax + 330, ay - 60), 70, (25, 25, 25), -1, cv2.LINE_AA)
        # pulses travelling down, echoes up
        period = 1.4; ph = (t % period) / period; depth = ph * 1300
        for i, b in enumerate(bounds):
            d = b - ay
            if depth > 0:
                # down-going front
                pass
        r = int(depth)
        if r > 10:
            cv2.ellipse(img, (ax, ay), (int(r * 0.55), r), 0, 25, 155, (255, 230, 80), 7, cv2.LINE_AA)
        for i, b in enumerate(bounds):
            d = b - ay
            back = depth - d
            if back > 0 and back < d:
                ry = int(b - back)
                cv2.ellipse(img, (ax, ry), (int(80 + back * 0.4), 40), 0, 180, 360, cols[i], 6, cv2.LINE_AA)
            if abs(depth - d) < 40:
                cv2.line(img, (60, b), (W - 330, b), cols[i], 8, cv2.LINE_AA)
        # trace panel on the right: echo peaks appear in order
        px0 = W - 260
        cv2.rectangle(img, (px0, y0 - 40), (W - 40, y0 + 1000), (20, 20, 20), -1)
        cv2.rectangle(img, (px0, y0 - 40), (W - 40, y0 + 1000), (200, 200, 200), 3)
        pts = []
        for yy in range(0, 1040, 4):
            Y = y0 - 40 + yy; v = 0.0
            for i, b in enumerate(bounds):
                d = b - ay
                if depth >= 2 * d * 0.9:
                    v += (1.0 - 0.18 * i) * math.exp(-((Y - b) / 18) ** 2)
            pts.append([int(px0 + 40 + 150 * v), Y])
        cv2.polylines(img, [np.array(pts, np.int32)], False, (80, 255, 255), 4, cv2.LINE_AA)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

def c3():
    """heavy wheel rolls; road surface dips under it (deflection bowl); lasers on a beam measure the dip; weak patch dips more."""
    p = writer('c3'); n = int(7.5 * FPS); y0 = 1100
    for f in range(n):
        t = f / FPS; img = np.zeros((H, W, 3), np.uint8); sky(img[:y0], (50, 30, 20), (120, 95, 70))
        wx = 600; off = t * 260
        # weak zone position (scrolls under the wheel around t ~ 3.5 s)
        weak_x = W + 500 - t * 260
        wk = max(0.0, 1 - abs(weak_x - wx) / 260)
        dmax = 28 + 70 * wk
        xs = np.arange(0, W + 1, 6)
        surf = y0 + dmax * np.exp(-((xs - wx) / 230.0) ** 2)
        poly = np.vstack([np.stack([xs, surf], 1), [[W, H], [0, H]]]).astype(np.int32)
        cv2.fillPoly(img, [poly], LAYERS[0])
        base = np.vstack([np.stack([xs, surf + 110], 1), [[W, H], [0, H]]]).astype(np.int32)
        cv2.fillPoly(img, [base], LAYERS[1])
        sub = np.vstack([np.stack([xs, surf * 0.4 + (y0 + 300) * 0.6 + 0], 1), [[W, H], [0, H]]]).astype(np.int32)
        cv2.fillPoly(img, [sub], LAYERS[2])
        if wk > 0.02:
            ov = img.copy(); cv2.ellipse(ov, (int(weak_x), y0 + 210), (230, 110), 0, 0, 360, (0, 0, 255), -1)
            cv2.addWeighted(ov, 0.45 * wk, img, 1 - 0.45 * wk, 0, img)
        # dashes
        for k in range(8):
            dx = int((k * 260 - off) % (W + 260)) - 130
            yy = int(y0 + dmax * math.exp(-((dx + 60 - wx) / 230.0) ** 2))
            cv2.rectangle(img, (dx, yy - 6), (dx + 120, yy + 2), (220, 220, 220), -1)
        # trailer body + heavy load
        cv2.rectangle(img, (-50, y0 - 560), (W + 50, y0 - 260), (225, 225, 225), -1)
        cv2.rectangle(img, (-50, y0 - 300), (W + 50, y0 - 270), (0, 120, 255), -1)
        for k in range(3):
            bx = 680 + k * 120
            cv2.rectangle(img, (bx, y0 - 520), (bx + 100, y0 - 330), (70, 80, 90), -1)
        cv2.arrowedLine(img, (wx, y0 - 640), (wx, y0 - 570), (0, 220, 255), 10, cv2.LINE_AA, tipLength=0.4)
        # wheel
        R = 150; cy = int(y0 + dmax - R + 6)
        cv2.circle(img, (wx, cy), R, (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(img, (wx, cy), 70, (150, 150, 150), -1, cv2.LINE_AA)
        a = -t * 1.8
        for k in range(5):
            aa = a + k * 2 * math.pi / 5
            cv2.circle(img, (int(wx + 48 * math.cos(aa)), int(cy + 48 * math.sin(aa))), 9, (60, 60, 60), -1, cv2.LINE_AA)
        # laser beam in front of the wheel
        by = y0 - 250
        cv2.rectangle(img, (wx - 520, by - 18), (wx - 60, by + 4), (60, 60, 60), -1)
        for k, d in enumerate([100, 200, 300, 450]):
            lx = wx - d - 40
            sy = int(y0 + dmax * math.exp(-((lx - wx) / 230.0) ** 2))
            cv2.line(img, (lx, by + 4), (lx, sy), (60, 60, 255), 4, cv2.LINE_AA)
            cv2.circle(img, (lx, sy), 11, (120, 120, 255), -1, cv2.LINE_AA)
            cv2.rectangle(img, (lx - 16, by - 30), (lx + 16, by + 6), (30, 30, 30), -1)
        # dip gauge (bar) top left
        g = int(320 * (dmax - 28) / 70 + 60)
        cv2.rectangle(img, (70, 300), (130, 720), (40, 40, 40), -1)
        col = (0, int(200 * (1 - wk)) + 30, int(80 + 175 * wk))
        cv2.rectangle(img, (70, 720 - g), (130, 720), col, -1)
        cv2.rectangle(img, (70, 300), (130, 720), (230, 230, 230), 3)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

def c4():
    """top-down highway: van drives up the lane, scan band behind it turns the road into a colour map; red spots = hidden weakness, marked before any pothole."""
    p = writer('c4'); n = int(7.5 * FPS)
    rx0, rx1 = 170, 910
    spots = [(420, 0.25), (720, 0.55), (330, 0.8), (640, 1.05)]
    for f in range(n):
        t = f / FPS; img = np.full((H, W, 3), (60, 110, 70), np.uint8)
        # grass texture
        for k in range(160):
            gx = (k * 131) % W; gy = int((k * 211 + t * 500) % H)
            cv2.circle(img, (gx, gy), 6, (50, 95, 60), -1)
        cv2.rectangle(img, (rx0, 0), (rx1, H), (60, 60, 62), -1)
        scroll = t * 500
        for lane_x in (rx0 + 247, rx0 + 494):
            for k in range(12):
                dy = int((k * 220 + scroll) % (H + 220)) - 220
                cv2.rectangle(img, (lane_x - 6, dy), (lane_x + 6, dy + 110), (230, 230, 230), -1)
        cv2.line(img, (rx0 + 14, 0), (rx0 + 14, H), (0, 200, 255), 8); cv2.line(img, (rx1 - 14, 0), (rx1 - 14, H), (230, 230, 230), 8)
        vy = 760  # van stays, road scrolls down = van drives up
        # scanned band behind the van (below it), heat colours
        band = img[vy + 200:H, rx0:rx1].astype(np.float32)
        tint = np.zeros_like(band); tint[:] = (90, 160, 60)
        img[vy + 200:H, rx0:rx1] = (band * 0.65 + tint * 0.35).astype(np.uint8)
        for sx, st in spots:
            sy = int((st * 1400 + scroll) % 2600) - 500
            if sy > vy + 200:
                k = min(1.0, (sy - vy - 200) / 120)
                ov = img.copy(); cv2.ellipse(ov, (sx, sy), (90, 60), 0, 0, 360, (0, 0, 255), -1)
                cv2.addWeighted(ov, 0.55 * k, img, 1 - 0.55 * k, 0, img)
                cv2.ellipse(img, (sx, sy), (110, 78), 0, 0, 360, (0, 230, 255), 5, cv2.LINE_AA)
                cv2.drawMarker(img, (sx, sy), (255, 255, 255), cv2.MARKER_CROSS, 40, 4)
        # scan line just behind van
        ph = 0.5 + 0.5 * math.sin(t * 10)
        cv2.rectangle(img, (rx0, vy + 190), (rx1, vy + 206), (80, int(200 + 55 * ph), 255), -1)
        # van top view
        vx = rx0 + 370
        cv2.rectangle(img, (vx - 85, vy - 190), (vx + 85, vy + 190), (235, 235, 235), -1)
        cv2.rectangle(img, (vx - 85, vy - 190), (vx + 85, vy - 120), (90, 60, 40), -1)
        cv2.rectangle(img, (vx - 60, vy - 80), (vx + 60, vy + 100), (60, 60, 60), -1)
        cv2.rectangle(img, (vx - 85, vy + 120), (vx + 85, vy + 140), (0, 120, 255), -1)
        cv2.rectangle(img, (vx - 60, vy + 190), (vx + 60, vy + 215), (40, 40, 40), -1)
        for k in range(3):
            cv2.line(img, (vx - 60 + k * 60, vy - 190), (vx - 120 + k * 120, vy - 330), (60, 60, 255), 3, cv2.LINE_AA)
        # other cars passing (traffic keeps moving)
        for k, (lx, sp) in enumerate([(rx0 + 120, 700), (rx0 + 620, 300)]):
            cy = int((k * 900 - t * sp) % (H + 400)) - 200
            cv2.rectangle(img, (lx - 55, cy - 100), (lx + 55, cy + 100), [(40, 40, 200), (200, 120, 40)][k], -1)
            cv2.rectangle(img, (lx - 45, cy - 70), (lx + 45, cy - 20), (40, 40, 40), -1)
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()

if __name__ == '__main__':
    which = sys.argv[1:] or ['c1', 'c2', 'c3', 'c4']
    for w in which: globals()[w](); print('ok', w)
