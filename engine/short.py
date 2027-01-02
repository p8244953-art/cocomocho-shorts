"""Vertical fact short (1080x1920) from a project folder holding script.json.

  python3 engine/short.py photos  <proj>   # download Commons photos listed in script.json
  python3 engine/short.py voice   <proj>   # Kokoro narration, one wav per line
  python3 engine/short.py probe   <proj>   # one still per line -> <proj>/out/probe/
  python3 engine/short.py build   <proj>   # audio + 2-process render + mux -> <proj>/short.mp4

script.json:
{
 "title": "YouTube title", "hook_text": "बड़ा सवाल?!", "description": "...", "tags": ["..."],
 "photos": [{"id": "p1", "commons": "File:....jpg", "focus": [0.5, 0.5], "representative": true}],
 "map": {"places": [["दिल्ली", 0.3, 0.6], ["मुंबई", 0.2, 0.8]]},          # optional, schematic
 "lines": [{"id": 1, "spoken": "देवनागरी में बोली जाने वाली लाइन", "cap": "स्क्रीन पर छोटा कैप्शन",
            "shot": "p1" | "c1" | "INFO" | "MAP" | "END", "arrows": [[x, y, angle_deg]], "big": "14.57 KM",
            "info": {"kind": "counter"|"compare"|"steps", ...},   # INFO only: our own animated graphics
            "big_y": 0.52, "measure": false, "burst": false}]
}
Arrow x,y are fractions of the 9:16 frame (0..1); angle is the direction the arrow points (0 = right, 90 = down).
"""
import json, math, os, sys, subprocess, re, time
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS = 1080, 1920, 30
POPB = '/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'
ANTON = '/usr/share/fonts/truetype/google-fonts/ofl/anton/Anton-Regular.ttf'
RED = (235, 30, 35); YEL = (255, 214, 0); WHITE = (255, 255, 255); BLACK = (0, 0, 0)
CHANNEL = os.environ.get('SHORT_CHANNEL', 'ENG FACT')
CTA_WORD = os.environ.get('SHORT_CTA', 'सब्सक्राइब')
OUT_NAME = os.environ.get('SHORT_OUT', 'short.mp4')
KOKORO = os.environ.get('KOKORO_DIR', '/home/claude/kokoro')
VOICE, SPEED = os.environ.get('SHORT_VOICE', 'hm_omega'), float(os.environ.get('SHORT_SPEED', '1.1'))
def F(p, s): return ImageFont.truetype(p, int(s), layout_engine=ImageFont.Layout.RAQM)
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def ease_out(x): x = min(1, max(0, x)); return 1 - (1 - x) ** 3
def to_np(im): return np.ascontiguousarray(np.array(im.convert('RGBA')))

PROJ = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] not in ('search', 'search_video') else None
S = json.load(open(os.path.join(PROJ, 'script.json'))) if PROJ else None
PH = {p['id']: p for p in S.get('photos', [])} if S else {}
OUT = os.path.join(PROJ, 'out') if PROJ else None

UA = {'User-Agent': 'EngFactShorts/1.0 (https://github.com/p8244953-art/cocomocho-shorts; educational shorts, Wikimedia Commons reuse with credit)'}
def fetch(url, tries=8):
    import urllib.request, urllib.error
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and k < tries - 1:
                wait = int(e.headers.get('Retry-After') or 0) or 30 * (k + 1)
                print('rate limited, waiting %ds' % wait, file=sys.stderr); time.sleep(min(wait, 180)); continue
            raise
    raise SystemExit('Commons rate limit: try later or use fewer photos')

# ------------------------------------------------------------ photos (Commons, standard 1920 px thumbs)
def get_photos():
    import urllib.parse
    os.makedirs(os.path.join(PROJ, 'photos'), exist_ok=True)
    for p in S['photos']:
        fn = os.path.join('photos', p['id'] + '.jpg')
        if p.get('file') and os.path.exists(os.path.join(PROJ, p['file'])): continue
        q = urllib.parse.urlencode(dict(action='query', titles=p['commons'], prop='imageinfo', iiprop='url|extmetadata', iiurlwidth=1920, format='json'))
        page = next(iter(json.loads(fetch('https://commons.wikimedia.org/w/api.php?' + q))['query']['pages'].values()))
        if 'imageinfo' not in page: print('MISSING', p['commons']); continue
        ii = page['imageinfo'][0]; md = ii['extmetadata']
        lic = md.get('LicenseShortName', {}).get('value', '')
        if not re.match(r'(?i)(public domain|pd|cc0|cc by|godl)', lic.strip()) or re.search(r'(?i)\bnc\b|\bnd\b|-nc|-nd', lic):
            print('SKIP non-free', p['id'], lic); continue
        data = fetch(ii.get('thumburl') or ii['url'])
        open(os.path.join(PROJ, fn), 'wb').write(data)
        p.update(file=fn, license=lic, credit=re.sub('<[^>]+>', '', md.get('Artist', {}).get('value', '')).strip()[:80],
                 source=ii['descriptionurl'])
        json.dump(S, open(os.path.join(PROJ, 'script.json'), 'w'), ensure_ascii=False, indent=1)
        print('ok', p['id'], lic); time.sleep(6)

# ------------------------------------------------------------ voice
def make_voice():
    from kokoro_onnx import Kokoro
    from scipy.io import wavfile
    k = Kokoro(os.path.join(KOKORO, 'kokoro-v1.0.onnx'), os.path.join(KOKORO, 'voices-v1.0.bin'))
    d = os.path.join(PROJ, 'audio'); os.makedirs(d, exist_ok=True); info = {}
    for ln in S['lines']:
        a, sr = k.create(ln['spoken'], voice=VOICE, speed=SPEED, lang='hi'); a = np.asarray(a, np.float32)
        nz = np.where(np.abs(a) > 0.01)[0]; a = a[max(0, nz[0] - int(.02 * sr)): nz[-1] + int(.06 * sr)]
        wavfile.write(os.path.join(d, '%02d.wav' % ln['id']), sr, (np.clip(a, -1, 1) * 32767).astype(np.int16))
        info[str(ln['id'])] = len(a) / sr
    json.dump(info, open(os.path.join(d, 'lines.json'), 'w'))
    print('voice total %.1fs' % sum(info.values()))

def el_prompt():
    """Text to send to ElevenLabs creative_generate_speech: all lines, one per line."""
    print('\n'.join(ln['spoken'] for ln in S['lines']))

def make_voice_el():
    """Split one ElevenLabs take into per-line wavs. Needs <proj>/audio/el.json = the run-status `media[0]` object
    (with `url` and `words`) saved by the runner."""
    import subprocess as sp
    from scipy.io import wavfile
    d = os.path.join(PROJ, 'audio'); os.makedirs(d, exist_ok=True)
    m = json.load(open(os.path.join(d, 'el.json')))
    mp3 = os.path.join(d, 'el.mp3'); open(mp3, 'wb').write(fetch(m['url']))
    wav = os.path.join(d, 'el.wav')
    sp.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp3, '-ac', '1', '-ar', '44100', wav], check=True)
    sr, a = wavfile.read(wav); a = a.astype(np.float32) / 32768
    words = [w for w in m['words'] if w.get('type', 'word') == 'word']
    toks = [len(ln['spoken'].split()) for ln in S['lines']]
    if sum(toks) != len(words):
        raise SystemExit('word count mismatch (%d vs %d): regenerate or fall back to Kokoro' % (sum(toks), len(words)))
    info = {}; k = 0; bounds = []
    for n in toks:
        bounds.append((words[k]['start'], words[k + n - 1]['end'])); k += n
    for i, (ln, (s0, e0)) in enumerate(zip(S['lines'], bounds)):
        nxt = bounds[i + 1][0] if i + 1 < len(bounds) else len(a) / sr
        prv = bounds[i - 1][1] if i else 0
        t0 = max(prv, s0 - 0.04); t1 = min(nxt, e0 + 0.10)
        seg = a[int(t0 * sr):int(t1 * sr)]
        wavfile.write(os.path.join(d, '%02d.wav' % ln['id']), sr, (np.clip(seg, -1, 1) * 32767).astype(np.int16))
        info[str(ln['id'])] = len(seg) / sr
    json.dump(info, open(os.path.join(d, 'lines.json'), 'w'))
    S['voice'] = 'ElevenLabs: Samay - Clear Social Media Explainer'
    json.dump(S, open(os.path.join(PROJ, 'script.json'), 'w'), ensure_ascii=False, indent=1)
    print('voice (ElevenLabs) total %.1fs' % sum(info.values()))

# ------------------------------------------------------------ timing
LINES, TOTAL, NF = [], 0, 0
def load_timing():
    global LINES, TOTAL, NF
    VO = json.load(open(os.path.join(PROJ, 'audio', 'lines.json')))
    LINES = S['lines']; t = 0.25
    for ln in LINES:
        ln['start'] = t; ln['dur'] = VO[str(ln['id'])]; t += ln['dur'] + 0.14
    TOTAL = t + (1.4 if LINES[-1].get('shot') == 'END' else 0.35); NF = int(TOTAL * FPS)

# ------------------------------------------------------------ drawing helpers
def blend(dst, src, x, y, alpha=1.0):
    h, w = src.shape[:2]
    x0, y0 = max(0, x), max(0, y); x1, y1 = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0 or alpha <= 0.003: return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]; a = s[..., 3:4].astype(np.uint16)
    if alpha < 0.999: a = (a * int(alpha * 256)) >> 8
    d = dst[y0:y1, x0:x1].astype(np.uint16)
    dst[y0:y1, x0:x1] = ((s[..., :3].astype(np.uint16) * a + d * (255 - a)) // 255).astype(np.uint8)

def stroked(text, font, fill, stroke=10, pad=30):
    bb = ImageDraw.Draw(Image.new('RGBA', (10, 10))).textbbox((0, 0), text, font=font, stroke_width=stroke)
    w, h = bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad
    sh = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((pad - bb[0] + 6, pad - bb[1] + 8), text, font=font, fill=(0, 0, 0, 170), stroke_width=stroke, stroke_fill=(0, 0, 0, 170))
    im = sh.filter(ImageFilter.GaussianBlur(8))
    ImageDraw.Draw(im).text((pad - bb[0], pad - bb[1]), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=BLACK)
    return to_np(im)

def fit(text, path, size, color, maxw, stroke=10):
    sp = stroked(text, F(path, size), color, stroke)
    while sp.shape[1] > maxw and size > 30:
        size -= 4; sp = stroked(text, F(path, size), color, stroke)
    return sp

CL = {c['id']: c for c in S.get('clips', [])} if S else {}
_CAP = {}
def clip_frame(cid, tsec):
    """RGB frame of a prepared clip at tsec (loops), read sequentially when possible."""
    path = os.path.join(PROJ, 'clips', cid + '.mp4')
    st = _CAP.get(cid)
    if st is None:
        cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        st = _CAP[cid] = {'cap': cap, 'n': n, 'pos': -1, 'last': None}
    fi = int(round(tsec * FPS)) % st['n']
    if fi != st['pos'] + 1 or st['last'] is None:
        if fi != st['pos']:
            st['cap'].set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = st['cap'].read()
            if ok: st['last'] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    else:
        ok, fr = st['cap'].read()
        if not ok:
            st['cap'].set(cv2.CAP_PROP_POS_FRAMES, 0); ok, fr = st['cap'].read()
        if ok: st['last'] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    st['pos'] = fi
    return st['last'] if st['last'] is not None else np.zeros((H, W, 3), np.uint8)

_IMG = {}
def photo(pid):
    if pid in _IMG: return _IMG[pid]
    p = PH.get(pid, {}); path = os.path.join(PROJ, p['file']) if p.get('file') else None
    im = cv2.imread(path) if path and os.path.exists(path) else None
    if im is None:
        im = np.zeros((1600, 1200, 3), np.uint8); im[:] = (40, 44, 60)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.25, 0, 255); im = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    im = cv2.convertScaleAbs(im, alpha=1.08, beta=-6)
    fx, fy = p.get('focus', [0.5, 0.5])
    h, w = im.shape[:2]; tw, th = int(W * 1.25), int(H * 1.25)
    sc = max(tw / w, th / h); im = cv2.resize(im, (int(w * sc + 1), int(h * sc + 1)), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    h, w = im.shape[:2]
    x0 = int(np.clip(fx * w - tw / 2, 0, w - tw)); y0 = int(np.clip(fy * h - th / 2, 0, h - th))
    _IMG[pid] = im[y0:y0 + th, x0:x0 + tw].copy(); return _IMG[pid]

def base_image():
    """A 1.25x frame to blur behind MAP and END: the first photo, else a frame of the first clip."""
    fp = first_photo()
    if fp: return photo(fp)
    if CL:
        return cv2.resize(clip_frame(next(iter(CL)), 1.0), (int(W * 1.25), int(H * 1.25)))
    return np.full((int(H * 1.25), int(W * 1.25), 3), 40, np.uint8)

def first_photo():
    for ln in S['lines']:
        if ln.get('shot') in PH: return ln['shot']
    return next(iter(PH), None) if PH else None

_ARR = None; _AR = {}
def arrow_rot(deg):
    global _ARR
    if _ARR is None:
        s = 260; im = Image.new('RGBA', (s, s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        pts = [(30, 112), (150, 112), (150, 60), (240, 130), (150, 200), (150, 148), (30, 148)]
        d.line(pts + [pts[0]], fill=WHITE, width=22, joint='curve'); d.polygon(pts, fill=RED)
        sh = Image.new('RGBA', (s, s), (0, 0, 0, 0)); ImageDraw.Draw(sh).polygon([(x + 6, y + 8) for x, y in pts], fill=(0, 0, 0, 140))
        _ARR = Image.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6)), im)
    k = int(deg) % 360
    if k not in _AR: _AR[k] = to_np(_ARR.rotate(-k, expand=True, resample=Image.BICUBIC))
    return _AR[k]

_SP = {}
def sprite(key, fn):
    if key not in _SP: _SP[key] = fn()
    return _SP[key]

def hook_sprite():
    def mk():
        sp = fit(S['hook_text'], POPB, 104, WHITE, W - 30, 12)
        im = Image.new('RGBA', (W, sp.shape[0] + 60), (0, 0, 0, 0)); im.alpha_composite(Image.fromarray(sp), ((W - sp.shape[1]) // 2, 0))
        y = sp.shape[0] - 18; ImageDraw.Draw(im).polygon([(150, y), (W - 140, y - 10), (W - 150, y + 12), (160, y + 18)], fill=RED)
        return to_np(im)
    return sprite('hook', mk)

def rep_sprite():
    def mk():
        im = Image.new('RGBA', (360, 56), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, 359, 55], 14, fill=(0, 0, 0, 150))
        d.text((180, 28), 'प्रतीकात्मक तस्वीर', font=F(POPB, 30), fill=(235, 235, 235), anchor='mm'); return to_np(im)
    return sprite('rep', mk)

def credit_sprite(pid):
    def mk():
        p = PH.get(pid) or CL[pid]; s = ('Video' if pid in CL else 'Photo') + ': %s / %s' % ((p.get('credit_latin') or p.get('credit') or '?')[:48], p.get('license') or '')
        f = F(POPB, 22); w = int(f.getlength(s)) + 24
        im = Image.new('RGBA', (w, 36), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, w - 1, 35], 10, fill=(0, 0, 0, 120)); d.text((12, 18), s, font=f, fill=(220, 220, 220), anchor='lm')
        return to_np(im)
    return sprite('cr' + pid, mk)

def map_frame():
    def mk():
        base = cv2.convertScaleAbs(cv2.GaussianBlur(base_image(), (0, 0), 18), alpha=0.45)
        im = Image.fromarray(base).convert('RGBA'); d = ImageDraw.Draw(im)
        ox, oy = (im.width - W) // 2, (im.height - H) // 2
        P = [(n, ox + 120 + x * (W - 240), oy + 520 + y * 1000) for n, x, y in S['map']['places']]
        if S['map'].get('route', True) and len(P) > 1:
            pts = [(x, y) for _, x, y in P]
            d.line(pts, fill=(255, 255, 255, 120), width=26, joint='curve'); d.line(pts, fill=YEL, width=14, joint='curve')
        f = F(POPB, 46)
        for n, x, y in P:
            d.ellipse([x - 22, y - 22, x + 22, y + 22], fill=RED, outline=WHITE, width=6)
            right = x < ox + W * 0.6
            d.text((x + (40 if right else -40), y), n, font=f, fill=WHITE, anchor='lm' if right else 'rm', stroke_width=6, stroke_fill=BLACK)
        d.text((ox + W // 2, oy + 1580), 'नक्शा सांकेतिक है', font=F(POPB, 30), fill=(210, 210, 210), anchor='mm')
        return np.array(im.convert('RGB'))
    return sprite('map', mk)

def end_frame():
    def mk():
        base = cv2.convertScaleAbs(cv2.GaussianBlur(base_image(), (0, 0), 22), alpha=0.5)
        im = Image.fromarray(base).convert('RGBA'); d = ImageDraw.Draw(im); cx, cy = im.width // 2, im.height // 2
        d.ellipse([cx - 150, cy - 420, cx + 150, cy - 120], fill=RED, outline=WHITE, width=10)
        d.polygon([(cx - 40, cy - 330), (cx - 40, cy - 210), (cx + 70, cy - 270)], fill=WHITE)
        sp = fit(CHANNEL, POPB, 150, WHITE, W - 80, 10); im.alpha_composite(Image.fromarray(sp), (cx - sp.shape[1] // 2, cy - 70))
        d = ImageDraw.Draw(im); d.rounded_rectangle([cx - 280, cy + 170, cx + 280, cy + 300], 65, fill=RED)
        d.text((cx, cy + 235), CTA_WORD + ' करो', font=F(POPB, 64), fill=WHITE, anchor='mm')
        return np.array(im.convert('RGB'))
    return sprite('end', mk)

def fit_font_px(text, size, maxw):
    f = F(POPB, size)
    while f.getlength(text) > maxw and size > 20:
        size -= 2; f = F(POPB, size)
    return f

def cta_sprite():
    im = Image.new('RGBA', (640, 120), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, 639, 119], 60, fill=RED)
    d.ellipse([22, 22, 98, 98], fill=WHITE); d.polygon([(50, 40), (50, 80), (82, 60)], fill=RED)
    d.text((370, 60), CHANNEL + '  •  ' + CTA_WORD, font=fit_font_px(CHANNEL + '  •  ' + CTA_WORD, 44, 500), fill=WHITE, anchor='mm')
    return to_np(im)

# ------------------------------------------------------------ cover / thumbnail
MUKTA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fonts', 'Mukta-ExtraBold.ttf')
COVER_T = 0.30   # the cover is the first 0.3 s of the video, so Instagram/Facebook/YouTube pick it as the default cover

def thumb_spec():
    th = dict(S.get('thumb') or {})
    if not th.get('shot'):
        ln = next((l for l in S['lines'] if l.get('shot') in CL or l.get('shot') in PH), S['lines'][0])
        th['shot'] = ln.get('shot'); th.setdefault('t', float(ln.get('clip_from', 0)) + 1.0)
    if 'main' not in th:
        th['main'] = S['hook_text']
    if 'big' not in th:
        b = next((l['big'] for l in S['lines'] if l.get('big')), None)
        if b: th['big'] = b
    return th

def text_block(text, size, fill, maxw, stroke=16, path=None):
    path = path or (MUKTA if os.path.exists(MUKTA) else POPB)
    sp = stroked(text, F(path, size), fill, stroke, pad=24)
    while sp.shape[1] > maxw and size > 40:
        size -= 6; sp = stroked(text, F(path, size), fill, stroke, pad=24)
    return sp

def cover_frame():
    def mk():
        th = thumb_spec(); shot = th['shot']
        if shot in CL:
            fr = clip_frame(shot, float(th.get('t', 1.0))).copy()
            _CAP.pop(shot, None)                     # reopen later so the video render reads from the start
        elif shot in PH:
            src = photo(shot); h, w = src.shape[:2]
            fr = cv2.resize(src[(h - int(h / 1.25)) // 2:, (w - int(w / 1.25)) // 2:][:int(h / 1.25), :int(w / 1.25)], (W, H))
        else:
            fr = cv2.resize(base_image(), (W, H))
        z = float(th.get('zoom', 1.08)); fx, fy = th.get('center', [0.5, 0.5])
        fr = cv2.warpAffine(fr, np.float32([[z, 0, W / 2 - z * fx * W], [0, z, H / 2 - z * fy * H]]), (W, H), borderMode=cv2.BORDER_REFLECT)
        hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV); hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=1.35)
        fr = cv2.convertScaleAbs(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), alpha=1.12, beta=-10)
        yy = np.arange(H, dtype=np.float32)[:, None]
        g = np.clip(0.30 + 0.70 * ((yy - 180) / 700), 0.30, 1) * np.clip(0.45 + 0.55 * ((H - yy) / 600), 0.45, 1)
        fr = cv2.multiply(fr, cv2.merge([np.repeat((g * 255).astype(np.uint8), W, 1)] * 3), scale=1 / 255)
        im = Image.fromarray(fr).convert('RGBA'); y = 250
        if th.get('top'):                            # white words on a slanted red band
            sp = text_block(th['top'], 120, WHITE, W - 200, 10); bw, bh = sp.shape[1] + 30, sp.shape[0] - 20
            band = Image.new('RGBA', (bw + 60, bh + 40), (0, 0, 0, 0))
            ImageDraw.Draw(band).polygon([(30, 14), (bw + 50, 0), (bw + 34, bh + 34), (10, bh + 40)], fill=RED + (255,))
            band.alpha_composite(Image.fromarray(sp), (30, 8))
            band = band.rotate(2.5, expand=True, resample=Image.BICUBIC)
            im.alpha_composite(band, ((W - band.width) // 2, y)); y += band.height - 10
        lines = th['main'] if isinstance(th['main'], list) else [th['main']]
        for i, ln in enumerate(lines):
            sp = text_block(ln, 150 if len(lines) > 1 else 132, YEL if i == len(lines) - 1 else WHITE, W - 90, 16)
            im.alpha_composite(Image.fromarray(sp), ((W - sp.shape[1]) // 2, y)); y += sp.shape[0] - 40
        if th.get('big'):                            # the number, in a white-ringed red pill
            fp = ANTON if th['big'].isascii() else (MUKTA if os.path.exists(MUKTA) else POPB)
            f = F(fp, 200 if fp == ANTON else 150); tw = int(f.getlength(th['big']))
            while tw > W - 260: f = F(fp, f.size - 10); tw = int(f.getlength(th['big']))
            bx, by = th.get('big_xy', [0.5, 0.56]); cx, cy = int(bx * W), int(by * H)
            pill = Image.new('RGBA', (tw + 120, f.size + 70), (0, 0, 0, 0)); d = ImageDraw.Draw(pill)
            d.rounded_rectangle([6, 6, pill.width - 7, pill.height - 7], pill.height // 2, fill=RED + (255,), outline=WHITE, width=12)
            d.text((pill.width // 2, pill.height // 2 + 4), th['big'], font=f, fill=WHITE, anchor='mm')
            shadow = Image.new('RGBA', pill.size, (0, 0, 0, 0)); ImageDraw.Draw(shadow).rounded_rectangle([14, 20, pill.width - 1, pill.height - 1], pill.height // 2, fill=(0, 0, 0, 150))
            im.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(10)), (cx - pill.width // 2, cy - pill.height // 2))
            im.alpha_composite(pill.rotate(-3, expand=False, resample=Image.BICUBIC), (cx - pill.width // 2, cy - pill.height // 2))
        out = np.array(im.convert('RGB'))
        for ax, ay, ang in th.get('arrows', []):
            sp = cv2.resize(arrow_rot(ang), None, fx=1.35, fy=1.35); rad = math.radians(ang)
            blend(out, sp, int(ax * W - math.cos(rad) * 150 - sp.shape[1] / 2), int(ay * H - math.sin(rad) * 150 - sp.shape[0] / 2))
        return out
    return sprite('cover', mk)

def write_thumb():
    fr = cover_frame()
    cv2.imwrite(os.path.join(PROJ, 'thumb.jpg'), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('wrote', os.path.join(PROJ, 'thumb.jpg'))

# ------------------------------------------------------------ INFO shots: our own animated graphics (original visuals)
NAVY = (10, 24, 48)
def blueprint_bg():
    def mk():
        im = np.zeros((H + 120, W + 120, 3), np.uint8); im[:] = NAVY
        yy, xx = np.mgrid[0:H + 120, 0:W + 120]
        glow = np.exp(-(((xx - (W + 120) / 2) / 700) ** 2 + ((yy - (H + 120) * 0.45) / 900) ** 2))
        im = np.clip(im + (glow[..., None] * np.array([18, 40, 70])), 0, 255).astype(np.uint8)
        for x in range(0, W + 120, 60): cv2.line(im, (x, 0), (x, H + 120), (28, 58, 100) if x % 240 else (40, 82, 140), 2 if x % 240 else 3)
        for y in range(0, H + 120, 60): cv2.line(im, (0, y), (W + 120, y), (28, 58, 100) if y % 240 else (40, 82, 140), 2 if y % 240 else 3)
        return im
    return sprite('bp', mk)

def mfont(): return MUKTA if os.path.exists(MUKTA) else POPB

def fmt_num(v, dec, sep=True):
    s = (('{:,.%df}' if sep else '{:.%df}') % dec).format(v)
    return s

def info_frame(cur, lt):
    info = cur.get('info', {}); kind = info.get('kind', 'counter'); dur = max(1.0, cur['dur'])
    bg = blueprint_bg(); off = int(60 * (lt / dur)) % 60
    fr = bg[off:off + H, off:off + W].copy()
    if kind == 'counter':
        v = float(info.get('value', 0)); dec = int(info.get('decimals', 0)); k = ease_out((lt - 0.15) / 1.2)
        num = fmt_num(v * k, dec, not info.get('year')) + info.get('suffix', '')
        sp = fit(num, ANTON, 330, YEL, W - 80, 16)
        blend(fr, sp, W // 2 - sp.shape[1] // 2, int(H * 0.40) - sp.shape[0] // 2)
        if info.get('unit'):
            us = sprite('iu' + info['unit'], lambda: text_block(info['unit'], 120, WHITE, W - 120, 12))
            blend(fr, us, W // 2 - us.shape[1] // 2, int(H * 0.40) + sp.shape[0] // 2 - 30, min(1, lt * 4))
        if info.get('label'):
            ls = sprite('il' + info['label'], lambda: text_block(info['label'], 70, (170, 210, 255), W - 120, 8))
            blend(fr, ls, W // 2 - ls.shape[1] // 2, int(H * 0.235) - ls.shape[0] // 2, min(1, max(0, lt - 0.1) * 4))
        r = int(300 + 12 * math.sin(lt * 3)); cv2.circle(fr, (W // 2, int(H * 0.44)), r, (60, 120, 200), 4, cv2.LINE_AA)
        a = int(360 * k); cv2.ellipse(fr, (W // 2, int(H * 0.44)), (r + 24, r + 24), -90, 0, a, YEL, 12, cv2.LINE_AA)
    elif kind == 'compare':
        items = [info['a'], info['b']] + ([info['c']] if info.get('c') else [])
        mx = max(float(i[1]) for i in items) or 1; top = int(H * 0.30); unit = info.get('unit', '')
        for n, (name, val) in enumerate(items):
            y = top + n * 330; k = ease_out((lt - 0.2 - 0.35 * n) / 0.9)
            ns = sprite('cn%s' % name, lambda name=name: text_block(name, 72, WHITE, W - 600, 8))
            blend(fr, ns, 80, y, min(1, max(0, lt - 0.15 * n) * 4))
            bw = int((W - 160) * float(val) / mx * max(0, k)); col = YEL if n == len(items) - 1 else (230, 70, 60)
            if bw > 4:
                cv2.rectangle(fr, (80, y + 120), (80 + bw, y + 230), col, -1, cv2.LINE_AA)
            vs = fit(info.get('prefix', '') + fmt_num(float(val) * max(0, k), int(info.get('decimals', 0))) + (' ' + unit if unit else ''), mfont(), 66, WHITE, 420, 8)
            blend(fr, vs, W - 80 - vs.shape[1], y + 10, min(1, max(0, k) * 3))
    elif kind == 'steps':
        items = info.get('items', []); n = max(1, len(items)); gap = min(0.9, (dur - 0.4) / n)
        for i, txt in enumerate(items):
            at = lt - 0.2 - i * gap
            if at < 0: continue
            y = int(H * 0.27) + i * 210; x = 90 + int(160 * (1 - ease_out(at / 0.35)))
            cv2.circle(fr, (x + 60, y + 70), 62, RED, -1, cv2.LINE_AA); cv2.circle(fr, (x + 60, y + 70), 62, WHITE, 6, cv2.LINE_AA)
            ds = sprite('sd%d' % i, lambda i=i: fit(str(i + 1), ANTON, 90, WHITE, 120, 0))
            blend(fr, ds, x + 60 - ds.shape[1] // 2, y + 70 - ds.shape[0] // 2)
            ts = sprite('st' + txt, lambda txt=txt: text_block(txt, 74, WHITE, W - 330, 8))
            blend(fr, ts, x + 150, y + 70 - ts.shape[0] // 2, min(1, at * 5))
            if i < n - 1 and lt - 0.2 - (i + 1) * gap > 0: cv2.line(fr, (x + 60, y + 135), (x + 60, y + 205), (120, 170, 240), 6, cv2.LINE_AA)
    return fr

GRAD = None
def render(t):
    global GRAD
    if t < COVER_T and S.get('cover', True):
        fr = cover_frame().copy(); fr[H - 10:H, :int(W * min(1, t / TOTAL))] = RED; return fr
    cur = LINES[0]
    for ln in LINES:
        if t >= ln['start'] - 0.06: cur = ln
    shot = cur.get('shot', first_photo()); lt = t - cur['start']; sid = cur['id']
    if shot == 'INFO':
        fr = info_frame(cur, lt)
    elif shot in CL:
        fr = clip_frame(shot, lt + float(cur.get('clip_from', 0))).copy()
        k = 1 + 0.08 * (1 - ease_out(lt / 0.3))
        if k > 1.002:
            fr = cv2.warpAffine(fr, np.float32([[k, 0, W / 2 * (1 - k)], [0, k, H / 2 * (1 - k)]]), (W, H), flags=cv2.INTER_LINEAR)
    else:
        src = map_frame() if shot == 'MAP' else end_frame() if shot == 'END' else photo(shot)
        sh_h, sh_w = src.shape[:2]
        z = 1.0 if shot == 'END' else 1.0 + 0.10 * lt / max(1, cur['dur']) + 0.10 * (1 - ease_out(lt / 0.3))
        cw, ch = sh_w / 1.25 / z, sh_h / 1.25 / z; cx, cy = sh_w / 2, sh_h / 2
        M = np.float32([[W / cw, 0, W / 2 - cx * W / cw], [0, H / ch, H / 2 - cy * H / ch]])
        fr = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if GRAD is None:
        yy = np.arange(H, dtype=np.float32)[:, None]
        g = np.clip(0.35 + 0.65 * (yy / 520), 0, 1) * np.clip(0.55 + 0.45 * ((H - yy) / 700), 0, 1)
        GRAD = cv2.merge([np.repeat((g * 255).astype(np.uint8), W, 1)] * 3)
    if shot != 'END': fr = cv2.multiply(fr, GRAD, scale=1 / 255)
    if lt < 0.08 and sid != LINES[0]['id']: fr = cv2.addWeighted(fr, 0.6, np.full_like(fr, 255), 0.4, 0)
    if cur.get('burst'):
        k = ease_out((lt - 0.4) / 1.6)
        if k > 0:
            yy, xx = np.ogrid[0:H // 4, 0:W // 4]
            r = np.sqrt((xx - W / 8) ** 2 + (yy - H / 8) ** 2) / (W / 4)
            m = cv2.resize((np.clip(1 - r / (0.15 + 0.9 * k), 0, 1) ** 1.5 * min(1, k * 1.5) * 255).astype(np.uint8), (W, H))
            fr = cv2.add(fr, np.dstack([m, m, (m * 0.85).astype(np.uint8)]))
    for k, (ax, ay, ang) in enumerate(cur.get('arrows', [])):
        at = lt - 0.25 - 0.18 * k
        if at < 0: continue
        sp = arrow_rot(ang); rad = math.radians(ang)
        slide = (1 - ease_out(at / 0.35)) * 220 + 18 * math.sin(at * 9)
        px, py = ax * W, ay * H
        blend(fr, sp, int(px - math.cos(rad) * (95 + slide) - sp.shape[1] / 2), int(py - math.sin(rad) * (95 + slide) - sp.shape[0] / 2), min(1, at * 6))
    if cur.get('measure'):
        mt = ease_out((lt - 0.2) / 0.6)
        if mt > 0:
            y = int(H * 0.40); xa, xb = W // 2 - int(430 * mt), W // 2 + int(430 * mt)
            cv2.line(fr, (xa, y), (xb, y), YEL, 12, cv2.LINE_AA)
            for xx in (xa, xb): cv2.line(fr, (xx, y - 40), (xx, y + 40), YEL, 12, cv2.LINE_AA)
    if cur.get('big'):
        bt = lt - 0.35
        if bt > 0:
            sp = sprite('big' + cur['big'], lambda: fit(cur['big'], ANTON, 260, WHITE, W - 60, 14))
            s = 0.6 + 0.4 * ease_out(bt / 0.25) + 0.12 * math.sin(min(1, bt / 0.25) * math.pi)
            sp2 = cv2.resize(sp, (int(sp.shape[1] * s), int(sp.shape[0] * s)))
            blend(fr, sp2, W // 2 - sp2.shape[1] // 2, int(H * cur.get('big_y', 0.52)) - sp2.shape[0] // 2, min(1, bt * 5))
    if shot != 'END':
        hs = hook_sprite(); blend(fr, hs, W // 2 - hs.shape[1] // 2, 150)
        if (PH.get(shot) or CL.get(shot) or {}).get('representative'): blend(fr, rep_sprite(), W - 380, 150 + hs.shape[0] + 6, 0.9)
        if cur.get('cap'):
            cs = sprite('cap%d' % sid, lambda: fit(cur['cap'], POPB, 76, YEL, W - 40, 10))
            s = 0.85 + 0.15 * ease_out(lt / 0.18); cs2 = cv2.resize(cs, (int(cs.shape[1] * s), int(cs.shape[0] * s)))
            blend(fr, cs2, W // 2 - cs2.shape[1] // 2, int(H * 0.73), min(1, lt * 8))
        if (shot in PH and PH[shot].get('file')) or (shot in CL and CL[shot].get('license')): blend(fr, credit_sprite(shot), 20, H - 60)
    if cur is LINES[-1] and shot != 'END':
        st = sprite('cta', lambda: cta_sprite())
        a_ = min(1, lt * 4)
        blend(fr, st, W // 2 - st.shape[1] // 2, int(H * 0.60), a_)
    fr[H - 10:H, :int(W * min(1, t / TOTAL))] = RED
    return fr

# ------------------------------------------------------------ audio
def audio():
    from scipy.signal import butter, sosfilt
    from scipy.io import wavfile
    SR = 44100; N = int(TOTAL * SR) + SR; rs = np.random.RandomState(3)
    def tt(d): return np.arange(int(d * SR)) / SR
    def put(b, t0, x, g=1.0):
        i = int(t0 * SR); x = x[:N - i]; b[i:i + len(x)] += x * g
    lp = lambda x, f: sosfilt(butter(2, f, 'low', fs=SR, output='sos'), x)
    bp = lambda x, lo, hi: sosfilt(butter(2, [lo, hi], 'band', fs=SR, output='sos'), x)
    voice, music, fx = np.zeros(N), np.zeros(N), np.zeros(N)
    for ln in LINES:
        sr_, v = wavfile.read(os.path.join(PROJ, 'audio', '%02d.wav' % ln['id'])); v = v.astype(np.float64) / 32768
        put(voice, ln['start'], np.interp(np.arange(int(len(v) * SR / sr_)) * sr_ / SR, np.arange(len(v)), v))
        if ln['id'] != LINES[0]['id']:
            n = rs.randn(int(0.35 * SR)); put(fx, ln['start'] - 0.18, bp(n, 500, 4000) * np.sin(np.pi * np.linspace(0, 1, len(n))) ** 2, 0.25)
        if ln.get('big'):
            tb = tt(0.5); put(fx, ln['start'] + 0.35, np.sin(2 * np.pi * 70 * tb * (1 - .3 * tb)) * np.exp(-tb * 7), 0.6)
        if ln.get('burst'):
            tb = tt(2.0); put(fx, ln['start'] + 0.4, bp(rs.randn(len(tb)), 2000, 9000) * np.exp(-tb * 1.5) * np.minimum(1, tb * 8), 0.12)
    seed = sum(map(ord, S['title'])) % 4
    progs = [[45, 45, 48, 43], [45, 41, 48, 43], [43, 43, 46, 41], [40, 40, 43, 38]]
    bpm = [124, 128, 132, 120][seed]; beat = 60 / bpm; notes = progs[seed]; k = 0; tc = 0.0
    while tc < TOTAL:
        root = notes[(k // 4) % 4]; tb = tt(beat)
        put(music, tc, np.sin(2 * np.pi * 55 * tb * (1 - 0.6 * tb)) * np.exp(-tb * 14), 0.9)
        f = 440 * 2 ** ((root - 69) / 12)
        put(music, tc + beat / 2, lp(np.sign(np.sin(2 * np.pi * f * tb)) * np.exp(-tb * 4), 500)[:int(beat / 2 * SR)], 0.25)
        put(music, tc + beat / 2, bp(rs.randn(int(0.05 * SR)), 6000, 12000) * np.exp(-tt(0.05) * 60), 0.25)
        for j, iv in enumerate([12, 15, 19, 24]):
            if (k + j) % 2 == 0:
                fn = 440 * 2 ** ((root + iv + 12 - 69) / 12); tp = tt(beat / 2)
                put(music, tc + j * beat / 4, np.sin(2 * np.pi * fn * tp) * np.exp(-tp * 9), 0.06)
        tc += beat; k += 1
    act = (np.abs(voice) > 0.02).astype(float); kk = int(0.3 * SR)
    act = np.clip(np.convolve(act, np.ones(kk) / kk, 'same') * 3, 0, 1)
    mix = (voice + music * 0.22 * (1 - 0.5 * act) + fx * 0.7)[:int(TOTAL * SR)]
    mix /= np.abs(mix).max() / 0.9; fd = int(0.8 * SR); mix[-fd:] *= np.linspace(1, 0, fd)
    wavfile.write(os.path.join(OUT, 'soundtrack.wav'), SR, (mix * 32767).astype(np.int16))

def render_part(a, b):
    out = os.path.join(OUT, 'part_%05d.mp4' % a)
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                          '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for fi in range(a, b): p.stdin.write(render(fi / FPS).tobytes())
    p.stdin.close(); p.wait()

def credits_text():
    rows = ['%s: %s, %s (%s)' % (p['commons'][5:], p.get('credit', '?'), p.get('license', '?'), p.get('source', '')) for p in S.get('photos', []) + S.get('clips', []) if p.get('file') or p.get('license')]
    v = S.get('voice') or 'Kokoro TTS (Apache-2.0)'
    return 'Photos and videos via Wikimedia Commons:\n' + '\n'.join(rows) + '\nVoice: %s. Music & SFX: original.' % v

def search_video(q, n=10):
    import urllib.parse
    qs = urllib.parse.urlencode(dict(action='query', generator='search', gsrsearch='filetype:video ' + q, gsrnamespace=6, gsrlimit=n,
                                     prop='videoinfo', viprop='size|extmetadata', format='json'))
    pages = json.loads(fetch('https://commons.wikimedia.org/w/api.php?' + qs)).get('query', {}).get('pages', {})
    for p in sorted(pages.values(), key=lambda p: p.get('index', 0)):
        vi = (p.get('videoinfo') or [{}])[0]; md = vi.get('extmetadata', {})
        desc = re.sub('<[^>]+>', '', md.get('ImageDescription', {}).get('value', ''))[:100].replace('\n', ' ')
        print('%s | %sx%s | %.0fs | %s | %s' % (p['title'], vi.get('width'), vi.get('height'), float(vi.get('duration') or 0),
                                             md.get('LicenseShortName', {}).get('value', ''), desc))

def get_clips():
    """Download each clip (Commons video) at <=720p and cut it to a 1080x1920 30fps silent mp4: clips/<id>.mp4"""
    import urllib.parse, subprocess as sp
    os.makedirs(os.path.join(PROJ, 'clips'), exist_ok=True)
    for c in S.get('clips', []):
        out = os.path.join(PROJ, 'clips', c['id'] + '.mp4')
        if os.path.exists(out) and c.get('license'): continue
        q = urllib.parse.urlencode(dict(action='query', titles=c['commons'], prop='videoinfo', viprop='url|size|extmetadata|derivatives', format='json'))
        page = next(iter(json.loads(fetch('https://commons.wikimedia.org/w/api.php?' + q))['query']['pages'].values()))
        if 'videoinfo' not in page: print('MISSING', c['commons']); continue
        vi = page['videoinfo'][0]; md = vi['extmetadata']; lic = md.get('LicenseShortName', {}).get('value', '')
        if not re.match(r'(?i)(public domain|pd|cc0|cc by|godl)', lic.strip()) or re.search(r'(?i)\bnc\b|\bnd\b|-nc|-nd', lic):
            print('SKIP non-free', c['id'], lic); continue
        ders = [d for d in vi.get('derivatives', []) if d.get('height') and int(d['height']) <= 1080
                and re.search(r'\.(webm|mp4|ogv)$', d.get('src', '').split('?')[0])]
        ders.sort(key=lambda d: -int(d['height']))
        src_url = (ders[0]['src'] if ders else vi['url'])
        raw = os.path.join(PROJ, 'clips', c['id'] + '.src'); open(raw, 'wb').write(fetch(src_url))
        fx, fy = c.get('focus', [0.5, 0.5]); st = float(c.get('start', 0)); dur = float(c.get('dur', 12))
        # cover-crop to 9:16 around focus, 1080x1920, 30fps, loop if short, no audio
        vf = ("scale=w='if(gt(iw/ih,1080/1920),-2,1080)':h='if(gt(iw/ih,1080/1920),1920,-2)',"
              "crop=1080:1920:'(iw-1080)*%.3f':'(ih-1920)*%.3f',fps=30,eq=saturation=1.2:contrast=1.06" % (fx, fy))
        sp.run(['ffmpeg', '-y', '-loglevel', 'error', '-stream_loop', '-1', '-ss', str(st), '-i', raw, '-t', str(dur), '-an',
                '-vf', vf, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '15', '-pix_fmt', 'yuv420p', out], check=True)
        os.remove(raw)
        c.update(license=lic, credit=re.sub('<[^>]+>', '', md.get('Artist', {}).get('value', '')).strip()[:80], source=vi['descriptionurl'])
        json.dump(S, open(os.path.join(PROJ, 'script.json'), 'w'), ensure_ascii=False, indent=1)
        print('clip ok', c['id'], lic); time.sleep(4)

def search(q, n=10):
    import urllib.parse
    qs = urllib.parse.urlencode(dict(action='query', generator='search', gsrsearch='filetype:bitmap ' + q, gsrnamespace=6, gsrlimit=n,
                                     prop='imageinfo', iiprop='size|extmetadata', format='json'))
    pages = json.loads(fetch('https://commons.wikimedia.org/w/api.php?' + qs)).get('query', {}).get('pages', {})
    for p in sorted(pages.values(), key=lambda p: p.get('index', 0)):
        ii = p['imageinfo'][0]; md = ii.get('extmetadata', {})
        desc = re.sub('<[^>]+>', '', md.get('ImageDescription', {}).get('value', ''))[:110].replace('\n', ' ')
        print('%s | %dx%d | %s | %s' % (p['title'], ii['width'], ii['height'], md.get('LicenseShortName', {}).get('value', ''), desc))

if __name__ == '__main__':
    if sys.argv[1] == 'search': search(' '.join(sys.argv[2:])); sys.exit()
    if sys.argv[1] == 'search_video': search_video(' '.join(sys.argv[2:])); sys.exit()
    m = sys.argv[1]; os.makedirs(os.path.join(OUT, 'probe'), exist_ok=True)
    if m == 'photos': get_photos()
    elif m == 'clips': get_clips()
    elif m == 'voice': make_voice()
    elif m == 'voice_el': make_voice_el()
    elif m == 'el_prompt': el_prompt()
    elif m == 'part': load_timing(); render_part(int(sys.argv[3]), int(sys.argv[4]))
    elif m == 'thumb': write_thumb()
    elif m == 'probe':
        load_timing()
        for ln in LINES:
            Image.fromarray(render(ln['start'] + min(ln['dur'] * 0.7, 2.5))).resize((360, 640)).save(os.path.join(OUT, 'probe', 'l%02d.jpg' % ln['id']), quality=85)
        ims = [Image.open(os.path.join(OUT, 'probe', 'l%02d.jpg' % ln['id'])) for ln in LINES]
        sheet = Image.new('RGB', (360 * min(6, len(ims)), 640 * ((len(ims) + 5) // 6)))
        for k, im in enumerate(ims): sheet.paste(im, ((k % 6) * 360, (k // 6) * 640))
        sheet.save(os.path.join(OUT, 'sheet.jpg'), quality=85); print(os.path.join(OUT, 'sheet.jpg'))
    elif m == 'build':
        load_timing(); audio(); half = NF // 2; me = os.path.abspath(__file__)
        ps = [subprocess.Popen([sys.executable, me, 'part', PROJ, str(a), str(b)]) for a, b in [(0, half), (half, NF)]]
        for p in ps: p.wait()
        lst = os.path.join(OUT, 'list.txt')
        open(lst, 'w').write("file 'part_%05d.mp4'\nfile 'part_%05d.mp4'\n" % (0, half))
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-i', os.path.join(OUT, 'soundtrack.wav'),
                        '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11', '-c:a', 'aac', '-b:a', '192k', '-ac', '2',
                        '-ar', '48000', '-movflags', '+faststart', '-shortest', os.path.join(PROJ, OUT_NAME)], check=True)
        open(os.path.join(PROJ, 'credits.txt'), 'w').write(credits_text())
        write_thumb()
        print('built', os.path.join(PROJ, OUT_NAME), '%.1fs' % TOTAL)
