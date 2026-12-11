#!/usr/bin/env bash
# One-time setup in a fresh session: packages, Kokoro voice model, font check.
set -e
pip install --break-system-packages -q kokoro-onnx scipy opencv-python-headless pillow numpy 2>&1 | grep -v WARNING || true
mkdir -p /home/claude/kokoro && cd /home/claude/kokoro
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  [ -s $f ] || curl -sSLf -o $f https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f
done
python3 -c "from PIL import features; assert features.check('raqm'), 'Pillow needs raqm for Devanagari'"
ls /usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf /usr/share/fonts/truetype/google-fonts/ofl/anton/Anton-Regular.ttf
which ffmpeg
echo SETUP_OK
