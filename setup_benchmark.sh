#!/bin/bash
# M0 setup: install ffmpeg + Python analysis deps in WSL2, copy sample videos,
# probe video metadata. Log everything to setup.log in the project dir.
exec > "$HOME/projects/douyin-project/setup.log" 2>&1
set -x
cd ~/projects/douyin-project || exit 1

echo "=== APT: ffmpeg ==="
sudo apt-get update -qq
sudo apt-get install -y ffmpeg

echo "=== COPY VIDEOS ==="
mkdir -p data/raw data/processed data/export data/cache
cp /mnt/d/Muse/train-video/*.mp4 data/raw/
ls -la data/raw/

echo "=== PIP: analysis deps ==="
pip3 install --user --quiet opencv-python-headless scenedetect librosa 2>&1 | tail -3

echo "=== PROBE ==="
for f in data/raw/*.mp4; do
  echo "--- $f ---"
  ffprobe -v quiet -print_format json -show_format -show_streams "$f" | python3 -c "import json,sys; d=json.load(sys.stdin); s=[x for x in d['streams'] if x['codec_type']=='video'][0]; print('duration:', d['format'].get('duration'), 'size:', d['format'].get('size'), 'video:', s['codec_name'], s['width'], 'x', s['height'], 'fps:', s.get('avg_frame_rate'))"
done

echo "=== DONE ==="
