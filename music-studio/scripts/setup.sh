#!/usr/bin/env bash
# Music Studio for Claude setup. Safe to run again. Downloads ~350 MB of free instrument samples once.
set -e
H="${CLAUDE_MUSIC_HOME:-$HOME/.claude-music}"; I="$H/instruments"; mkdir -p "$I"
say(){ printf '\n[music-studio] %s\n' "$*"; }
PY=python3; command -v python3 >/dev/null || PY=python
pipi(){ $PY -m pip install -q "$@" 2>/dev/null || $PY -m pip install -q --user "$@" 2>/dev/null || $PY -m pip install -q --break-system-packages "$@"; }

if ! command -v ffmpeg >/dev/null; then
  say "installing ffmpeg"
  if command -v brew >/dev/null; then brew install ffmpeg
  elif command -v apt-get >/dev/null; then (sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg) 2>/dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg)
  elif command -v winget >/dev/null; then winget install -e --id Gyan.FFmpeg
  else pipi imageio-ffmpeg && ln -sf "$($PY -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" "$H/ffmpeg" && export PATH="$H:$PATH"; fi
fi

say "installing Python tools"
pipi numpy scipy soundfile pyloudnorm pedalboard

cd "$I"
if [ ! -d SplendidGrandPiano/Samples ]; then
  say "piano: Splendid Grand Piano (public domain, Steinway samples by AKAI)"
  git clone -q --depth 1 https://github.com/sfzinstruments/SplendidGrandPiano.git || say "piano download failed: the skill will use its built-in electric piano instead"
fi
if [ ! -d VSCO-2-CE/Percussion/Glock ]; then
  say "orchestra: VSCO 2 Community Edition (CC0) - strings, harp, flute, glockenspiel"
  rm -rf VSCO-2-CE
  if git clone -q --depth 1 --filter=blob:none --no-checkout https://github.com/sgossner/VSCO-2-CE.git; then
    cd VSCO-2-CE && git sparse-checkout init --no-cone
    printf '%s\n' "/Strings/Violin Section/susVib/" "/Strings/Harp/" "/Woodwinds/Flute/susNV/" "/Percussion/Glock/" "/*.txt" > .git/info/sparse-checkout
    git checkout -q && cd ..
  else say "orchestra download failed: the skill will use built-in synths instead"; fi
fi
if [ ! -d "VCSL/Membranophones/Struck Membranophones/Timpani 1" ]; then
  say "drums: Versilian Community Sample Library (CC0) - concert bass drums, timpani, frame drums"
  rm -rf VCSL
  if git clone -q --depth 1 --filter=blob:none --sparse https://github.com/sgossner/VCSL.git; then
    cd VCSL && git sparse-checkout set --no-cone "/Membranophones/Struck Membranophones/Bass Drum 1/" "/Membranophones/Struck Membranophones/Bass Drum 2/bassdrum_hit_*" "/Membranophones/Struck Membranophones/Bass Drum 2/bassdrum_cresc_med.wav" "/Membranophones/Struck Membranophones/Frame Drum/" "/Membranophones/Struck Membranophones/Timpani 1/Hit/" "/LICENSE" && cd ..
  else say "drum download failed: the skill will use its built-in drums instead"; fi
fi
if [ ! -f ambience/rain.wav ]; then
  say "nature sounds: rain, thunder, fire, wind, birds, crickets, stream, ocean, cafe... (CC0 / public domain field recordings)"
  mkdir -p ambience; T="$(mktemp -d)"
  if git clone -q --depth 1 --filter=blob:none --sparse https://github.com/jenius-apps/ambie.git "$T/ambie"; then
    (cd "$T/ambie" && git sparse-checkout set --no-cone "/src/AmbientSounds.Uwp/Assets/Sounds/") && cp "$T/ambie/src/AmbientSounds.Uwp/Assets/Sounds/"* ambience/
  fi
  if git clone -q --depth 1 --filter=blob:none --sparse https://github.com/rafaelmardojai/blanket.git "$T/blanket"; then
    (cd "$T/blanket" && git sparse-checkout set --no-cone "/data/resources/sounds/summer-night.ogg" "/data/resources/sounds/stream.ogg") && \
    cp "$T/blanket/data/resources/sounds/summer-night.ogg" ambience/crickets.ogg && cp "$T/blanket/data/resources/sounds/stream.ogg" ambience/stream.ogg
  fi
  rm -rf "$T"; [ -f ambience/rain.wav ] || say "nature sound download failed: music still works, just without real ambience"
fi
touch "$H/.ready"; say "ready"
