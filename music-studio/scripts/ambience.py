"""Real nature and room sounds (all CC0 or public domain) layered under the music, or on their own.

Sounds live in <instruments>/ambience/ (setup.sh downloads them). Each one is a real field recording;
short ones are stitched from random pieces with soft crossfades so a bed can run for hours with no audible loop.
"""
import glob
from pathlib import Path
import numpy as np

SR = 44100

# name people use -> file stem in the ambience folder
SOUNDS = {
    'rain': 'rain', 'thunder': 'thunder', 'storm': 'thunder',
    'fire': 'fireplace', 'fireplace': 'fireplace', 'campfire': 'fireplace',
    'wind': 'wind',
    'crickets': 'crickets', 'night': 'crickets', 'summer-night': 'crickets',
    'birds': 'birds', 'morning': 'birds',
    'stream': 'stream', 'creek': 'creek', 'river': 'stream',
    'waterfall': 'waterfall',
    'ocean': 'beach', 'waves': 'beach', 'beach': 'beach', 'sea': 'beach',
    'cafe': 'coffeeshop', 'coffee': 'coffeeshop', 'coffeeshop': 'coffeeshop',
    'jungle': 'rainforest', 'rainforest': 'rainforest', 'forest': 'rainforest',
    'underwater': 'underwater', 'city': 'citystreet', 'street': 'citystreet',
}
CREDITS = {
    'rain': 'Rain heavy 1 (rural) by jmbphilmes, freesound.org/s/200270 (CC0)',
    'thunder': 'thunder by hifijohn, freesound.org/s/242735 (CC0)',
    'fireplace': '13_Fire in fireplace.wav by 16FThumaF, freesound.org/s/499032 (CC0)',
    'wind': 'wind-noise.wav by jorge0000, freesound.org/s/361053 (CC0)',
    'crickets': 'Crickets Chirping At Night by Lisa Redfern, soundbible.com/2083 (public domain)',
    'birds': 'Spring Birds Raw (New Jersey) by hargissssound, freesound.org/s/345851 (CC0)',
    'stream': 'stream by gluckose, freesound.org/s/333987 (CC0)',
    'creek': 'Burbling Brook by hargissssound, freesound.org/s/324591 (CC0)',
    'waterfall': 'River in Icelandic nature by askeseverin, freesound.org/s/376202 (CC0)',
    'beach': 'Sea Barcelona Beach by jordir, freesound.org/s/360578 (CC0)',
    'coffeeshop': 'coffee shop ambience by C_Rogers, freesound.org/s/453074 (CC0)',
    'rainforest': 'Rain Sound and Rainforest by INNORECORDS, freesound.org/s/457447 (CC0)',
    'underwater': 'Underwater Ambience by Kinoton, freesound.org/s/393819 (CC0)',
    'citystreet': 'City park_1 by o_ciz, freesound.org/s/475513 (CC0)',
}
_cache = {}


def folder():
    from music import INS
    return INS / 'ambience'


def available():
    have = {Path(f).stem.lower() for f in glob.glob(str(folder() / '*'))}
    return sorted(n for n, st in SOUNDS.items() if st in have)


def load(name):
    stem = SOUNDS.get(name.lower().strip())
    if not stem: raise SystemExit(f"unknown sound '{name}'. Try: {', '.join(sorted(set(SOUNDS)))}")
    if stem in _cache: return _cache[stem]
    files = [f for f in glob.glob(str(folder() / '*')) if Path(f).stem.lower() == stem]
    if not files: raise SystemExit(f"'{name}' isn't installed yet: run setup.sh again")
    import subprocess, soundfile as sf, tempfile, os
    tmp = tempfile.mktemp(suffix='.wav')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', files[0], '-ar', str(SR), '-ac', '2', '-c:a', 'pcm_f32le', tmp], check=True)
    x, _ = sf.read(tmp, dtype='float32'); os.remove(tmp)
    from scipy.signal import butter, sosfilt
    x = sosfilt(butter(2, 30, 'high', fs=SR, output='sos'), x, axis=0).astype(np.float32)   # no rumble
    _cache[stem] = x
    return x


def bed(name, seconds, rng=None):
    """a seamless bed of any length: random pieces of the recording with 2 s equal-power crossfades"""
    rng = rng or np.random.default_rng(0)
    src = load(name); n = int(seconds * SR); L = len(src)
    xf = int(min(2.0, L / SR / 4) * SR)
    seg = int(min(max(4.0, L / SR * .6), 20.0) * SR)            # piece length: long enough to sound natural
    out = np.zeros((n + seg, 2), np.float32); pos = 0
    fin = np.sin(np.linspace(0, np.pi / 2, xf))[:, None]; fout = np.cos(np.linspace(0, np.pi / 2, xf))[:, None]
    while pos < n:
        a = int(rng.integers(0, max(1, L - seg)))
        piece = src[a:a + seg].copy()
        if pos > 0: piece[:xf] *= fin
        piece[-xf:] *= fout
        out[pos:pos + len(piece)] += piece
        pos += len(piece) - xf
    return out[:n]


def parse(spec):
    """'rain,fire:-14' -> [('rain', None), ('fire', -14.0)]"""
    out = []
    for part in [p for p in (spec or '').split(',') if p.strip()]:
        name, _, lvl = part.partition(':')
        out.append((name.strip(), float(lvl) if lvl else None))
    return out


def layer(music_x, spec, level_db=-15.0, seed=0):
    """mix the sounds under the music. level_db = how far below the music each sound sits (LUFS difference)."""
    from mixer import lufs
    items = parse(spec)
    if not items: return music_x
    rng = np.random.default_rng(seed)
    ml = lufs(music_x) if np.abs(music_x).max() > 0 else -20.0
    y = music_x.copy()
    for i, (name, lvl) in enumerate(items):
        b = bed(name, len(music_x) / SR, rng)
        rel = (lvl if lvl is not None else level_db) - 2 * i          # second, third sound a little lower
        b *= 10 ** ((ml + rel - lufs(b)) / 20)
        y += b
    return y


def soundscape(spec, seconds, target_lufs=-20.0, seed=0):
    """nature sounds on their own (no music), e.g. a 1-hour rain + fire video"""
    from mixer import lufs
    rng = np.random.default_rng(seed); items = parse(spec)
    y = np.zeros((int(seconds * SR), 2), np.float32)
    for i, (name, lvl) in enumerate(items):
        b = bed(name, seconds, rng)
        y += b * 10 ** ((target_lufs + (lvl if lvl is not None else -3 * i) - lufs(b)) / 20)
    f = int(min(3, seconds / 4) * SR)
    y[:f] *= np.linspace(0, 1, f)[:, None]; y[-f:] *= np.linspace(1, 0, f)[:, None]
    return y
