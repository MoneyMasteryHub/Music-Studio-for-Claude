#!/usr/bin/env python3
"""Music Studio for Claude: original instrumental music in code, on any computer (no GPU, no account).

  genres                                   list the genres and what they sound like
  make --genre lofi --minutes 3 [--key auto --bpm auto --seed N --texture auto --title "..." --out tracks/name]
                                           compose + perform + mix + master -> name.mp3 / name.wav
  master --in any_song.mp3 --genre lofi [--lufs -14]   mix-engineer master for ANY audio file (yours or another app's)
  video --audio name.mp3 --image cover.png [--out name.mp4]   still image + music -> YouTube-ready MP4
"""
import argparse, glob, json, math, os, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

SR = 44100
HOME = Path(os.environ.get('CLAUDE_MUSIC_HOME', Path.home() / '.claude-music'))
INS = Path(os.environ.get('CLAUDE_MUSIC_INSTRUMENTS', HOME / 'instruments'))
NOTE = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8, 'Ab': 8,
        'A': 9, 'A#': 10, 'Bb': 10, 'B': 11}

# ======================================================================= sampler
class Sampler:
    """Multisampled instrument from a folder of note-named audio files (e.g. 'PP C4.flac', 'Cello_A2_v1.wav')."""
    def __init__(self, pattern, octave=0, layers=None, release=.5, gain=1.0):
        self.files = {}
        for f in glob.glob(str(INS / pattern), recursive=True):
            m = re.search(r'(?<![A-Za-z])([A-G][#b]?)(-?\d)(?!\d)', Path(f).stem.replace('_', ' '))
            if not m: continue
            midi = 12 * (int(m.group(2)) + 1) + NOTE[m.group(1)] + 12 * octave
            lay = 1
            if layers:
                for i, tag in enumerate(layers):
                    if re.search(tag, Path(f).stem): lay = i + 1
            self.files.setdefault(midi, {}).setdefault(lay, []).append(f)
        self.cache, self.release, self.gain = {}, release, gain
        self.max_layer = 99
        self.nlayers = max([max(v) for v in self.files.values()] or [1])

    def ok(self): return bool(self.files)

    def _load(self, f):
        if f not in self.cache:
            import soundfile as sf
            x, sr = sf.read(f, dtype='float32', always_2d=True)
            x = x.mean(1)
            if sr != SR: x = np.interp(np.arange(0, len(x), sr / SR), np.arange(len(x)), x).astype(np.float32)
            nz = np.flatnonzero(np.abs(x) > 1e-3); x = x[nz[0]:] if len(nz) else x
            self.cache[f] = x / (np.abs(x).max() + 1e-9)
        return self.cache[f]

    def play(self, midi, vel, dur, rng):
        keys = np.array(sorted(self.files))
        k = int(keys[np.argmin(np.abs(keys - midi))])
        lay = min(self.nlayers, self.max_layer, max(1, 1 + int(vel * self.nlayers - 1e-6)))
        cands = self.files[k].get(lay) or self.files[k][min(self.files[k], key=lambda l: abs(l - lay))]
        x = self._load(cands[rng.integers(len(cands))])
        ratio = 2 ** ((midi - k) / 12)
        n = int(min(len(x) / ratio, (dur + self.release) * SR))
        if n <= 0: return np.zeros(1, np.float32)
        y = np.interp(np.arange(n) * ratio, np.arange(len(x)), x).astype(np.float32)
        hold = int(dur * SR)
        if n > hold:
            r = n - hold; y[hold:] *= np.exp(-np.linspace(0, 6, r)).astype(np.float32)
        y[-min(256, n):] *= np.linspace(1, 0, min(256, n), dtype=np.float32)
        return y * (.25 + .75 * vel) * self.gain


# ======================================================================= synths
def env(n, a=.005, d=.3, s=.6, r=.3, dur=None):
    t = np.arange(n) / SR; dur = dur if dur is not None else n / SR - r
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    rel = t > dur
    e[rel] *= np.exp(-(t[rel] - dur) / max(r / 4, 1e-4))
    return e.astype(np.float32)


def f0(m): return 440 * 2 ** ((m - 69) / 12)


def epiano(m, vel, dur, rng):
    """FM electric piano (Rhodes-like), the lo-fi / jazz workhorse."""
    n = int((dur + 1.2) * SR); t = np.arange(n) / SR; f = f0(m)
    I = (1.2 + 2.2 * vel) * np.exp(-t * 3.5)
    car = np.sin(2 * np.pi * f * t + I * np.sin(2 * np.pi * f * t))
    tine = .25 * vel * np.sin(2 * np.pi * f * 7.03 * t) * np.exp(-t * 18)
    y = (car + tine) * env(n, .002, 1.4, .25, .9, dur) * np.exp(-t * .35)
    return (y * (.3 + .7 * vel) * .55).astype(np.float32)


def pad(m, vel, dur, rng, bright=.5):
    n = int((dur + 2.5) * SR); t = np.arange(n) / SR; f = f0(m); y = np.zeros(n)
    for det in (-.11, 0, .09):                      # detuned triangle-ish voices (additive, no aliasing)
        ff = f * 2 ** (det / 12); ph = rng.uniform(0, 6.28)
        for h in range(1, 9, 2):
            if ff * h > 6000: break
            y += ((-1) ** ((h - 1) // 2)) / h ** (2 - bright) * np.sin(2 * np.pi * ff * h * t + ph * h)
    y *= .5 + .5 * np.sin(2 * np.pi * .13 * t + rng.uniform(0, 6))  # slow swell
    return (y / 6 * env(n, 1.2, 2, .85, 2.2, dur) * (.4 + .6 * vel)).astype(np.float32)


def bass(m, vel, dur, rng, kind='round'):
    n = int((dur + .4) * SR); t = np.arange(n) / SR; f = f0(m)
    y = np.sin(2 * np.pi * f * t) + .25 * np.sin(4 * np.pi * f * t) + (.12 * np.sin(6 * np.pi * f * t) if kind == 'upright' else 0)
    e = env(n, .004 if kind == 'upright' else .01, .5 if kind == 'upright' else 1.5, .3 if kind == 'upright' else .7, .15, dur)
    return (y * e * (.5 + .5 * vel) * .7).astype(np.float32)


def pluck(m, vel, dur, rng, bright=.5):
    """Karplus-Strong nylon guitar / harp-ish pluck."""
    f = f0(m); N = max(2, int(SR / f)); n = int((dur + 1.5) * SR)
    buf = (rng.uniform(-1, 1, N) * vel).astype(np.float64)
    buf = np.convolve(buf, [.5, .5], 'same') if bright < .5 else buf
    out = np.empty(n); decay = .996 + .003 * bright
    for i in range(n):
        out[i] = buf[i % N]
        buf[i % N] = decay * .5 * (buf[i % N] + buf[(i + 1) % N])
    out *= env(n, .001, 3, .4, .4, dur + .8)
    return (out * .8).astype(np.float32)


def musicbox(m, vel, dur, rng):
    n = int((dur + 2.5) * SR); t = np.arange(n) / SR; f = f0(m)
    y = np.sin(2 * np.pi * f * t + 1.1 * np.exp(-t * 6) * np.sin(2 * np.pi * f * 3.5 * t)) + .3 * np.sin(2 * np.pi * f * 4.2 * t) * np.exp(-t * 5)
    return (y * np.exp(-t * 1.6) * (.4 + .6 * vel) * .5).astype(np.float32)


# --- drums (synthesised, then made dusty by the lo-fi chain) ---
def kick(vel, rng):
    n = int(.45 * SR); t = np.arange(n) / SR
    f = 48 + 90 * np.exp(-t * 30)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7) + .3 * np.exp(-t * 200) * rng.uniform(-1, 1, n)
    return (y * vel).astype(np.float32)


def snare(vel, rng, brush=False):
    n = int(.35 * SR); t = np.arange(n) / SR
    noise = rng.uniform(-1, 1, n)
    noise = np.convolve(noise, np.ones(3) / 3, 'same')
    y = (.9 if brush else .7) * noise * np.exp(-t * (14 if brush else 22)) + (0 if brush else .5) * np.sin(2 * np.pi * 185 * t) * np.exp(-t * 30)
    return (y * vel * (.6 if brush else 1)).astype(np.float32)


def hat(vel, rng, open_=False):
    n = int((.3 if open_ else .08) * SR); t = np.arange(n) / SR
    y = rng.uniform(-1, 1, n); y = y - np.convolve(y, np.ones(4) / 4, 'same')   # crude high-pass
    return (y * np.exp(-t * (12 if open_ else 60)) * vel * .45).astype(np.float32)


def shaker(vel, rng):
    n = int(.12 * SR); t = np.arange(n) / SR
    y = rng.uniform(-1, 1, n); y = y - np.convolve(y, np.ones(6) / 6, 'same')
    return (y * np.sin(np.pi * t / t[-1]) * vel * .25).astype(np.float32)


def boom(vel, rng):        # soft cinematic low hit
    n = int(2.5 * SR); t = np.arange(n) / SR
    y = np.sin(2 * np.pi * (38 + 25 * np.exp(-t * 6)) * t) * np.exp(-t * 1.4)
    return (y * vel).astype(np.float32)


# --- textures ---
def vinyl(n, rng, amt=1.0):
    y = rng.normal(0, .004, n)
    y = np.convolve(y, np.ones(8) / 8, 'same') * 3
    clicks = rng.random(n) < 6 / SR
    y[clicks] += rng.uniform(-.25, .25, clicks.sum())
    pops = np.flatnonzero(rng.random(n) < .4 / SR)
    for p in pops: y[p:p + 40] += np.hanning(min(40, n - p)) * rng.uniform(-.4, .4)
    return (y * amt).astype(np.float32)


def rain_noise(n, rng, amt=1.0):
    from scipy.signal import butter, sosfilt
    w = rng.normal(0, 1, n)
    y = sosfilt(butter(2, [300, 3500], 'bp', fs=SR, output='sos'), w) * .05
    y *= 1 + .3 * np.sin(2 * np.pi * .05 * np.arange(n) / SR)
    drops = np.flatnonzero(rng.random(n) < 25 / SR)
    for p in drops:
        L = min(220, n - p); y[p:p + L] += np.sin(np.linspace(0, rng.uniform(30, 70), L)) * np.exp(-np.linspace(0, 6, L)) * rng.uniform(.01, .04)
    return (y * amt).astype(np.float32)


# ======================================================================= theory
QUAL = {'maj7': [0, 4, 7, 11], 'm7': [0, 3, 7, 10], '7': [0, 4, 7, 10], 'm7b5': [0, 3, 6, 10], 'maj9': [0, 4, 7, 11, 14],
        'm9': [0, 3, 7, 10, 14], 'add9': [0, 4, 7, 14], 'madd9': [0, 3, 7, 14], 'maj': [0, 4, 7], 'min': [0, 3, 7],
        'sus2': [0, 2, 7], 'sus4': [0, 5, 7], '6/9': [0, 4, 7, 9, 14], '9': [0, 4, 7, 10, 14]}
MAJ = [0, 2, 4, 5, 7, 9, 11]; MIN = [0, 2, 3, 5, 7, 8, 10]
# progressions: (scale-degree root offset in semitones, quality)
PROG = {
    'lofi':      [[(2, 'm9'), (7, '9'), (0, 'maj9'), (9, 'm7')], [(5, 'maj7'), (4, 'm7'), (2, 'm7'), (7, '7')],
                  [(0, 'maj7'), (9, 'm7'), (2, 'm9'), (7, '9')], [(5, 'maj9'), (7, '9'), (4, 'm7'), (9, 'm7')]],
    'jazz':      [[(2, 'm9'), (7, '9'), (0, 'maj9'), (0, '6/9')], [(4, 'm7'), (9, '7'), (2, 'm7'), (7, '7')],
                  [(0, 'maj7'), (9, '7'), (2, 'm9'), (7, '9')], [(5, 'maj7'), (11, 'm7b5'), (4, '7'), (9, 'm7')]],
    'calm':      [[(0, 'add9'), (5, 'maj7'), (9, 'madd9'), (7, 'sus2')], [(0, 'maj7'), (4, 'm7'), (5, 'add9'), (5, 'maj7')],
                  [(9, 'madd9'), (5, 'maj7'), (0, 'add9'), (7, 'sus4')], [(5, 'add9'), (0, 'maj7'), (7, 'sus2'), (9, 'm7')]],
    'piano':     [[(0, 'maj'), (7, 'maj'), (9, 'min'), (5, 'maj')], [(9, 'min'), (5, 'maj'), (0, 'maj'), (7, 'maj')],
                  [(0, 'add9'), (4, 'min'), (5, 'maj7'), (7, 'sus4')], [(5, 'maj'), (7, 'maj'), (4, 'min'), (9, 'min')]],
    'cinematic': [[(0, 'min'), (8, 'maj'), (3, 'maj'), (10, 'maj')], [(0, 'min'), (5, 'min'), (8, 'maj'), (7, 'maj')],
                  [(8, 'maj'), (10, 'maj'), (0, 'min'), (0, 'sus2')], [(0, 'madd9'), (10, 'maj'), (8, 'maj'), (7, 'sus4')]],
    'mystery':   [[(0, 'min'), (8, 'maj'), (5, 'min'), (7, 'maj')], [(0, 'madd9'), (3, 'maj'), (10, 'maj'), (5, 'min')],
                  [(0, 'min'), (10, 'maj'), (8, 'maj7'), (7, 'sus4')]],
    'tension':   [[(0, 'min'), (1, 'maj'), (0, 'min'), (1, 'maj')], [(0, 'min'), (5, 'min'), (1, 'maj'), (7, 'sus4')],
                  [(0, 'sus2'), (0, 'min'), (8, 'maj'), (7, 'maj')]],
    'pop':       [[(0, 'maj'), (7, 'maj'), (9, 'min'), (5, 'maj')], [(5, 'maj'), (0, 'maj'), (7, 'maj'), (9, 'min')],
                  [(9, 'min'), (5, 'maj'), (0, 'maj'), (7, 'maj')]],
    'uplift':    [[(0, 'add9'), (7, 'sus4'), (9, 'min'), (5, 'maj7')], [(5, 'add9'), (0, 'maj'), (7, 'maj'), (9, 'madd9')],
                  [(9, 'min'), (5, 'add9'), (0, 'maj'), (7, 'sus4')]],
    'quirk':     [[(0, 'maj'), (2, 'min'), (7, '7'), (0, 'maj')], [(5, 'maj'), (4, 'min'), (2, 'min'), (7, '7')]],
    'horror':    [[(0, 'min'), (1, 'min'), (0, 'min'), (6, 'min')], [(0, 'min'), (11, 'maj'), (0, 'min'), (1, 'maj')]],
    'lullaby':   [[(0, 'maj'), (5, 'maj'), (0, 'maj'), (7, 'maj')], [(0, 'maj'), (9, 'min'), (5, 'maj'), (7, 'maj')],
                  [(5, 'maj'), (0, 'maj'), (7, 'sus4'), (0, 'maj')]],
}

# ======================================================================= genres
G = {
    'lofi':      dict(desc='lo-fi hip hop beats: dusty drums, Rhodes chords, warm bass, vinyl crackle', prog='lofi', bpm=(72, 88), swing=.58,
                      chords='epiano', melody='epiano|piano', bass='round', drums='lofi', texture='vinyl', lofi=True, minor=False, lufs=-14, bars_per=2),
    'study':     dict(desc='calm focus music: soft piano + gentle beat, steady, nothing distracting', prog='lofi', bpm=(70, 80), swing=.55,
                      chords='epiano', melody='piano', bass='round', drums='soft', texture='vinyl', lofi=True, minor=False, lufs=-15, bars_per=2, sparse=.6),
    'sleep':     dict(desc='deep sleep music: slow pads, very soft piano, no beat', prog='calm', bpm=(50, 58), swing=.5,
                      chords='pad', melody='piano', bass=None, drums=None, texture='none', lofi=False, minor=False, lufs=-20, bars_per=1, sparse=.35),
    'reading':   dict(desc='reading music: gentle piano over warm pads', prog='calm', bpm=(60, 70), swing=.5,
                      chords='pad', melody='piano', bass=None, drums=None, texture='none', lofi=False, minor=False, lufs=-17, bars_per=1, sparse=.6),
    'meditation':dict(desc='meditation: long drones, slow bell tones, breathing space', prog='calm', bpm=(48, 56), swing=.5,
                      chords='pad', melody='piano', bass='drone', drums=None, texture='none', lofi=False, minor=False, lufs=-20, bars_per=1, sparse=.25),
    'piano':     dict(desc='emotional solo piano: flowing arpeggios and a singing melody', prog='piano', bpm=(66, 80), swing=.5,
                      chords='piano_arp', melody='piano', bass=None, drums=None, texture='none', lofi=False, minor=False, lufs=-16, bars_per=1),
    'cinematic': dict(desc='cinematic: piano ostinato, rising strings, deep booms', prog='cinematic', bpm=(70, 84), swing=.5,
                      chords='strings', melody='piano_ostinato', bass='drone', drums='cinematic', texture='none', lofi=False, minor=True, lufs=-14, bars_per=1),
    'jazz':      dict(desc='jazz cafe: Rhodes, walking upright bass, brushed drums', prog='jazz', bpm=(92, 112), swing=.64,
                      chords='epiano', melody='piano', bass='walking', drums='brush', texture='cafe', lofi=False, minor=False, lufs=-15, bars_per=1),
    'ambient':   dict(desc='chill ambient: shimmering pads, slow Rhodes arpeggios, soft pulse', prog='calm', bpm=(64, 74), swing=.5,
                      chords='pad', melody='epiano_arp', bass='round', drums='pulse', texture='rain', lofi=False, minor=False, lufs=-16, bars_per=1, sparse=.5),
    'musicbox':  dict(desc='music box lullaby: tinkling melody, soft pad, 3/4 time', prog='lullaby', bpm=(66, 76), swing=.5,
                      chords='pad', melody='musicbox', bass=None, drums=None, texture='none', lofi=False, minor=False, lufs=-17, bars_per=1, beats=3),
    # ---- moods for scoring videos, films and animations ----
    'documentary': dict(desc='documentary / mystery: curious pizzicato, low strings, ticking pulse', prog='mystery', bpm=(88, 96), swing=.5,
                      chords='strings_low', melody='pizz', bass='drone', drums='tick', texture='none', lofi=False, minor=True, lufs=-16, bars_per=1),
    'suspense':  dict(desc='suspense / tension: dark drone, pulsing low strings, heartbeat', prog='tension', bpm=(92, 100), swing=.5,
                      chords='strings', melody='pulse', bass='drone', drums='heartbeat', texture='none', lofi=False, minor=True, lufs=-16, bars_per=1),
    'epic':      dict(desc='epic / action: big strings, brass swells, taiko drums', prog='cinematic', bpm=(84, 92), swing=.5,
                      chords='strings', melody='brass', bass='drone', drums='taiko', texture='none', lofi=False, minor=True, lufs=-14, bars_per=1),
    'emotional': dict(desc='emotional / sad: slow piano over soft strings', prog='calm', bpm=(64, 72), swing=.5,
                      chords='strings', melody='piano', bass='round', drums=None, texture='none', lofi=False, minor=False, lufs=-16, bars_per=1, sparse=.8),
    'inspiring': dict(desc='inspiring / uplifting: flowing piano, rising strings, gentle drive', prog='uplift', bpm=(84, 96), swing=.5,
                      chords='piano_arp', melody='strings_line', bass='round', drums='build', texture='none', lofi=False, minor=False, lufs=-15, bars_per=1),
    'upbeat':    dict(desc='upbeat / vlog: bright plucks, bouncy bass, claps and hats', prog='pop', bpm=(110, 122), swing=.5,
                      chords='pluck', melody='bell', bass='eighths', drums='pop', texture='none', lofi=False, minor=False, lufs=-14, bars_per=1),
    'corporate': dict(desc='corporate / tech: clean piano stabs, steady pulse, positive', prog='pop', bpm=(100, 110), swing=.5,
                      chords='piano_stab', melody='bell', bass='eighths', drums='pop', texture='none', lofi=False, minor=False, lufs=-14, bars_per=1),
    'quirky':    dict(desc='quirky / comedy: bouncy pizzicato, glockenspiel, playful bass', prog='quirk', bpm=(104, 116), swing=.56,
                      chords='pizz_chords', melody='pizz', bass='bounce', drums='tick', texture='none', lofi=False, minor=False, lufs=-15, bars_per=1),
    'horror':    dict(desc='dark / horror: dissonant drones, distant pings, deep hits', prog='horror', bpm=(56, 64), swing=.5,
                      chords='cluster', melody='pings', bass='drone', drums='boomsparse', texture='none', lofi=False, minor=True, lufs=-18, bars_per=1),
}
SCORE_MOODS = ('documentary', 'suspense', 'epic', 'emotional', 'inspiring', 'upbeat', 'corporate', 'quirky', 'horror')


# ======================================================================= composer
class Song:
    def __init__(self, genre, seconds, key=None, bpm=None, seed=1, energy=None, cue=False, palette='orchestral'):
        self.g = G[genre]; self.genre = genre; self.r = np.random.default_rng(seed); self.seed = seed
        self.energy = .6 if energy is None else float(energy); self.cue = cue; self.palette = palette
        self.beats = self.g.get('beats', 4)
        self.bpm = bpm or int(self.r.integers(*self.g['bpm']))
        self.key = NOTE[key] if key else int(self.r.integers(0, 12))
        self.minor = self.g['minor']
        self.spb = 60 / self.bpm; self.bar = self.spb * self.beats
        self.nbars = max(1 if cue else 4, int(math.ceil(seconds / self.bar)) if cue else int(round(seconds / self.bar)))
        self.N = int((self.nbars * self.bar + 6) * SR)
        self.tracks = {}; self.kicks = []; self.mix_report = {}

    # ---------- helpers
    def add(self, name, x, t, gain=1.0, pan=0.0):
        if name not in self.tracks: self.tracks[name] = np.zeros((self.N, 2), np.float32)
        s = int(t * SR)
        if s < 0: x = x[-s:]; s = 0
        e = min(self.N, s + len(x))
        if e <= s: return
        l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
        self.tracks[name][s:e, 0] += x[:e - s] * gain * l * 1.414
        self.tracks[name][s:e, 1] += x[:e - s] * gain * r * 1.414

    def human(self, t, amt=.012): return t + self.r.normal(0, amt)

    def swing(self, beat_pos):  # beat_pos in beats; delays off-beat 8ths
        whole, frac = divmod(beat_pos, 1)
        if abs(frac - .5) < 1e-6: frac = self.g['swing']
        return (whole + frac) * self.spb

    def voicing(self, root, qual, prev=None, center=60):
        notes = [root + i for i in QUAL[qual]]
        best = None
        for inv in range(len(notes)):
            v = sorted(n + 12 * ((center - n + 6) // 12) for n in notes)
            v = sorted(v[inv:] + [n + 12 for n in v[:inv]])
            v = [n - 12 * ((v[0] - (center - 7)) // 12) for n in v]
            cost = sum(abs(a - b) for a, b in zip(v, prev)) if prev and len(prev) == len(v) else abs(np.mean(v) - center)
            if best is None or cost < best[0]: best = (cost, v)
        return best[1]

    # ---------- arrangement
    def plan(self):
        """sections of 8 bars: intro / A / B / A / ... / outro, with a progression per section."""
        progs = PROG[self.g['prog']]; order = self.r.permutation(len(progs))
        secs, b = [], 0
        names = (['A', 'B', 'A2', 'C'] * 50) if self.cue else (['intro'] + ['A', 'B', 'A2', 'C'] * 50)
        i = 0
        while b < self.nbars:
            L = 4 if i == 0 and not self.cue else 8
            L = min(L, self.nbars - b)
            name = names[i] if (b + L < self.nbars or self.cue) else 'outro'
            secs.append(dict(name=name, start=b, bars=L, prog=progs[order[(0 if name in ('intro', 'A', 'A2', 'outro') else 1 + i) % len(progs)]]))
            b += L; i += 1
        return secs

    def chord_at(self, sec, bar):
        prog = sec['prog']; per = self.g.get('bars_per', 1)
        deg, q = prog[(bar // per) % len(prog)]
        if self.minor and q in ('maj', 'min'): pass
        return self.key + 48 + deg, q

    # ---------- render
    def render(self):
        g, r = self.g, self.r
        I = instruments()
        piano = I['piano']; strings = I['strings']; harp = I['harp']; flute = I['flute']; glock = I['glock']
        piano.max_layer = 2 if self.genre in SOFT else 3          # calm genres: only the soft (pp / mp) piano recordings
        play = lambda inst, m, v, d: (inst.play(m, v, d, r) if isinstance(inst, Sampler) and inst.ok() else epiano(m, v, d, r))
        secs = self.plan(); prev = None
        motif = self.make_motif()
        for sec in secs:
            for bb in range(sec['bars']):
                bar = sec['start'] + bb; t0 = bar * self.bar
                root, q = self.chord_at(sec, bb)
                v = self.voicing(root, q, prev, 60 if g['chords'] != 'pad' else 57); prev = v
                intro, outro = sec['name'] == 'intro', sec['name'] == 'outro'
                fade = 1 - .6 * (bb / max(1, sec['bars'])) if outro else (.7 if intro else 1)
                fade *= .55 + .45 * self.energy if self.cue else 1
                # chords
                ch = g['chords']
                modern = self.palette == 'modern'
                if modern and ch in ('strings', 'strings_low'): ch = 'pad'
                if modern and ch == 'pizz_chords': ch = 'pluck'
                if ch == 'epiano':
                    pat = [0, 2.5] if self.beats == 4 and g['drums'] in ('lofi', 'soft') else [0]
                    for p in pat:
                        for k, m in enumerate(v):
                            self.add('chords', epiano(m, .35 + r.uniform(-.05, .05), self.bar - p * self.spb - .1, r), self.human(t0 + self.swing(p) + k * .012), .45 * fade, -.15 + .1 * k)
                elif ch == 'pad':
                    for m in v: self.add('chords', pad(m, .5, self.bar + .2, r), t0, .55 * fade, r.uniform(-.5, .5))
                elif ch == 'strings':
                    for k, m in enumerate(v[:4]):
                        inst = strings if strings.ok() else None
                        x = inst.play(m, .45, self.bar + .3, r) if inst else pad(m, .5, self.bar, r)
                        self.add('chords', x, t0 - .05, .5 * fade, -.4 + .27 * k)
                if self.genre in ('sleep', 'reading', 'study') and not intro and I['piano'].ok():
                    steps = 4 if self.genre == 'sleep' else 8
                    for s_ in range(steps):
                        if self.genre == 'study' and r.random() < .4: continue
                        m = ([v[0] - 12] + v)[s_ % (len(v) + 1)]
                        self.add('chords', I['piano'].play(m, .28, self.spb * 2, r), self.human(t0 + s_ * self.bar / steps, .01), .5 * fade, -.25)
                if ch == 'strings_low':
                    for k, m in enumerate(v[:3]):
                        x = strings.play(m - 12, .4, self.bar + .4, r) if strings.ok() else pad(m - 12, .5, self.bar, r, .3)
                        self.add('chords', x, t0 - .05, .5 * fade, -.35 + .35 * k)
                elif ch == 'cluster':
                    for m in v[:3] + [v[0] + 1]:
                        self.add('chords', pad(m - 12, .5, self.bar + .5, r, .25), t0, .45 * fade, r.uniform(-.6, .6))
                elif ch == 'pluck':
                    for s_ in range(8):
                        if s_ in (3, 7) and r.random() < .5: continue
                        for m in v[:3]: self.add('chords', pluck(m + 12, .5, self.spb * .4, r, .8), self.human(t0 + s_ * self.spb / 2, .004), .28 * fade, -.4 + .4 * (m % 3))
                elif ch == 'piano_stab':
                    for p_ in (0, 1.5, 2.5):
                        for m in v: self.add('chords', play(piano, m, .38, self.spb * .7), self.human(t0 + p_ * self.spb, .005), .45 * fade, -.1)
                elif ch == 'pizz_chords':
                    for p_ in (0, 2):
                        for m in v[:3]: self.add('chords', pluck(m - 12, .55, self.spb * .5, r, .3), self.human(t0 + self.swing(p_), .006), .4 * fade, -.3 + .3 * (m % 3))
                if ch == 'piano_arp':
                    arp = v + [v[1] + 12, v[2] + 12] if len(v) >= 3 else v
                    steps = 8 if self.beats == 4 else 6
                    for s in range(steps):
                        m = ([root - 12] + arp)[s % (len(arp) + 1)]
                        self.add('chords', play(piano, m, .26 + .06 * (s == 0), self.spb * 1.5), self.human(t0 + s * self.bar / steps, .006), .7 * fade, -.2)
                # bass
                bk = g['bass']
                if bk == 'round' and not intro:
                    self.add('bass', bass(root - 12, .7, self.bar * .9, r), t0, .8 * fade)
                    if self.beats == 4 and r.random() < .5: self.add('bass', bass(root - 12 + 7, .5, self.spb * .8, r), t0 + self.swing(2.5), .55 * fade)
                elif bk == 'walking' and not intro:
                    walk = [root - 12, root - 12 + QUAL[q][1], root - 12 + 7, root - 12 + (10 if '7' in q or '9' in q else 9)]
                    for s, m in enumerate(walk[:self.beats]):
                        self.add('bass', bass(m, .65, self.spb * .9, r, 'upright'), self.human(t0 + s * self.spb, .008), .9 * fade)
                elif bk == 'eighths' and not intro:
                    for s_ in range(8):
                        m = root - 12 + (7 if s_ in (6,) else 0)
                        self.add('bass', bass(m, .6 + .15 * (s_ % 2 == 0), self.spb * .42, r), t0 + s_ * self.spb / 2, .7 * fade)
                elif bk == 'bounce' and not intro:
                    for p_, iv in ((0, 0), (1, 7), (2, 12), (3, 7)):
                        self.add('bass', bass(root - 12 + iv, .6, self.spb * .35, r, 'upright'), t0 + self.swing(p_), .75 * fade)
                elif bk == 'drone' and bb % 2 == 0:
                    self.add('bass', pad(root - 24, .6, self.bar * 2, r, .2), t0, .7 * fade)
                # gentle harp arpeggio layer (meditation / music box / sleep / ambient)
                if self.genre in ('meditation', 'musicbox', 'sleep', 'ambient') and not intro and I['harp'].ok() and r.random() < .7:
                    for s_, m in enumerate(v[:4]):
                        self.add('harp', I['harp'].play(m + (12 if self.genre == 'musicbox' else 0), .35, self.spb * 2, r),
                                 self.human(t0 + s_ * self.bar / 4, .01), .35 * fade, -.5 + .33 * s_)
                # melody
                if not (self.cue and self.energy < .25): self.melody(sec, bb, t0, v, root, q, motif, fade, I)
                # drums
                if g['drums'] and not intro and not (outro and bb >= sec['bars'] - 2) and not (self.cue and self.energy < .3):
                    self.drums(t0, sec, bb, fade)
        return self.mix()

    def make_motif(self):
        r = self.r
        if self.beats == 3: rhythm = [[0, 1.5], [1, 1], [2, 1]]
        else:
            rhythm = [[0, 1], [1.5, .5], [2, 1.5], [3.5, .5]] if self.g['swing'] > .5 else [[0, 1.5], [1.5, .5], [2, 2]]
        steps = [0] + [int(x) for x in r.choice([-2, -1, 1, 2, 2, -1, 3, -3], len(rhythm) - 1)]
        return dict(rhythm=rhythm, steps=steps, seq=int(r.choice([-2, 2, 3, -3])))

    def melody(self, sec, bb, t0, v, root, q, motif, fade, I):
        g, r = self.g, self.r; mk = g['melody']
        if sec['name'] in ('intro',) and mk not in ('piano_ostinato',): return
        scale = [(self.key + s) % 12 for s in (MIN if self.minor else MAJ)]
        if mk == 'piano_ostinato':
            for s in range(8):
                m = v[[0, 1, 2, 1][s % 4]] + 12
                self.add('melody', I['piano'].play(m, .4, self.spb * .6, r) if I['piano'].ok() else epiano(m, .4, .3, r), t0 + s * self.spb / 2, .5 * fade, .25)
            if sec['name'] in ('B', 'C') and bb % 2 == 0:
                top = v[-1] + 12
                x = I['strings'].play(top, .5, self.bar * 2, r) if I['strings'].ok() else pad(top, .5, self.bar * 2, r)
                self.add('melody', x, t0, .45 * fade, -.2)
            return
        if mk == 'pizz':
            pattern = [0, 2, 1, 2, 0, 2, 3, 2] if self.genre != 'quirky' else [0, 1, 2, 1, 3, 2, 1, 2]
            for s_ in range(8):
                if self.genre == 'quirky' and s_ % 2 and r.random() < .35: continue
                m = (v + [v[0] + 12])[pattern[s_] % (len(v) + 1)] + (0 if self.genre == 'documentary' else 12)
                if self.palette == 'modern': x = epiano(m, .4, self.spb * .4, r)
                else: x = pluck(m, .6 + .15 * (s_ % 4 == 0), self.spb * .35, r, .45)
                self.add('melody', x, self.human(t0 + self.swing(s_ / 2), .004), .45 * fade, .15 if s_ % 2 else -.15)
            if self.genre == 'quirky' and I['glock'].ok() and bb % 2 == 1:
                self.add('melody', I['glock'].play(v[-1] + 24, .4, self.spb, r), t0 + self.swing(3.5), .3 * fade, .3)
            return
        if mk == 'pulse':
            for s_ in range(8):
                m = root - 12 + (0 if s_ % 4 != 3 else 7)
                x = I['strings'].play(m, .45, self.spb * .35, r) if I['strings'].ok() and self.palette != 'modern' else pluck(m + 24, .55, self.spb * .3, r, .35)
                self.add('melody', x, self.human(t0 + s_ * self.spb / 2, .003), .5 * fade, -.1 if s_ % 2 else .1)
            if bb % 2 == 0:        # a high held string line over the pulse: the tension you hear, not just feel
                top = v[-1] + 12 + (1 if bb % 8 == 6 else 0)
                hi = I['strings'].play(top, .45, self.bar * 2, r) if I['strings'].ok() and self.palette != 'modern' else pad(top, .45, self.bar * 2, r, .6)
                self.add('melody', hi, t0, .32 * fade, .25)
            return
        if mk == 'brass':
            top = v[-1] + (0 if v[-1] > 64 else 12)
            self.add('melody', pad(top, .7, self.bar * .95, r, .9), t0, .55 * fade, 0)
            self.add('melody', pad(top - 12, .6, self.bar * .95, r, .9), t0, .45 * fade, 0)
            if I['strings'].ok() and self.palette != 'modern':
                self.add('melody', I['strings'].play(top + 12, .5, self.bar, r), t0, .35 * fade, .2)
            return
        if mk == 'pings':
            for _ in range(int(r.integers(1, 3))):
                m = int(r.choice(v)) + 24 + int(r.choice([0, 1, 6]))
                x = I['glock'].play(m, .3, 1.5, r) if I['glock'].ok() else musicbox(m, .3, 1.5, r)
                self.add('melody', x, t0 + r.uniform(0, self.bar), .25 * fade, r.uniform(-.8, .8))
            return
        if mk == 'epiano_arp':
            for s in range(8):
                if r.random() < .25: continue
                m = (v + [v[0] + 12])[s % (len(v) + 1)] + 12
                self.add('melody', epiano(m, .3, self.spb, r), t0 + s * self.spb / 2, .35 * fade, r.uniform(-.6, .6))
            return
        if r.random() > g.get('sparse', 1.0) and sec['name'] not in ('A', 'A2'): return
        inst_name = 'piano' if mk.startswith('piano') or mk == 'epiano|piano' and r.random() < .5 else mk.split('|')[0]
        if mk == 'bell': inst_name = 'musicbox'
        if mk == 'strings_line': inst_name = 'strings' if self.palette != 'modern' else 'epiano'
        if self.palette == 'modern' and inst_name == 'piano': inst_name = 'epiano'
        if sec['name'] == 'B' and g['prog'] in ('calm', 'piano') and I['flute'].ok() and self.genre in ('reading', 'piano'): inst_name = 'flute' if bb % 4 == 0 else inst_name
        # 4-bar phrase: statement, sequence (moved up/down), variation, cadence on a long chord tone
        base = max(v) + (12 if mk in ('musicbox',) else 0)
        scale_notes = [c for c in range(base - 9, base + 10) if c % 12 in scale]
        snap = lambda n: min(scale_notes, key=lambda c: abs(c - n))
        p = bb % 4
        rhythm, steps = motif['rhythm'], list(motif['steps'])
        if sec['name'] in ('B', 'C'): steps = [-x for x in steps]
        if p == 1: shift = motif['seq']
        elif p == 2: shift = 0; steps = steps[::-1]
        else: shift = 0
        if p == 3:
            rhythm = [[0, 1], [1, self.beats - 1]] if self.beats == 4 else [[0, 1], [1, 2]]
            target = min(v, key=lambda n: abs(n + 12 - base)) + 12
            notes = [snap(target + 2), target]
        else:
            start = snap(min(v, key=lambda n: abs(n + 12 - base)) + 12 + shift)
            notes, cur = [], start
            for st in steps[:len(rhythm)]:
                cur = snap(cur + st); notes.append(cur)
        for (pos, ln), cur in zip(rhythm, notes):
            dur = ln * self.spb * 1.05
            vel = (.32 if self.genre in SOFT else .4) + .08 * (pos == 0) + (.04 if p == 1 else 0) + r.uniform(-.03, .03)
            if inst_name == 'musicbox': x = I['glock'].play(cur + 12, vel * .8, dur, r) if I['glock'].ok() else musicbox(cur + 12, vel, dur, r)
            elif inst_name == 'flute' and I['flute'].ok(): x = I['flute'].play(cur, vel, dur, r)
            elif inst_name == 'strings' and I['strings'].ok(): x = I['strings'].play(cur, vel + .1, dur * 1.2, r)
            elif inst_name == 'epiano': x = epiano(cur, vel, dur, r)
            else: x = I['piano'].play(cur, vel, dur, r) if I['piano'].ok() else epiano(cur, vel, dur, r)
            self.add('melody', x, self.human(t0 + self.swing(pos)), (.55 if inst_name != 'musicbox' else .5) * fade, .2)

    def drums(self, t0, sec, bb, fade):
        r, kind = self.r, self.g['drums']; S = self.swing
        if kind in ('lofi', 'soft'):
            k = .9 if kind == 'lofi' else .55
            pat = [0, 2.5] if bb % 2 == 0 else [0, 1.75, 2.5]
            for p in pat:
                tk = self.human(t0 + S(p), .006); self.kicks.append(tk); self.add('drums', kick(k * r.uniform(.85, 1), r), tk, .9 * fade)
            for p in (1, 3): self.add('drums', snare(k * r.uniform(.8, 1), r), self.human(t0 + S(p), .01), .55 * fade, .05)
            for s in range(8):
                if kind == 'soft' and s % 2: continue
                self.add('drums', hat(r.uniform(.35, .6) * (1 if s % 2 == 0 else .55), r), self.human(t0 + S(s / 2), .008), .32 * fade, .3)
        elif kind == 'brush':
            for p in range(self.beats):
                self.add('drums', snare(.3, r, brush=True), self.human(t0 + p * self.spb, .01), .3 * fade, .1)
                self.add('drums', hat(.4, r), self.human(t0 + S(p + .5), .01), .2 * fade, .35)
            self.add('drums', kick(.45, r), t0, .5 * fade)
        elif kind == 'pulse':
            for p in range(self.beats): self.add('drums', shaker(.4, r), t0 + p * self.spb, .3 * fade, .3)
            if bb % 2 == 0: self.add('drums', kick(.35, r), t0, .6 * fade)
        elif kind == 'tick':
            for s_ in range(8):
                self.add('drums', hat(.35 if s_ % 2 else .5, r), self.human(t0 + S(s_ / 2), .004), .3 * fade, .25)
            if self.energy > .55 and bb % 2 == 0: self.add('drums', kick(.4, r), t0, .5 * fade)
        elif kind == 'heartbeat':
            # one heartbeat per bar when calm, two per bar when the tension rises (beats stay in time with the music)
            for p_ in ((0, 2) if self.energy > .6 else (0,)):
                self.add('drums', heartbeat(.9, r), self.human(t0 + p_ * self.spb, .003), .9 * fade)
        elif kind == 'taiko':
            # epic ensemble: big concert bass drum on the one, timpani and frame drums driving the pattern
            self.add('drums', big_drum(1.0, r), t0, .85 * fade)
            pat = (1.5, 2, 2.5, 3, 3.25, 3.5, 3.75) if self.energy > .85 else ((1.5, 2, 2.5, 3, 3.5) if self.energy > .6 else (2,))
            for p_ in pat:
                k = 'timp' if p_ in (2, 3) else 'frame'
                self.add('drums', big_drum(.8 if p_ % 1 == 0 else .55, r, k), self.human(t0 + p_ * self.spb, .006), .6 * fade, r.uniform(-.4, .4))
            if self.energy > .6: self.add('drums', big_drum(.7, r, 'bd_mid'), t0 + 2 * self.spb, .55 * fade)
        elif kind == 'pop':
            for p_ in range(4): self.kicks.append(t0 + p_ * self.spb); self.add('drums', kick(.85, r), t0 + p_ * self.spb, .8 * fade)
            for p_ in (1, 3): self.add('drums', snare(.8, r), self.human(t0 + p_ * self.spb, .004), .55 * fade)
            for s_ in range(8): self.add('drums', hat(.6 if s_ % 2 else .35, r), t0 + s_ * self.spb / 2, .35 * fade, .3)
        elif kind == 'build':
            for s_ in range(8): self.add('drums', shaker(.5, r), t0 + s_ * self.spb / 2, .3 * fade, .3)
            if self.energy > .55: self.add('drums', kick(.6, r), t0, .6 * fade); self.add('drums', kick(.45, r), t0 + 2 * self.spb, .5 * fade)
        elif kind == 'boomsparse' and bb % 4 == 0:
            self.add('drums', big_drum(.7, r, 'bd_mid'), t0 + r.uniform(0, self.bar / 2), .6 * fade)
        elif kind == 'cinematic' and sec['name'] in ('B', 'C', 'A2') and bb % 2 == 0:
            self.add('drums', big_drum(.8, r, 'timp'), t0, .7 * fade)

    # ---------- mix
    def mix(self):
        """hand the separate parts to the mix engineer (mixer.py), then fade in/out"""
        from pedalboard import Pedalboard, LowpassFilter, HighpassFilter, Compressor, Chorus, Distortion, Gain
        import mixer
        g, r, n = self.g, self.r, self.N
        stems = dict(self.tracks)
        if 'drums' in stems and g['lofi']:      # dusty lo-fi drums before the mix
            stems['drums'] = Pedalboard([HighpassFilter(40), LowpassFilter(4800), Distortion(1.5), Gain(-5)])(stems['drums'].T, SR).T
        tex = g['texture']
        if tex == 'vinyl': t = vinyl(n, r, 1.0); stems['texture'] = np.stack([t, np.roll(t, 37)], 1)
        if tex == 'rain': t = rain_noise(n, r, 1.0); stems['texture'] = np.stack([t, np.roll(t, 911)], 1)
        def color(out):
            if not g['lofi']: return out
            out = Pedalboard([LowpassFilter(10500), Chorus(rate_hz=.3, depth=.06, centre_delay_ms=6, feedback=0, mix=.15)])(out.T, SR).T
            tt = np.arange(len(out)) + 18 * np.sin(2 * np.pi * .45 * np.arange(len(out)) / SR) + 6 * np.sin(2 * np.pi * 3.1 * np.arange(len(out)) / SR)
            return np.stack([np.interp(tt, np.arange(len(out)), out[:, c]) for c in (0, 1)], 1).astype(np.float32)
        out, self.mix_report = mixer.mix_stems(stems, self.genre, kicks=self.kicks if g['drums'] in ('lofi', 'soft', 'pop') else None, color=color)
        if self.cue: return out
        fi, fo = int(3 * SR), int(6 * SR)
        out[:fi] *= np.linspace(0, 1, fi)[:, None]
        end = int((self.nbars * self.bar + 5) * SR); out = out[:end]
        out[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
        return out


SOFT = ('sleep', 'reading', 'meditation', 'piano', 'musicbox', 'study', 'ambient', 'emotional')


_I = None
# ---------------------------------------------------------------- real drums (VCSL, CC0)
VC = 'VCSL/Membranophones/Struck Membranophones/'
PERC_SETS = dict(bd_soft=['Bass Drum 2/bassdrum_hit_pp*', 'Bass Drum 2/bassdrum_hit_mp*'],
                 bd_mid=['Bass Drum 2/bassdrum_hit_mf*', 'Bass Drum 1/BDrumNew_hit_v5*'],
                 bd_hard=['Bass Drum 2/bassdrum_hit_f.wav', 'Bass Drum 2/bassdrum_hit_ff.wav', 'Bass Drum 1/BDrumNew_hit_v7*'],
                 timp=['Timpani 1/Hit/Timpani[12]_Hit_v[34]*'],
                 frame=['Frame Drum/HDrumL_Hit_v*'], frame_muted=['Frame Drum/HDrumL_HitMuted*', 'Frame Drum/HDrumS_HitMuted*'],
                 roll=['Bass Drum 2/bassdrum_cresc_med.wav'])
_PERC = {}


def perc(name, rng):
    """one recorded hit (mono, 44.1 kHz) picked at random from a set, or None if the drums aren't installed"""
    if name not in _PERC:
        import soundfile as sf
        files = sorted(f for pat in PERC_SETS[name] for f in glob.glob(str(INS / (VC + pat))))
        hits = []
        for f in files:
            x, sr = sf.read(f, dtype='float32', always_2d=True); x = x.mean(1)
            if sr != SR: x = np.interp(np.arange(int(len(x) * SR / sr)) * sr / SR, np.arange(len(x)), x).astype(np.float32)
            i = int(np.argmax(np.abs(x) > np.abs(x).max() * .05)); x = x[max(0, i - 40):]       # trim silence before the hit
            hits.append(x / (np.abs(x).max() + 1e-9))
        _PERC[name] = hits
    h = _PERC[name]
    return h[int(rng.integers(len(h)))] if h else None


def lowpass(x, hz, order=4):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(order, hz, 'low', fs=SR, output='sos'), x).astype(np.float32)


def heartbeat(vel, rng):
    """lub-dub: a soft concert bass drum, pitched down and filtered so only the chest thump is left"""
    def thump(v):
        x = perc('bd_soft', rng)
        if x is None: x = kick(v, rng)
        x = np.interp(np.arange(int(len(x) * 1.12)) / 1.12, np.arange(len(x)), x)[:int(.9 * SR)]   # about 2 semitones lower
        x = lowpass(x, 190); x = np.tanh(x * 2.6) / np.tanh(2.6)                                     # rounded, felt more than heard
        from scipy.signal import butter, sosfilt
        x = sosfilt(butter(2, 48, 'high', fs=SR, output='sos'), x)            # drop the rumble phones can't play
        x = x + sosfilt(butter(2, [65, 110], 'band', fs=SR, output='sos'), x) * 1.5   # keep the audible 'thud'
        return (x / (np.abs(x).max() + 1e-9) * v * np.exp(-np.arange(len(x)) / SR * 4.5)).astype(np.float32)
    lub, dub = thump(vel), thump(vel * .62)
    gap = int(rng.uniform(.27, .31) * SR)
    y = np.zeros(gap + len(dub), np.float32); y[:len(lub)] += lub; y[gap:] += dub
    return y


def big_drum(vel, rng, kind='bd_hard'):
    x = perc(kind, rng)
    if x is None: return boom(vel, rng)
    from scipy.signal import butter, sosfilt
    x = sosfilt(butter(2, 45, 'high', fs=SR, output='sos'), x)
    x = x - .35 * sosfilt(butter(2, [150, 400], 'band', fs=SR, output='sos'), x)      # less 'boxy' mud
    return (x / (np.abs(x).max() + 1e-9) * vel).astype(np.float32)


def instruments():
    global _I
    if _I is None:
        _I = dict(piano=Sampler('SplendidGrandPiano/Samples/*.flac', 0, ['^PP', '^Mp', '^M[Ff]', '^FF'], release=.8),
                  strings=Sampler('VSCO-2-CE/Strings/Violin Section/susVib/*.wav', 1, ['v1', 'v2'], release=1.2, gain=.8),
                  harp=Sampler('VSCO-2-CE/Strings/Harp/*.wav', 0, release=1.5),
                  flute=Sampler('VSCO-2-CE/Woodwinds/Flute/susNV/*.wav', 1, ['v1', 'v2', 'v3'], release=.6, gain=.7),
                  glock=Sampler('VSCO-2-CE/Percussion/Glock/*.wav', 1, release=1.5, gain=.6))
    return _I


# ======================================================================= master
def lufs(x):
    import pyloudnorm as pl
    return pl.Meter(SR).integrated_loudness(x)


def true_peak(x):
    from scipy.signal import resample_poly
    return 20 * np.log10(np.abs(resample_poly(x, 4, 1, axis=0)).max() + 1e-12)


def master(x, target, genre='lofi'):
    import mixer
    return mixer.master(x, genre, target)


# ======================================================================= commands
def cmd_genres(a):
    for k, v in G.items(): print(f"{k:11s} {v['bpm'][0]}-{v['bpm'][1]} BPM  {v['desc']}")


def render_piece(genre, seconds, key, bpm, seed):
    s = Song(genre, seconds, key, bpm, seed)
    x = s.render()
    y, mrep = master(x, G[genre]['lufs'], genre)
    s.report = dict(mix=s.mix_report, master=mrep)
    return y, s


def cmd_make(a):
    import soundfile as sf
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    total = a.minutes * 60
    seed = a.seed if a.seed is not None else int.from_bytes(os.urandom(3), 'little')
    key = None if a.key == 'auto' else a.key; bpm = None if a.bpm == 'auto' else int(a.bpm)
    if total <= 300:
        x, s = render_piece(a.genre, total, key, bpm, seed)
        sf.write(str(out) + '.wav', x, SR, subtype='PCM_24'); info = dict(key=s.key, bpm=s.bpm, report=s.report)
    else:   # long mixes: a new piece every 3-5 minutes in related keys, crossfaded
        tmp = Path(tempfile.mkdtemp()); parts = []; t = 0; i = 0
        r = np.random.default_rng(seed); k0 = NOTE[key] if key else int(r.integers(0, 12))
        names = list(NOTE)[::-1]
        while t < total - 1:
            L = min(total - t, float(r.uniform(180, 300)))
            if total - t - L < 90: L = total - t
            kk = [k0, (k0 + 5) % 12, (k0 + 7) % 12, (k0 + 9) % 12][i % 4]
            kname = next(n for n in NOTE if NOTE[n] == kk)
            x, s = render_piece(a.genre, L + 8, kname, bpm, seed + 1000 * i)
            p = tmp / f'p{i:03d}.wav'; sf.write(p, x, SR, subtype='PCM_16'); parts.append(p)
            print(f'  piece {i + 1}: {L / 60:.1f} min in {kname}, {s.bpm} BPM', flush=True); last_report = s.report
            t += L; i += 1
        if len(parts) == 1: os.replace(parts[0], str(out) + '.wav')
        else:
            inputs = sum([['-i', str(p)] for p in parts], []); f = ''; prev = '[0:a]'
            for j in range(1, len(parts)):
                o = f'[a{j}]' if j < len(parts) - 1 else '[out]'; f += f'{prev}[{j}:a]acrossfade=d=8:c1=tri:c2=tri{o};'; prev = o
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *inputs, '-filter_complex', f.rstrip(';'), '-map', '[out]', '-c:a', 'pcm_s24le', str(out) + '.wav'], check=True)
        info = dict(pieces=len(parts), report=last_report)
    # trim to the exact length asked for, with a gentle fade at the end
    tw = str(out) + '.trim.wav'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(out) + '.wav', '-t', f'{total:.2f}', '-af',
                    f'afade=t=out:st={max(0, total - 6):.2f}:d=6', '-c:a', 'pcm_s24le', tw], check=True)
    os.replace(tw, str(out) + '.wav')
    if a.ambience:
        add_ambience(str(out) + '.wav', a.ambience, a.ambience_level, seed)
        print(f'  ambience: {a.ambience} ({a.ambience_level:+.0f} dB under the music)')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(out) + '.wav', '-c:a', 'libmp3lame', '-b:a', '320k',
                    '-metadata', f'title={a.title or a.genre}', '-metadata', 'artist=Made with Music Studio for Claude', str(out) + '.mp3'], check=True)
    meta = dict(genre=a.genre, minutes=a.minutes, seed=seed, **info, title=a.title)
    json.dump(meta, open(str(out) + '.json', 'w'), indent=1, default=float)
    rep = info.get('report') or {}
    if rep:
        print('MIX:')
        for role, d in rep['mix'].get('parts', {}).items():
            print(f"  {role:8s} set to {d['target_vs_lead_LU']:+.1f} LU vs lead (gain {d['gain_dB']:+.1f} dB)")
        for k in ('ducking', 'sidechain', 'reverb'):
            if k in rep['mix']: print('  ' + rep['mix'][k])
        print('MASTER:', json.dumps(rep['master'], default=float))
    print('done ->', str(out) + '.mp3')


def add_ambience(wav, spec, level_db, seed):
    """layer real nature/room sounds under a finished track, in 5-minute chunks so hour-long mixes stay light on memory"""
    import soundfile as sf, ambience, mixer
    info = sf.info(wav); n = info.frames; chunk = 300 * SR
    head, _ = sf.read(wav, frames=min(n, chunk), dtype='float32')
    ml = mixer.lufs(head)
    items = ambience.parse(spec); rng = np.random.default_rng(seed + 77)
    tmp = wav + '.amb.wav'
    with sf.SoundFile(wav) as src, sf.SoundFile(tmp, 'w', SR, 2, 'PCM_24') as dst:
        gains = {}
        for start in range(0, n, chunk):
            x = src.read(min(chunk, n - start), dtype='float32', always_2d=True)
            for i, (name, lvl) in enumerate(items):
                b = ambience.bed(name, len(x) / SR + .01, rng)[:len(x)]
                if name not in gains: gains[name] = 10 ** ((ml + (lvl if lvl is not None else level_db) - 2 * i - mixer.lufs(b)) / 20)
                f = int(min(3, len(x) / SR / 4) * SR)
                if start == 0: b[:f] *= np.linspace(0, 1, f)[:, None]
                if start + len(x) >= n: b[-f:] *= np.linspace(1, 0, f)[:, None]
                x = x + b * gains[name]
            dst.write(np.clip(x, -.98, .98))
    os.replace(tmp, wav)


def cmd_ambience(a):
    """nature sounds on their own: rain, fire, crickets... for sleep, study or relax videos"""
    import soundfile as sf, ambience
    if a.list:
        print('installed sounds:', ', '.join(ambience.available())); return
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    x = ambience.soundscape(a.sounds, a.minutes * 60, a.lufs, a.seed or 0)
    sf.write(str(out) + '.wav', x, SR, subtype='PCM_24')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(out) + '.wav', '-c:a', 'libmp3lame', '-b:a', '320k', str(out) + '.mp3'], check=True)
    print('done ->', str(out) + '.mp3')


def cmd_master(a):
    import mixer
    tgt = a.lufs if a.lufs is not None else (G[a.genre]['lufs'] if a.genre in G else -14)
    r = mixer.master_file(a.infile, a.genre, tgt, a.out)
    print('before:', r['before']); print('after: ', r['after']); print('->', a.out + '.mp3')


def cmd_video(a):
    out = a.out or str(Path(a.audio).with_suffix('.mp4'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-loop', '1', '-framerate', '1', '-i', a.image, '-i', a.audio,
                    '-vf', 'scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,format=yuv420p',
                    '-c:v', 'libx264', '-tune', 'stillimage', '-preset', 'veryfast', '-r', '1', '-c:a', 'aac', '-b:a', '192k',
                    '-shortest', '-movflags', '+faststart', out], check=True)
    print('video ->', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('genres')
    p = sp.add_parser('make'); p.add_argument('--genre', required=True, choices=list(G)); p.add_argument('--minutes', type=float, default=3)
    p.add_argument('--key', default='auto'); p.add_argument('--bpm', default='auto'); p.add_argument('--seed', type=int)
    p.add_argument('--title'); p.add_argument('--out', default='tracks/track')
    p.add_argument('--ambience', help="real nature sounds under the music, e.g. rain,fire or rain,crickets:-16")
    p.add_argument('--ambience-level', type=float, default=-15, help='dB under the music (default -15)')
    p = sp.add_parser('ambience'); p.add_argument('--sounds', default=''); p.add_argument('--minutes', type=float, default=1)
    p.add_argument('--lufs', type=float, default=-20); p.add_argument('--seed', type=int); p.add_argument('--out', default='tracks/ambience')
    p.add_argument('--list', action='store_true')
    p = sp.add_parser('master'); p.add_argument('--in', dest='infile', required=True); p.add_argument('--genre', default='song', choices=list(G) + ['song'])
    p.add_argument('--lufs', type=float); p.add_argument('--out', default='mastered')
    p = sp.add_parser('video'); p.add_argument('--audio', required=True); p.add_argument('--image', required=True); p.add_argument('--out')
    a = ap.parse_args()
    {'genres': cmd_genres, 'make': cmd_make, 'ambience': cmd_ambience, 'master': cmd_master, 'video': cmd_video}[a.cmd](a)
