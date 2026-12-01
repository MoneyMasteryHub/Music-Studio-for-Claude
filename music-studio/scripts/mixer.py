"""Mix + master engineer for Music Studio for Claude.

MIX (per instrument, like an engineer at a desk):
  1. clean each part: high-pass what doesn't need low end, cut boxiness, tame harshness
  2. give each part its own space: the melody gets presence, the chords make room for it (dip at 2-4 kHz),
     the bass owns the low end (everything else high-passed), drums sit just under the melody
  3. balance: every part is measured (loudness) and set to its target level for the genre:
     lead on top, harmony underneath, bass solid, drums moderate, textures far back
  4. motion: chords duck slightly while the melody plays; in beat genres the bass ducks on the kick
  5. space: each part gets its own amount of reverb; bass stays dry and in mono
MASTER:
  6. tonal balance: measures 6 frequency bands and gently corrects toward the genre's reference curve (max +-2.5 dB)
  7. glue compression, safe stereo width (mono bass), limiter, exact loudness target, true peak <= -1 dBTP
Every step is written to a report so you can see what was changed and why.
"""
import numpy as np

SR = 44100

# loudness of each part relative to the lead (LU). 0 = lead level. Lower = further back.
LEVELS = {
    'lofi':       dict(melody=0, chords=-2, harp=-7, bass=-3.5, drums=-3.5, texture=-28),
    'study':      dict(melody=0, chords=-1.5, harp=-7, bass=-4.5, drums=-6.5, texture=-29),
    'sleep':      dict(melody=0, chords=-1, harp=-4, bass=-6, drums=-9, texture=-20),
    'reading':    dict(melody=0, chords=-2.5, harp=-5, bass=-6, drums=-9, texture=-20),
    'meditation': dict(melody=0, chords=1, harp=-2, bass=-3, drums=-9, texture=-20),
    'piano':      dict(melody=0, chords=-3, harp=-6, bass=-6, drums=-9, texture=-20),
    'cinematic':  dict(melody=0, chords=0, harp=-5, bass=-2, drums=-1, texture=-20),
    'jazz':       dict(melody=0, chords=-2, harp=-6, bass=-3, drums=-7, texture=-20),
    'ambient':    dict(melody=-1, chords=0, harp=-3, bass=-5, drums=-8, texture=-17),
    'musicbox':   dict(melody=0, chords=-3, harp=-4, bass=-6, drums=-9, texture=-20),
    'documentary': dict(melody=0, chords=-1, harp=-6, bass=-3, drums=-7, texture=-20),
    'suspense':   dict(melody=0, chords=-1, harp=-6, bass=-4, drums=-2, texture=-20),
    'epic':       dict(melody=0, chords=0, harp=-6, bass=-5, drums=-0.5, texture=-20),
    'emotional':  dict(melody=0, chords=-2.5, harp=-5, bass=-6, drums=-9, texture=-20),
    'inspiring':  dict(melody=0, chords=-1, harp=-5, bass=-3.5, drums=-6, texture=-20),
    'upbeat':     dict(melody=0, chords=-1.5, harp=-6, bass=-3, drums=-1.5, texture=-20),
    'corporate':  dict(melody=0, chords=-1, harp=-6, bass=-3.5, drums=-3, texture=-20),
    'quirky':     dict(melody=0, chords=-2, harp=-6, bass=-2.5, drums=-6, texture=-20),
    'horror':     dict(melody=-2, chords=0, harp=-6, bass=-1, drums=0, texture=-20),
}
REVERB = dict(melody=.22, chords=.32, harp=.35, bass=0, drums=.06, texture=0)
SPACE = {'horror': 1.8, 'suspense': 1.3, 'epic': 1.4, 'emotional': 1.3, 'documentary': 1.1, 'inspiring': 1.2, 'sleep': 1.6, 'meditation': 1.9, 'ambient': 1.6, 'cinematic': 1.4, 'musicbox': 1.4, 'reading': 1.2, 'piano': 1.1}
# reference tonal balance (dB per band, relative to the mid band) for gentle master correction
BANDS = [(20, 60), (60, 250), (250, 1000), (1000, 4000), (4000, 10000), (10000, 20000)]
# reference tonal balance per genre (band power vs the 250-1000 Hz band), measured from the best-scoring
# reference renders of each genre. The master nudges a new track toward it (half the difference, max +-2 dB).
CURVES = {
    'lofi': [-16.1, -1.5, 0.0, -17.2, -35.2, -51.0],
    'study': [-18.4, -1.6, 0.0, -12.0, -36.4, -52.9],
    'sleep': [-44.4, -2.0, 0.0, -12.3, -43.7, -66.3],
    'reading': [-42.3, -2.5, 0.0, -11.1, -43.6, -64.5],
    'meditation': [-10.6, -2.7, 0.0, -16.2, -45.5, -67.3],
    'piano': [-39.1, -6.3, 0.0, -5.5, -40.0, -59.7],
    'cinematic': [-6.6, -12.8, 0.0, -6.1, -26.0, -54.8],
    'jazz': [-17.9, 0.4, 0.0, -15.4, -31.1, -32.8],
    'ambient': [-24.9, -0.1, 0.0, -14.4, -33.3, -31.6],
    'musicbox': [-56.0, -4.0, 0.0, -9.1, -17.0, -30.5],
}


def lufs(x):
    import pyloudnorm as pl
    try:
        v = pl.Meter(SR).integrated_loudness(x)
        return v if np.isfinite(v) else -70.0
    except Exception:
        return -70.0


def true_peak(x):
    from scipy.signal import resample_poly
    return float(20 * np.log10(np.abs(resample_poly(x, 4, 1, axis=0)).max() + 1e-12))


def envelope(x, attack=.01, release=.25):
    """smooth level follower (mono, 0..1)"""
    from scipy.signal import lfilter
    m = np.abs(x).mean(1) if x.ndim == 2 else np.abs(x)
    a = np.exp(-1 / (release * SR))
    e = lfilter([1 - a], [1, -a], m)
    return e / (e.max() + 1e-9)


SOFT_KEYS = ('sleep', 'reading', 'meditation', 'piano', 'study', 'ambient')   # piano-led calm genres: felt-soft keys


def clean(role, x, genre):
    """per-part EQ + compression: what a mix engineer does on each channel"""
    from pedalboard import (Pedalboard, HighpassFilter, LowpassFilter, PeakFilter, HighShelfFilter, LowShelfFilter,
                            Compressor)
    if genre in SOFT_KEYS and role in ('melody', 'chords'):
        # soft, warm piano: no presence boost, rounded top end (like a felt piano at night), gentle compression
        chain = [HighpassFilter(100), PeakFilter(350, -1.0, 1.0), PeakFilter(2800, -2.0, .8), HighShelfFilter(5000, -4.0, .7),
                 LowpassFilter(4200 if role == 'melody' else 3600), Compressor(-24, 1.5, 25, 300)]
        return Pedalboard(chain)(x.T.astype(np.float32), SR).T
    chain = {
        'melody': [HighpassFilter(120), PeakFilter(350, -1.5, 1.0), PeakFilter(3000, 1.5, .9), HighShelfFilter(9000, .5),
                   Compressor(-20, 2, 10, 150)],
        'chords': [HighpassFilter(160), PeakFilter(300, -2.5, .9), PeakFilter(3000, -2, .8),          # make room for the lead
                   HighShelfFilter(8000, -1), Compressor(-22, 1.8, 30, 250)],
        'harp':   [HighpassFilter(150), PeakFilter(400, -1.5, 1.0), Compressor(-22, 1.6, 20, 200)],
        'bass':   [HighpassFilter(32), LowShelfFilter(80, 1.0), PeakFilter(250, -2, 1.0), LowpassFilter(1200),
                   Compressor(-24, 3.5, 25, 180)],
        'drums':  [HighpassFilter(38), PeakFilter(400, -2, 1.0), Compressor(-20, 2.5, 8, 90)],
        'texture': [HighpassFilter(200), LowpassFilter(9000)],
    }[role if role in ('melody', 'chords', 'harp', 'bass', 'drums', 'texture') else 'chords']
    y = Pedalboard(chain)(x.T.astype(np.float32), SR).T
    if role == 'bass':                       # bass in mono, always
        y = np.repeat(y.mean(1, keepdims=True), 2, 1)
    return y


def mix_stems(stems, genre, kicks=None, color=None):
    """stems: {role: (N,2) array}. Returns (mix, report)."""
    from pedalboard import Pedalboard, Reverb, HighpassFilter, LowpassFilter
    levels = LEVELS.get(genre, LEVELS['lofi']); space = SPACE.get(genre, 1.0)
    report = {'parts': {}}
    N = max(len(s) for s in stems.values())
    proc = {}
    for role, x in stems.items():
        if np.abs(x).max() < 1e-5: continue
        before = lufs(x)
        proc[role] = clean(role, x, genre)
        report['parts'][role] = {'before_LUFS': round(before, 1)}
    lead = 'melody' if 'melody' in proc else ('chords' if 'chords' in proc else next(iter(proc)))
    ref = lufs(proc[lead])
    for role, y in proc.items():
        target = ref + levels.get(role, -6) - levels.get(lead, 0)
        cur = lufs(y)
        g = np.clip(target - cur, -24, 18)
        proc[role] = y * 10 ** (g / 20)
        report['parts'][role].update(target_vs_lead_LU=levels.get(role, -6), gain_dB=round(float(g), 1))
    # chords make room while the melody plays (about 2 dB)
    if 'melody' in proc and 'chords' in proc:
        e = envelope(proc['melody'], release=.35)
        proc['chords'] *= (1 - .22 * e)[:, None]
        report['ducking'] = 'chords dip ~2 dB under the melody'
    # bass ducks on the kick (beat genres)
    if kicks is not None and len(kicks) and 'bass' in proc:
        k = np.zeros(N)
        for t in kicks:
            s = int(t * SR); k[s:s + int(.09 * SR)] = 1
        kd = np.convolve(k, np.ones(int(.03 * SR)) / int(.03 * SR), 'same')[:N]
        proc['bass'] *= (1 - .35 * np.clip(kd, 0, 1))[:, None]
        report['sidechain'] = 'bass ducks under the kick so both are heard'
    dry = sum(np.pad(y, ((0, N - len(y)), (0, 0))) for y in proc.values())
    send = sum(np.pad(y, ((0, N - len(y)), (0, 0))) * REVERB.get(r, .2) for r, y in proc.items())
    rev = Pedalboard([HighpassFilter(220), Reverb(room_size=min(.95, .55 * space + .2), damping=.55, wet_level=1, dry_level=0, width=1),
                      LowpassFilter(9000)])(send.T.astype(np.float32), SR).T
    out = dry + rev * (.55 * space)
    report['reverb'] = f"{'large hall' if space > 1.4 else 'room'} (size x{space})"
    if color is not None: out = color(out)
    pk = np.abs(out).max()
    if pk > .9: out *= .9 / pk
    return out.astype(np.float32), report


def band_db(x):
    m = x.mean(1)
    seg = m[:min(len(m), SR * 60)]
    S = np.abs(np.fft.rfft(seg)) ** 2; f = np.fft.rfftfreq(len(seg), 1 / SR)
    e = [10 * np.log10(S[(f >= a) & (f < b)].sum() + 1e-12) for a, b in BANDS]
    return np.array(e) - e[2]


def master(x, genre, target_lufs):
    """tonal balance -> glue -> width -> limiter -> loudness. Returns (y, report)."""
    from pedalboard import Pedalboard, HighpassFilter, PeakFilter, Compressor, Limiter
    from scipy.signal import butter, sosfilt
    rep = {}
    cur = band_db(x)
    ref = np.array(CURVES[genre]) if genre in CURVES else cur          # 'song' (any outside track): no tonal nudging
    diff = np.clip((ref - cur) * .5, -2.0, 2.0)
    centers = [40, 140, 500, 2000, 6300, 13000]
    eq = [HighpassFilter(25)] + [PeakFilter(c, float(d), .7) for c, d in zip(centers, diff) if abs(d) >= .5]
    y = Pedalboard(eq + [Compressor(-18, 1.6, 30, 250)])(x.T.astype(np.float32), SR).T
    rep['tonal_balance_dB'] = {f'{a}-{b}Hz': round(float(d), 1) for (a, b), d in zip(BANDS, diff) if abs(d) >= .5} or 'already balanced'
    low = sosfilt(butter(4, 150, 'lp', fs=SR, output='sos'), y, axis=0)
    hi = y - low
    m, s = (hi[:, 0] + hi[:, 1]) / 2, (hi[:, 0] - hi[:, 1]) / 2 * 1.08
    y = np.repeat(low.mean(1, keepdims=True), 2, 1) + np.stack([m + s, m - s], 1)
    lim = Pedalboard([Limiter(threshold_db=-1.3, release_ms=150)])
    gain = target_lufs - lufs(y)
    for _ in range(10):
        z = lim((y * 10 ** (gain / 20)).T.astype(np.float32), SR).T
        z = z * 10 ** (min(0, -1.0 - true_peak(z)) / 20)      # true peak never above -1 dBTP
        miss = target_lufs - lufs(z)
        if abs(miss) < .25: break
        gain += miss * 1.1
    rep.update(loudness_LUFS=round(float(lufs(z)), 1), true_peak_dBTP=round(float(true_peak(z)), 1),
               stereo='bass mono below 150 Hz, slight widening above')
    return z.astype(np.float32), rep


def master_file(path, genre, target, out):
    """master any existing audio file (yours, or from another app)."""
    import subprocess, soundfile as sf, tempfile, os
    tmp = tempfile.mktemp(suffix='.wav')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', path, '-ar', str(SR), '-ac', '2', '-c:a', 'pcm_f32le', tmp], check=True)
    x, _ = sf.read(tmp, dtype='float32'); os.remove(tmp)
    before = dict(loudness_LUFS=round(float(lufs(x)), 1), true_peak_dBTP=round(float(true_peak(x)), 1))
    y, rep = master(x, genre, target)
    sf.write(out + '.wav', y, SR, subtype='PCM_24')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', out + '.wav', '-c:a', 'libmp3lame', '-b:a', '320k', out + '.mp3'], check=True)
    return dict(before=before, after=rep)
