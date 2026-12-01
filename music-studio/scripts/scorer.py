#!/usr/bin/env python3
"""Music Studio for Claude: video scoring.

Takes a cue sheet (JSON) for a video and renders music only: it changes mood at each cue,
goes silent where asked and ends exactly on time. No sound effects, no voice ducking:
the editor sets the music volume in their own project. Makes two versions (orchestral + modern).

  python3 scorer.py score --cues cues.json --out myvideo/score

Cue sheet:
{
  "duration": 60.3,               # seconds, the exact video length
  "key": "D",                     # optional shared root note
  "ambience": "rain",             # optional real nature sounds under the whole score (per-cue "ambience" too)
  "cues": [
    {"start": 0, "end": 12.2, "mood": "documentary", "energy": 0.35, "label": "cold open"},
    {"start": 12.2, "end": 16.4, "mood": "suspense", "energy": 0.5},
    {"start": 51.6, "end": 52.15, "mood": "stop"},
    ...
  ]
}
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import music
from music import G, SR, Song, NOTE
import mixer

XF = 1.2            # crossfade between cues (s)
MAJOR_MOODS = {'inspiring', 'upbeat', 'corporate', 'quirky', 'emotional'}


def rel_major(root):
    names = list(NOTE)
    i = NOTE[root]
    return next(n for n in names if NOTE[n] == (i + 3) % 12)


def render_cue(c, key, seed, palette):
    mood = c['mood']; dur = c['end'] - c['start'] + XF + .2
    k = rel_major(key) if mood in MAJOR_MOODS else key
    s = Song(mood, dur, k, None, seed, energy=c.get('energy', .6), cue=True, palette=palette)
    x = s.render()
    n = int(dur * SR)
    if len(x) < n: x = np.pad(x, ((0, n - len(x)), (0, 0)))
    x = x[:n]
    # level each cue to a common loudness, then set by energy (quiet cues sit lower)
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    x = x / rms * 0.08 * 10 ** ((-12 * (1 - c.get('energy', .6))) / 20)
    return x


def build(cfg, palette, seed):
    dur = float(cfg['duration']); key = cfg.get('key', 'D')
    N = int(dur * SR); out = np.zeros((N + SR, 2))
    rng = np.random.default_rng(seed)
    fx = int(XF * SR)
    for i, c in enumerate(cfg['cues']):
        a = int(c['start'] * SR)
        if c['mood'] == 'stop':
            continue
        x = render_cue(c, key, seed + i * 7, palette)
        # fade in unless the previous cue was a stop or this is the first cue (quick entrance)
        prev = cfg['cues'][i - 1]['mood'] if i else None
        fin = int(.05 * SR) if (prev == 'stop' or c.get('hard_in')) else (int(1.5 * SR) if i == 0 else fx)
        x[:fin] *= np.sin(np.linspace(0, np.pi / 2, fin))[:, None]
        nxt = cfg['cues'][i + 1]['mood'] if i + 1 < len(cfg['cues']) else None
        end = int(c['end'] * SR) - a
        if nxt == 'stop':                      # cut dead for the silence (tiny fade to avoid a click)
            f = int(.06 * SR); x[end - f:end] *= np.linspace(1, 0, f)[:, None]; x[end:] = 0
        elif i == len(cfg['cues']) - 1:        # last cue: ring out exactly at the video end
            f = int(min(3.0, (c['end'] - c['start']) * .4) * SR)
            x[end - f:end] *= np.cos(np.linspace(0, np.pi / 2, f))[:, None] ** 1.5; x[end:] = 0
        else:
            x[end:end + fx] *= np.cos(np.linspace(0, np.pi / 2, fx))[:, None]; x[end + fx:] = 0
        L = min(len(x), len(out) - a); out[a:a + L] += x[:L]
    out = out[:N]
    return out


def add_cue_ambience(x, cfg, seed):
    """real nature/room sounds: "ambience" on the whole sheet and/or on single cues (e.g. fire only in the cabin scene)"""
    import ambience
    rng = np.random.default_rng(seed + 5); out = x.copy(); ml = mixer.lufs(x)
    spans = []
    if cfg.get('ambience'): spans.append((0, cfg['duration'], cfg['ambience']))
    spans += [(c['start'], c['end'], c['ambience']) for c in cfg['cues'] if c.get('ambience')]
    for s0, s1, spec in spans:
        a, b = int(s0 * SR), min(len(x), int(s1 * SR)); L = b - a
        for i, (name, lvl) in enumerate(ambience.parse(spec)):
            bed = ambience.bed(name, L / SR + .01, rng)[:L]
            bed *= 10 ** ((ml + (lvl if lvl is not None else cfg.get('ambience_level', -15)) - 2 * i - mixer.lufs(bed)) / 20)
            f = int(min(1.5, L / SR / 4) * SR)
            bed[:f] *= np.linspace(0, 1, f)[:, None]; bed[-f:] *= np.linspace(1, 0, f)[:, None]
            out[a:b] += bed
    return out


def cmd_score(a):
    import soundfile as sf
    cfg = json.loads(Path(a.cues).read_text())
    base = Path(a.cues).parent
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    seed = a.seed
    rep = dict(duration=cfg['duration'], versions={})
    for tag, palette in (('A-orchestral', 'orchestral'), ('B-modern', 'modern')):
        x = build(cfg, palette, seed if palette == 'orchestral' else seed + 101)
        x = add_cue_ambience(x, cfg, seed)
        x, mrep = mixer.master(x, 'song', -20.0)          # music only, a little quiet: the editor sets the final volume
        x = x[:int(cfg['duration'] * SR)]
        sf.write(f'{out}-{tag}.wav', x, SR, subtype='PCM_24')
        files = [f'{out}-{tag}.wav']
        rep['versions'][tag] = dict(files=files, master=mrep)
    sheet = ['CUE SHEET  (' + f"{cfg['duration']:.1f} s)", '']
    for i, c in enumerate(cfg['cues']):
        mood = 'SILENCE' if c['mood'] == 'stop' else c['mood']
        amb = f"  + {c['ambience']}" if c.get('ambience') else ''
        sheet.append(f"{i+1:>2}. {c['start']:6.2f}-{c['end']:6.2f}s  {mood:<12} energy {c.get('energy','-')}{amb}  {c.get('label','')}")
    Path(f'{out}-cue-sheet.txt').write_text('\n'.join(sheet) + '\n')
    Path(f'{out}-report.json').write_text(json.dumps(rep, indent=1, default=float))
    print('\n'.join(sheet)); print(json.dumps(rep['versions'], indent=1, default=float)[:1500])


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('score'); s.add_argument('--cues', required=True); s.add_argument('--out', required=True)
    s.add_argument('--seed', type=int, default=7)
    a = p.parse_args()
    if a.cmd == 'score': cmd_score(a)


if __name__ == '__main__':
    main()
