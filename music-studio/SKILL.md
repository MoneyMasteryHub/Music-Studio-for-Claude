---
name: music-studio
description: Compose, perform, mix and master original instrumental music in code, on any computer with no GPU and no account: lo-fi beats, sleep, study, reading, meditation, solo piano, cinematic, jazz cafe, chill ambient and music-box lullabies, plus background scores for YouTube videos, films, short films and animations that follow the script mood by mood (documentary, suspense, epic, emotional, inspiring, upbeat, corporate, quirky, horror) and end exactly on time, with optional real nature sounds (rain, fire, wind, crickets, ocean, cafe...). From 30 seconds to multi-hour mixes, plus YouTube-ready videos. Use whenever someone wants background music, beats, a lo-fi or study mix, sleep or relaxing music, rain or fireplace sounds, a soundtrack, a score for their video or script, an instrumental, "music for my video", or says "Claude make music" or "make me a song" without needing vocals, even if they don't name the skill.
---

# Music Studio for Claude

Every track is composed fresh: chords, melody, bass line and drums are written by code from music theory
(voice-led jazz chords, 4-bar phrases with a statement, a sequence, a variation and a cadence, swing), played on real
sampled instruments (a public-domain Steinway grand, an orchestra's strings, harp, flute and glockenspiel, real concert
bass drums, timpani and frame drums) plus
built-in Rhodes, pads, bass and drums, then a built-in mix engineer balances every part and masters it to streaming loudness. Same request with a new seed =
a new piece of music. Instrumental only (no vocals).

## 0. Setup (do it yourself, silently; never make the user type commands)

```bash
SK="<this skill's folder>"
[ -f ~/.claude-music/.ready ] || bash "$SK/scripts/setup.sh"
```
Downloads about 350 MB of free instrument samples and nature recordings once (10–30 s) and a few Python packages. If a sample download
fails, the skill still works with its built-in instruments.

## 1. Understand the request (ask nothing unless it's truly unclear)

Pick the genre from what they say; fill in sensible defaults and say what you chose in one line.

| Genre | Use for | Sounds like |
|---|---|---|
| `lofi` | "lo-fi", "chill beats", "beats to relax to" | dusty drums, Rhodes chords, warm bass, light vinyl |
| `study` | studying, focus, work, coding | soft piano + Rhodes, gentle steady beat |
| `sleep` | sleep, insomnia, bedtime, baby sleep | slow pads, soft piano, no beat, quiet master |
| `reading` | reading, books, calm afternoon | gentle piano over warm pads |
| `meditation` | meditation, yoga, breathing | drones, harp, sparse piano, very slow |
| `piano` | "piano music", emotional, beautiful | solo grand piano, flowing arpeggios + melody |
| `cinematic` | epic, trailer, film, documentary bed | piano ostinato, rising strings, deep booms |
| `jazz` | coffee shop, cafe, dinner, jazz | Rhodes, walking upright bass, brushed drums, swing |
| `ambient` | chill ambient, background, rainy day | shimmering pads, Rhodes arpeggios, soft rain |
| `musicbox` | lullaby, kids, baby, Christmas-cozy | glockenspiel melody, harp, pad, 3/4 time |

Length: default 3 minutes for a track; any length works (`--minutes 60` for an hour, 180 for three hours).
Long mixes are built from new 3–5 minute pieces in related keys, crossfaded, so they never loop.

## 2. Make it (compose, perform, mix, master)

```bash
python3 "$SK/scripts/music.py" make --genre lofi --minutes 3 --title "Late Night Notes" --out tracks/late_night_notes
```
Options: `--key C|D|Eb|...` (default random), `--bpm 80` (default from the genre's range), `--seed 7` (repeat a track
exactly; leave it out for a new one). Output: `.mp3` (320k), `.wav` (24-bit), `.json` (settings, so it can be remade).
Speed: about 10–20 seconds of work per minute of music on a normal laptop or in Claude's sandbox.

For several options, make 2–3 tracks with different seeds and let the user pick.
For an album or playlist, vary the genre settings across tracks (keys, BPM) and give each a title.

## 3. The mix and master (automatic on every track, explain it if asked)

After composing, the skill works like a mixing engineer (`scripts/mixer.py`) and prints a short report:
- **Cleans each part:** high-pass on everything except the bass, cuts boxiness around 300 Hz, compresses gently.
- **Gives each part its own space:** the melody gets presence, the chords dip at 2–4 kHz to make room for it,
  the bass owns the low end (and is kept mono), the drums sit just under the melody.
- **Balances the levels:** every part is measured and set to the genre's target: lead on top, harmony underneath,
  bass solid, drums moderate, background textures far back.
- **Adds movement:** the chords duck about 2 dB while the melody plays. In beat genres the bass ducks on the kick,
  so both are heard.
- **Adds space:** each part gets its own amount of reverb (a room for beats, a large hall for sleep and ambient).
- **Masters:** checks the tonal balance in 6 frequency bands against the genre's reference and corrects gently
  (max ±2 dB), then glue compression, safe stereo width, a limiter, the exact loudness target and true peak ≤ −1 dBTP.

Show the user the MIX / MASTER lines from the output in plain words when they ask what was done
("the bass was turned down 4 dB so the piano leads; the master added a little warmth").

**Master any song (theirs or from another app):**
`python3 "$SK/scripts/music.py" master --in their_song.mp3 --out mastered` (add `--lufs -14` for Spotify/YouTube,
`-9` for club, `-16` for soft music; `--genre lofi` etc. to also match one of this skill's genre tone curves).
Report the before/after loudness and peak.

## 4. Nature sounds (rain, fire, crickets...)

Real field recordings, all CC0 or public domain: `rain`, `thunder`/`storm`, `fire`/`fireplace`/`campfire`, `wind`,
`crickets`/`night`, `birds`, `stream`/`river`, `creek`, `waterfall`, `ocean`/`waves`/`beach`, `cafe`/`coffee`,
`jungle`/`rainforest`, `underwater`, `city`. Use them only when the user asks for them (or the request clearly implies
them, e.g. "rainy lo-fi", "cozy fireplace jazz", "summer night sleep music").

- Under music: add `--ambience rain,fire` to `make`. They sit 15 dB under the music by default
  (`--ambience-level -10` for more rain, `-20` for a hint; per sound: `rain:-10,fire:-18`).
- On their own (sleep / study / relax videos with no music):
  `python3 "$SK/scripts/music.py" ambience --sounds rain,thunder:-8 --minutes 60 --out tracks/storm`
- `music.py ambience --list` shows what's installed. Short recordings are stitched from random pieces with soft
  crossfades, so an hour never repeats audibly.

These are background beds only. Never add sound effects (whooshes, risers, impacts, stingers) to music or scores.

## 5. Score a video, film or animation (music that follows the script)

The user gives a script, a title or a video (or its voiceover). You decide the music, section by section, then the
skill renders **two complete versions** of the score: **A orchestral** (real strings, pizzicato, concert drums) and
**B modern** (synth pads, electric piano, plucks). Music only: no vocals, no sound effects, no voice ducking, and it
comes out a little quiet (−20 LUFS) so it sits under a voiceover; the editor sets the final volume in their project.

**Steps**
1. Get the timing. Script only: estimate 150 spoken words per minute (or the user's length). Voiceover or video given:
   transcribe with word timestamps (e.g. faster-whisper; pass it a numpy array) and use the real times.
2. Split the script into sections where the feeling changes, and pick a mood and energy (0–1) for each:

| Mood | Use for |
|---|---|
| `documentary` | history, explaining, curiosity, "here's what happened" |
| `suspense` | tension, mystery, a crime, a twist coming (real heartbeat drum when it rises) |
| `epic` | big reveals, titles, battles, climaxes (real concert bass drum, timpani, frame drums) |
| `emotional` | sad, loss, tender, personal stories |
| `inspiring` | hope, success, "today the whole world...", turning points |
| `upbeat` | vlogs, travel, lifestyle, fun facts |
| `corporate` | tech, business, product, tutorials |
| `quirky` | comedy, light-hearted, odd facts, Santa Claus moments |
| `horror` | dark, creepy, paranormal (deliberately unsettling) |
| `stop` | a short silence for a punchline or a dramatic line ("They didn't.") |

   Any music genre from section 1 can also be a cue (`lofi`, `piano`, `cinematic`...).
3. Write the cue sheet (`cues.json`):
```json
{"duration": 60.3, "key": "D", "ambience": "",
 "cues": [
  {"start": 0, "end": 12.2, "mood": "documentary", "energy": 0.35, "label": "Boston 1659: the ban"},
  {"start": 12.2, "end": 22.9, "mood": "suspense", "energy": 0.7, "label": "Christmas becomes a crime"},
  {"start": 22.9, "end": 51.6, "mood": "inspiring", "energy": 0.75, "label": "today the whole planet", "hard_in": true},
  {"start": 51.6, "end": 52.15, "mood": "stop", "label": "\"They didn't.\""},
  {"start": 52.15, "end": 60.3, "mood": "epic", "energy": 0.9, "label": "title", "hard_in": true}
 ]}
```
   `hard_in` makes a cue start straight away instead of crossfading (for a reveal or the title). Optional `ambience`
   on the sheet or on one cue adds real nature sounds only where asked (e.g. fire in the cabin scene).
4. Render: `python3 "$SK/scripts/scorer.py" score --cues cues.json --out score/myvideo` gives
   `myvideo-A-orchestral.wav`, `myvideo-B-modern.wav` and `myvideo-cue-sheet.txt`. It ends exactly on the duration.
5. Convert both to MP3, send them with the cue sheet, and say in a short table what plays when and why.
   If the user wants a different feel for one section, change that cue's mood or energy and render again.

No script, just "epic thriller background music, 90 seconds"? Write a cue sheet that builds anyway (e.g. suspense 0.45
→ suspense 0.8 → epic 0.75 → epic 1.0 → dark tail) so the track has a shape.

## 6. Deliver

Send the MP3 (and WAV if they want the best quality). Say the key, BPM and length in one line, and offer:
another version, a longer mix, or a YouTube video.

**YouTube video:** `python3 "$SK/scripts/music.py" video --audio tracks/x.mp3 --image cover.png` gives a 1080p MP4
(still image, tiny file, fast). For the image, use one the user gives you, or make one (an image tool such as
Higgsfield if connected, or draw a clean cover in code). Then write a title, description with timestamps for long
mixes, and tags.

## Mastering targets (set per genre automatically)

Video scores: −20 LUFS on purpose (background level).

lo-fi −14 LUFS · study / jazz −15 · piano / ambient −16 · reading / music box −17 · sleep / meditation −20 (quiet on
purpose). True peak always ≤ −1 dBTP.

## Rights

The music is newly composed each time; the user may use it in their videos, streams, podcasts and products.
Instruments: Splendid Grand Piano (public domain, by AKAI), VSCO 2 Community Edition (CC0) and the Versilian
Community Sample Library drums (CC0); everything else is synthesised by the skill. Nature sounds: CC0 / public-domain
field recordings collected by the open-source apps Ambie and Blanket (sources listed in `scripts/ambience.py`).
No credit is required for any of it. No vocals, no samples of existing songs.
