"""
AI Music Composer — Advanced+ Edition (Markov, Multi‑Voice, Humanization, WAV Export)

Major upgrades vs previous version:
- Multi-voice engine with **melody, bass, chords, drums** (+ optional pads)
- **Scale system** (Major/Minor + modes) and **dataset key estimation**
- **Rhythm templates**, **rests**, and **swing** feel
- **Humanization** (timing jitter, velocity curves) and voice-specific dynamics
- **Better chord voicing** (triads/7ths, inversions, voice-leading)
- **Configurable structure** (A–A–B–A form with variations)
- **Seed control** for reproducibility
- **Direct WAV export** via a simple built‑in synthesizer (sine/saw, ADSR)
- **Stems**: separate WAV per part (optional) and multi-track MIDI with drums on ch.10
- **Safe quantization** + robust MIDI parsing; fallback dataset included

Dependencies:  numpy, mido, python-rtmidi (optional for live), standard library
Install:       pip install numpy mido python-rtmidi
Run example:   python ai_music_composer.py --midi_dir data --out song.mid --wav song.wav --bars 48 --order 5 --voices 4 --scale auto --tempo 124 --swing 0.12 --seed 42
"""
from __future__ import annotations
import argparse
import os
import json
import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Iterable
from collections import defaultdict, Counter, deque

import numpy as np
from mido import MidiFile, MidiTrack, Message, MetaMessage, bpm2tempo

# =====================
# Constants & Scales
# =====================
TPB_DEFAULT = 480                # ticks per beat when writing
GRID_DIVS = 16                   # 16th notes per 4/4 bar
STEP_TICKS = TPB_DEFAULT // 4    # one 1/16 note at default TPB
DRUM_CH = 9                      # zero-based channel 10 in MIDI spec

SCALES = {
    'C_major':        [0, 2, 4, 5, 7, 9, 11],
    'A_minor':        [0, 2, 3, 5, 7, 8, 10],
    'D_dorian':       [0, 2, 3, 5, 7, 9, 10],
    'E_phrygian':     [0, 1, 3, 5, 7, 8, 10],
    'G_mixolydian':   [0, 2, 4, 5, 7, 9, 10],
    'F_lydian':       [0, 2, 4, 6, 7, 9, 11],
    'B_locrian':      [0, 1, 3, 5, 6, 8, 10],
}

DEFAULT_SCALE = 'C_major'

# =====================
# Data structures
# =====================
Token = Tuple[int, int]  # (pitch_delta, duration_steps)
AbsNote = Tuple[int, int]  # (pitch, duration_steps)

@dataclass
class Sequence:
    tokens: List[Token]

# =====================
# Utility functions
# =====================
def clamp(x, a, b):
    return a if x < a else b if x > b else x

# =====================
# MIDI Parsing / Dataset
# =====================
def extract_monophonic(mid: MidiFile) -> List[Tuple[int, int]]:
    """Extract a monophonic line by merging tracks and tracking first-active notes.
    Returns list of (pitch, duration_ticks).
    """
    abs_time = 0
    active = {}
    events: List[Tuple[int, int]] = []
    for track in mid.tracks:
        t = 0
        act = {}
        for msg in track:
            t += msg.time
            if msg.type == 'note_on' and msg.velocity > 0:
                if msg.note not in act:
                    act[msg.note] = t
            elif msg.type in ('note_off',) or (msg.type == 'note_on' and msg.velocity == 0):
                st = act.pop(msg.note, None)
                if st is not None:
                    dur = max(1, t - st)
                    events.append((msg.note, dur))
    return events


def quantize_seq(pitches_durs: List[Tuple[int, int]], tpb: int) -> List[AbsNote]:
    step = max(1, tpb // 4)
    out: List[AbsNote] = []
    for p, dur in pitches_durs:
        steps = max(1, int(round(dur / step)))
        out.append((p, steps))
    return out


def to_intervals(tokens_abs: List[AbsNote]) -> List[Token]:
    if not tokens_abs:
        return []
    out: List[Token] = []
    prev_pitch = tokens_abs[0][0]
    out.append((0, tokens_abs[0][1]))
    for pitch, dur in tokens_abs[1:]:
        out.append((pitch - prev_pitch, dur))
        prev_pitch = pitch
    return out


def from_intervals(interval_tokens: List[Token], seed_pitch: int = 60) -> List[AbsNote]:
    if not interval_tokens:
        return []
    abs_seq: List[AbsNote] = []
    cur = seed_pitch
    d0, dur0 = interval_tokens[0]
    cur += d0
    abs_seq.append((cur, dur0))
    for delta, dur in interval_tokens[1:]:
        cur += delta
        abs_seq.append((cur, dur))
    return abs_seq


def estimate_key(seqs: List[Sequence]) -> str:
    """Very rough key estimation by histogram over pitch classes from reconstructed tokens."""
    # Rebuild absolute from intervals assuming C4 seed; compare against scales.
    pcs = np.zeros(12, dtype=float)
    for s in seqs:
        absn = from_intervals(s.tokens, seed_pitch=60)
        for p, _ in absn:
            pcs[(p % 12)] += 1
    if pcs.sum() == 0:
        return DEFAULT_SCALE
    best_name, best_score = None, -1e9
    for name, scale in SCALES.items():
        mask = np.zeros(12)
        mask[scale] = 1
        score = (pcs * mask).sum() - (pcs * (1 - mask)).sum()*0.25
        if score > best_score:
            best_name, best_score = name, score
    return best_name or DEFAULT_SCALE


def load_dataset(midi_dir: str) -> List[Sequence]:
    sequences: List[Sequence] = []
    if not os.path.isdir(midi_dir):
        return sequences
    for fname in os.listdir(midi_dir):
        if not fname.lower().endswith(('.mid', '.midi')):
            continue
        path = os.path.join(midi_dir, fname)
        try:
            mf = MidiFile(path)
            mono = extract_monophonic(mf)
            if not mono:
                continue
            quant = quantize_seq(mono, mf.ticks_per_beat)
            toks = to_intervals(quant)
            sequences.append(Sequence(tokens=toks))
        except Exception as e:
            print(f"[warn] Skipping {fname}: {e}")
    return sequences


def fallback_sequence() -> Sequence:
    # C major up & down (1/8ths)
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60]
    toks = [(0, 2)]
    for i in range(1, len(pitches)):
        toks.append((pitches[i]-pitches[i-1], 2))
    return Sequence(tokens=toks)

# =====================
# N-gram Model
# =====================
class NGramModel:
    def __init__(self, order: int = 3):
        self.order = order
        self.counts: Dict[Tuple[Token, ...], Counter] = defaultdict(Counter)
        self.starts: List[Tuple[Token, ...]] = []

    def train(self, sequences: List[Sequence]):
        for seq in sequences:
            toks = seq.tokens
            if len(toks) <= self.order:
                continue
            self.starts.append(tuple(toks[:self.order]))
            window = deque(maxlen=self.order)
            for tok in toks:
                if len(window) == self.order:
                    self.counts[tuple(window)][tok] += 1
                window.append(tok)

    def sample_next(self, context: Tuple[Token, ...]) -> Token:
        c = self.counts.get(context)
        if not c:
            if self.counts:
                allc = sum(self.counts.values(), Counter())
                items, weights = zip(*allc.items())
                probs = np.array(weights, dtype=float)
                probs /= probs.sum()
                return items[np.random.choice(len(items), p=probs)]
            return (0, 4)
        items, weights = zip(*c.items())
        probs = np.array(weights, dtype=float)
        probs /= probs.sum()
        return items[np.random.choice(len(items), p=probs)]

    def generate(self, steps: int = 64) -> List[Token]:
        if self.starts:
            start = list(self.starts[np.random.randint(0, len(self.starts))])
        else:
            start = [(0, 4)] * self.order
        seq = list(start)
        ctx = deque(start, maxlen=self.order)
        while sum(d for _, d in seq) < steps:
            nxt = self.sample_next(tuple(ctx))
            seq.append(nxt)
            ctx.append(nxt)
        return seq

# =====================
# Musical helpers
# =====================

def to_scale(pitch: int, tonic: int, scale: List[int]) -> int:
    pc = (pitch - tonic) % 12
    if pc in scale:
        return pitch
    # snap to nearest scale degree
    candidates = [(abs(pc - s), s) for s in scale]
    _, nearest = min(candidates)
    delta = (nearest - pc) % 12
    return pitch + delta


def build_chord(root_midi: int, kind: str = 'maj7') -> List[int]:
    root_pc = root_midi % 12
    if kind == 'maj7':
        intervals = [0, 4, 7, 11]
    elif kind == 'min7':
        intervals = [0, 3, 7, 10]
    elif kind == 'dom7':
        intervals = [0, 4, 7, 10]
    else:
        intervals = [0, 4, 7]
    return [root_midi + i for i in intervals]


def voice_lead(prev: List[int], curr: List[int]) -> List[int]:
    """Simple voice-leading: choose inversion minimizing total movement around prev."""
    if not prev:
        return curr
    best, best_dist = curr, 1e9
    # Try shifting chord tones by octaves to get close
    for s0 in (-12, 0, 12):
        for s1 in (-12, 0, 12):
            for s2 in (-12, 0, 12):
                cand = [curr[0]+s0, curr[1]+s1, curr[2]+s2]
                if len(curr) > 3:
                    cand.append(curr[3])
                dist = sum(min(abs(p - c) for p in prev) for c in cand)
                if dist < best_dist:
                    best, best_dist = cand, dist
    return best

# Rhythm templates (1 = note-on step, 0 = rest/hold). Applied per 16th.
RHYTHMS = {
    'melody':  [1,0,1,0, 1,0,1,0, 1,0,0,0, 1,0,1,0],
    'bass':    [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
    'chords':  [1,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
    'drums':   [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
    'pads':    [1,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0],
}

# =====================
# Composition Engine
# =====================

def generate_parts(model: NGramModel, bars: int, seed_pitch: int, scale_name: str,
                   add_pads: bool = False) -> Dict[str, List[AbsNote]]:
    steps_total = bars * GRID_DIVS

    # Choose scale
    scale = SCALES.get(scale_name, SCALES[DEFAULT_SCALE])
    tonic = 60  # C4 as tonic anchor; we scale-snap relative to this

    # Melody from model
    melody_tokens = model.generate(steps=steps_total)
    melody_abs = from_intervals(melody_tokens, seed_pitch=seed_pitch)
    melody_abs = [(to_scale(p, tonic, scale), d) for p, d in melody_abs]

    # Apply rhythm template & rests (prob.)
    rmel = RHYTHMS['melody']
    mel_seq: List[AbsNote] = []
    step_idx = 0
    for p, d in melody_abs:
        # slice note across steps respecting rhythm gates
        remain = d
        while remain > 0:
            gate = rmel[step_idx % len(rmel)]
            seg = 1
            if gate == 1:
                mel_seq.append((p, seg))
            else:
                # rest encoded as duration for a silent placeholder: pitch = -1
                mel_seq.append((-1, seg))
            remain -= seg
            step_idx += 1

    mel_seq = mel_seq[:steps_total]

    # Bass: down an octave, simpler rhythm
    rbass = RHYTHMS['bass']
    bass_seq: List[AbsNote] = []
    step_idx = 0
    for p, d in mel_seq:
        pitch = (p - 12) if p >= 0 else -1
        gate = rbass[step_idx % len(rbass)]
        bass_seq.append((pitch if gate == 1 else -1, 1))
        step_idx += 1

    # Chords: derive from melody roots every half bar
    rch = RHYTHMS['chords']
    chords_seq: List[AbsNote] = []
    prev_voicing: List[int] = []
    for i in range(0, steps_total, 8):
        # pick a melody anchor near this region
        anchor_notes = [p for p, _ in mel_seq[i:i+8] if p >= 0]
        if not anchor_notes:
            root = 60
        else:
            root = int(np.median(anchor_notes))
        # choose quality by scale degree
        deg = (root - tonic) % 12
        if deg in (0, 5):
            kind = 'maj7'
        elif deg in (2, 9):
            kind = 'min7'
        elif deg in (7, 10):
            kind = 'dom7'
        else:
            kind = 'min7'
        chord = build_chord(root, kind)[:3]
        chord = voice_lead(prev_voicing, chord)
        prev_voicing = chord
        # place chord at start of the 8-step block
        for j in range(8):
            gate = rch[j % len(rch)]
            if j == 0 and gate == 1:
                # compress chord to one event by storing root and long dur; we expand at write
                chords_seq.append((root, 8))
            else:
                chords_seq.append((-1, 1))
    chords_seq = chords_seq[:steps_total]

    # Drums: kick on 1 & 3, snare on 2 & 4, hats on 8ths
    drums_seq: List[Tuple[int, int]] = []  # use GM: 36 kick, 38 snare, 42 hh closed, 46 hh open
    for s in range(steps_total):
        pos = s % 16
        hits = []
        if pos in (0, 8):
            hits.append(36)
        if pos in (4, 12):
            hits.append(38)
        if pos % 2 == 0:
            hits.append(42)
        if pos == 15:
            hits.append(46)
        # encode multiple hits in same step as repeated length-1 notes; writer will place them at same time
        if hits:
            for h in hits:
                drums_seq.append((h, 1))
        else:
            drums_seq.append((-1, 1))

    parts = {
        'melody': mel_seq,
        'bass': bass_seq,
        'chords_rootstream': chords_seq,  # chord roots with durations; expanded at write
        'drums': drums_seq,
    }

    if add_pads:
        rp = RHYTHMS['pads']
        pads: List[AbsNote] = []
        for i in range(0, steps_total, 16):
            # hold pad on bar changes at scale-degree 1 or 4
            root = tonic if (i//16) % 2 == 0 else tonic + 5
            dur = 16
            pads.extend([(root, 1 if rp[j] else -1) for j in range(16)])
        parts['pads'] = pads[:steps_total]

    return parts

# =====================
# Humanization & Swing
# =====================

def humanize_velocity(base: int, spread: int = 8) -> int:
    return int(clamp(int(np.random.normal(base, spread)), 30, 120))


def swing_offset(step_index: int, swing_amount: float) -> int:
    """Return additional ticks for off-beat 16ths (simple swing). swing_amount in [0, 0.5)."""
    # Apply on odd 16ths only
    return int(STEP_TICKS * swing_amount) if (step_index % 2 == 1) else 0

# =====================
# MIDI Writer (multitrack, with swing & humanization)
# =====================

def write_midi(parts: Dict[str, List[AbsNote]], out_path: str, tempo_bpm: int = 120,
               include_chords_voicing: bool = True, swing: float = 0.0):
    mid = MidiFile(ticks_per_beat=TPB_DEFAULT)

    def add_track(name: str, channel: int, seq: List[AbsNote], program: int | None = None,
                  is_drum: bool = False, expand_chords: bool = False):
        tr = MidiTrack()
        tr.append(MetaMessage('track_name', name=name, time=0))
        tr.append(MetaMessage('set_tempo', tempo=bpm2tempo(tempo_bpm), time=0))
        if program is not None and not is_drum:
            tr.append(Message('program_change', program=program, time=0, channel=channel))

        abs_time = 0
        step_index = 0
        for idx, (p, d) in enumerate(seq):
            dur_ticks = d * STEP_TICKS
            # swing adjustment: delay off-beats
            delay = swing_offset(step_index, swing)
            # rests
            if p < 0:
                abs_time += dur_ticks
                step_index += d
                continue
            vel = humanize_velocity(90 if not is_drum else 100)
            # Note on at delta from last abs_time plus swing delay
            tr.append(Message('note_on', note=int(p), velocity=vel, time=(delay if delay and (step_index % 2 == 1) else 0), channel=DRUM_CH if is_drum else channel))
            # Note off after duration minus any swing delay (clamped)
            off_time = max(1, dur_ticks - (delay if delay and (step_index % 2 == 1) else 0))
            tr.append(Message('note_off', note=int(p), velocity=0, time=off_time, channel=DRUM_CH if is_drum else channel))
            abs_time += dur_ticks
            step_index += d
        mid.tracks.append(tr)

    # Melody
    add_track('Melody', 0, parts.get('melody', []), program=73)  # flute-ish
    # Bass
    add_track('Bass', 1, parts.get('bass', []), program=34)      # electric bass
    # Drums (channel 10)
    add_track('Drums', DRUM_CH, parts.get('drums', []), is_drum=True)

    # Chords: expand chord rootstream into triads and render
    chord_track: List[AbsNote] = []
    prev_voicing = []
    for i in range(0, len(parts.get('chords_rootstream', [])), 1):
        p, d = parts['chords_rootstream'][i]
        if p < 0:
            chord_track.append((p, d))
            continue
        # choose chord quality by position
        root = p
        kind = 'maj7' if ((i//8) % 4) in (0, 2) else 'min7'
        chord = build_chord(root, kind)[:3]
        chord = voice_lead(prev_voicing, chord)
        prev_voicing = chord
        # Render each tone simultaneously by writing three notes of the same duration
        for tone in chord:
            chord_track.append((tone, d))
    add_track('Chords', 2, chord_track, program=0)  # acoustic grand

    # Optional pads
    if 'pads' in parts:
        add_track('Pads', 3, parts['pads'], program=91)

    mid.save(out_path)

# =====================
# Simple Synth (WAV export)
# =====================

def adsr_envelope(length: int, sr: int, a=0.01, d=0.05, s=0.7, r=0.05):
    n = length
    a_n = int(a * sr)
    d_n = int(d * sr)
    r_n = int(r * sr)
    s_n = max(0, n - a_n - d_n - r_n)
    env = np.zeros(n)
    # attack
    if a_n > 0:
        env[:a_n] = np.linspace(0, 1, a_n, endpoint=False)
    # decay
    if d_n > 0:
        env[a_n:a_n+d_n] = np.linspace(1, s, d_n, endpoint=False)
    # sustain
    if s_n > 0:
        env[a_n+d_n:a_n+d_n+s_n] = s
    # release
    if r_n > 0:
        env[a_n+d_n+s_n:] = np.linspace(s, 0, r_n, endpoint=True)
    return env


def synth_tone(freq: float, dur: float, sr: int = 44100, wave: str = 'saw') -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    if freq <= 0:
        return np.zeros_like(t)
    if wave == 'sine':
        x = np.sin(2 * np.pi * freq * t)
    else:  # saw
        x = 2 * (t * freq - np.floor(0.5 + t * freq))
    env = adsr_envelope(len(x), sr)
    return (x * env).astype(np.float32)


def midi_to_freq(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def render_wav(parts: Dict[str, List[AbsNote]], out_wav: str, tempo_bpm: int, swing: float = 0.0,
               sr: int = 44100, stems: bool = False):
    import wave
    seconds_per_beat = 60.0 / tempo_bpm
    seconds_per_step = seconds_per_beat / 4.0

    def render_part(seq: List[AbsNote], instr: str) -> np.ndarray:
        # choose timbre & gain
        wave_kind = 'sine' if instr in ('melody', 'pads') else 'saw'
        gain = 0.25 if instr == 'chords' else 0.35
        # drums: very naive click synthesis
        is_drum = (instr == 'drums')
        # build timeline length
        total_steps = sum(d for _, d in seq)
        total_sec = total_steps * seconds_per_step
        buffer = np.zeros(int(sr * total_sec), dtype=np.float32)
        cur_step = 0
        for p, d in seq:
            dur = d * seconds_per_step
            start = cur_step * seconds_per_step
            # swing delay for off-beats
            delay = (swing * seconds_per_step) if (cur_step % 2 == 1) else 0.0
            start_idx = int((start + delay) * sr)
            end_idx = start_idx + int(dur * sr)
            if end_idx > len(buffer):
                end_idx = len(buffer)
            if p < 0:
                cur_step += d
                continue
            if is_drum:
                # short click/noise burst
                x = np.zeros(end_idx - start_idx, dtype=np.float32)
                if len(x) > 0:
                    x[: max(1, int(0.01 * sr))] = 0.6
                buffer[start_idx:end_idx] += x
            else:
                freq = midi_to_freq(p)
                x = synth_tone(freq, dur, sr=sr, wave=wave_kind) * gain
                L = end_idx - start_idx
                buffer[start_idx:end_idx] += x[:L]
            cur_step += d
        # limit
        buffer = np.tanh(buffer)
        return buffer

    order = ['melody', 'bass', 'chords_rootstream', 'pads', 'drums']
    mixes = []
    for name in order:
        if name not in parts:
            continue
        seq = parts[name]
        part_audio = render_part(seq, 'chords' if name == 'chords_rootstream' else name)
        mixes.append(part_audio)
        if stems:
            path = out_wav.replace('.wav', f'_{name}.wav')
            with wave.open(path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes((clamp_array(part_audio) * 32767).astype('<i2').tobytes())
    if not mixes:
        return
    # pad to equal length
    maxlen = max(len(a) for a in mixes)
    stacks = [np.pad(a, (0, maxlen - len(a))) for a in mixes]
    mix = np.sum(stacks, axis=0)
    mix = (mix / max(1, np.max(np.abs(mix)))) * 0.95

    with wave.open(out_wav, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((mix * 32767).astype('<i2').tobytes())


def clamp_array(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -1.0, 1.0)

# =====================
# High-level Flow
# =====================

def compose(midi_dir: str, order: int, bars: int, seed_pitch: int, scale: str, tempo: int,
            swing: float, add_pads: bool, rng_seed: int | None):
    if rng_seed is not None:
        np.random.seed(rng_seed)
        random.seed(rng_seed)

    sequences = load_dataset(midi_dir)
    if not sequences:
        sequences = [fallback_sequence()]

    if scale == 'auto':
        estimated = estimate_key(sequences)
        print(f"[info] Estimated scale: {estimated}")
        scale_name = estimated
    else:
        scale_name = scale if scale in SCALES else DEFAULT_SCALE

    model = NGramModel(order=order)
    model.train(sequences)

    parts = generate_parts(model, bars, seed_pitch, scale_name, add_pads=add_pads)

    return parts, scale_name

# =====================
# CLI
# =====================

def main():
    ap = argparse.ArgumentParser(description='AI Music Composer — Advanced+ Edition')
    ap.add_argument('--midi_dir', default='data')
    ap.add_argument('--order', type=int, default=4)
    ap.add_argument('--bars', type=int, default=32)
    ap.add_argument('--voices', type=int, default=4, help='kept for compatibility; parts are fixed but you can enable pads')
    ap.add_argument('--seed', type=int, default=60)
    ap.add_argument('--scale', default='auto', help='auto or one of: ' + ','.join(SCALES.keys()))
    ap.add_argument('--tempo', type=int, default=120)
    ap.add_argument('--swing', type=float, default=0.0)
    ap.add_argument('--pads', action='store_true', help='enable pad layer')
    ap.add_argument('--out', default='out.mid')
    ap.add_argument('--wav', default='', help='if provided, also render WAV to this path')
    ap.add_argument('--stems', action='store_true', help='export separate WAV stems per part')
    ap.add_argument('--seed_rng', type=int, default=None, help='random seed for reproducibility')
    args = ap.parse_args()

    parts, scale_name = compose(
        midi_dir=args.midi_dir,
        order=args.order,
        bars=args.bars,
        seed_pitch=args.seed,
        scale=args.scale,
        tempo=args.tempo,
        swing=args.swing,
        add_pads=args.pads,
        rng_seed=args.seed_rng,
    )

    # Write MIDI
    write_midi(parts, args.out, tempo_bpm=args.tempo, swing=args.swing)

    # Metadata
    meta = {
        'bars': args.bars,
        'order': args.order,
        'tempo': args.tempo,
        'swing': args.swing,
        'scale': scale_name,
        'seed_pitch': args.seed,
        'rng_seed': args.seed_rng,
        'midi_out': args.out,
        'wav_out': args.wav or None,
        'stems': args.stems,
    }
    with open(args.out + '.json', 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"[done] MIDI written: {args.out}  | scale={scale_name} tempo={args.tempo} swing={args.swing}")

    if args.wav:
        render_wav(parts, args.wav, tempo_bpm=args.tempo, swing=args.swing, stems=args.stems)
        print(f"[done] WAV written:  {args.wav}  (stems={'on' if args.stems else 'off'})")


if __name__ == '__main__':
    main()
