import random
import math
import wave
import struct
import numpy as np
import argparse
import mido
from mido import Message, MidiFile, MidiTrack

# Configurations
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SA_MIDI = 60  # Sa mapped to MIDI note 60 (C4)
NOTE_DURATION = 0.45  # seconds per note for WAV
SAMPLE_RATE = 44100
OUTPUT_WAV = "bhairav_melody.wav"
OUTPUT_MIDI = "bhairav_melody.mid"

# Bhairav scale (relative to Sa)
# S, r (komal Re -> Db), G (E), m (F), P (G), d (komal Dha -> Ab), N (B)
scale = {
    'S': SA_MIDI,
    'r': SA_MIDI + 1,  # komal Re
    'G': SA_MIDI + 4,
    'm': SA_MIDI + 5,
    'P': SA_MIDI + 7,
    'd': SA_MIDI + 8,  # komal Dha
    'N': SA_MIDI + 11,
}

# Allowed pitches: include one lower octave and one higher octave
allowed_midis = []
for octave_shift in (-12, 0, 12):
    for s, midi in scale.items():
        allowed_midis.append(midi + octave_shift)

# Map midi to sargam label for printing
pitch_to_label = {}
for s, midi in scale.items():
    pitch_to_label[midi] = s
    pitch_to_label[midi - 12] = s + " (l)"
    pitch_to_label[midi + 12] = s + " (h)"

# Pakad phrases (expressed at reference octave). We'll allow octave transpositions
pakads = [
    [scale['S'], scale['r'], scale['G']],
    [scale['r'], scale['G'], scale['m']],
    [scale['G'], scale['m'], scale['P']],
    [scale['d'], scale['N'], scale['S'] + 12],
    [scale['S'], scale['N'] - 12, scale['d']],
    [scale['S'], scale['r'], scale['S']],
]

# Utilities
def midi_to_freq(m):
    return 440.0 * (2 ** ((m - 69) / 12.0))

# Fitness
def fitness(melody):
    """Return a numeric score: higher = better.

    Heuristics used:
    - Reward notes that are in allowed_midis.
    - Reward stepwise motion (small intervals) and penalize large leaps.
    - Reward occurrences of pakad phrases (transposition allowed modulo octave).
    - Reward melodies that end on Sa (tonic).
    - Penalize too little range (encourage some movement across octaves).
    - Penalize excessive repetition.
    """
    score = 0.0

    # Scale membership
    for m in melody:
        if m in allowed_midis:
            score += 1.0
        else:
            score -= 5.0

    # Motion (interval sizes)
    for a, b in zip(melody[:-1], melody[1:]):
        interval = abs(b - a)
        if interval <= 2:
            score += 1.0
        elif interval <= 5:
            score += 0.35
        else:
            score -= 0.6 * (interval - 5)

    # Pakad presence (strong reward)
    L = len(melody)
    for pak in pakads:
        plen = len(pak)
        found = False
        for i in range(L - plen + 1):
            seg = melody[i:i+plen]
            # Check if matches modulo 12 (transposition by octave)
            if all(((seg[j] - pak[j]) % 12) == 0 for j in range(plen)):
                score += 9.0
                found = True
                break
        if not found:
            # partial credit for near-matches
            for i in range(L - plen + 1):
                seg = melody[i:i+plen]
                diffs = [abs((seg[j] - pak[j]) % 12) for j in range(plen)]
                if sum(d <= 1 for d in diffs) >= plen - 1:
                    score += 3.0
                    break

    # End on tonic (Sa) reward
    if melody[-1] % 12 == scale['S'] % 12:
        score += 12.0

    # Penalize too many identical repeats
    consec = 1
    for i in range(1, L):
        if melody[i] == melody[i-1]:
            consec += 1
            if consec > 4:
                score -= (consec - 4)
        else:
            consec = 1

    # Encourage range across at least ~5 semitones
    if max(melody) - min(melody) < 5:
        score -= 5.0

    return score

# Problem
def random_melody(length=16):
    return [random.choice(allowed_midis) for _ in range(length)]


def propose(melody):
    new = melody.copy()
    L = len(new)
    op = random.random()
    if op < 0.5:
        i = random.randrange(L)
        new[i] = random.choice(allowed_midis)
    elif op < 0.8:
        i, j = random.sample(range(L), 2)
        new[i], new[j] = new[j], new[i]
    else:
        i = random.randrange(L)
        j = min(L, i + random.randint(1, 3))
        delta = random.choice([-12, 12, -1, 1])
        for k in range(i, j):
            new[k] = new[k] + delta
    return new
  
# Simulated Annealing
def simulated_annealing(length=16, iterations=5000, T0=5.0):
    current = random_melody(length)
    current_score = fitness(current)
    best = current.copy()
    best_score = current_score

    for t in range(1, iterations + 1):
        T = T0 * (1 - t / iterations)
        cand = propose(current)
        cand_score = fitness(cand)
        dE = cand_score - current_score
        # Accept if better, or accept with Boltzmann probability
        if dE > 0 or math.exp(dE / max(T, 1e-8)) > random.random():
            current, current_score = cand, cand_score
            if current_score > best_score:
                best, best_score = current.copy(), current_score
    return best, best_score

# Syntesising to generate wav file
def synthesize_wav(melody, out_path=OUTPUT_WAV, note_duration=NOTE_DURATION):
    """Simple sine-wave synthesis with a small attack envelope."""
    audio = np.zeros(int(SAMPLE_RATE * note_duration * len(melody)) + 1, dtype=np.float32)
    t_idx = 0
    for m in melody:
        freq = midi_to_freq(m)
        n_samples = int(SAMPLE_RATE * note_duration)
        t = np.linspace(0, note_duration, n_samples, False)
        envelope = np.minimum(1, 10*t) * np.exp(-2*t) + 0.02
        wave_data = np.sin(2 * np.pi * freq * t) * envelope
        audio[t_idx:t_idx + n_samples] += wave_data
        t_idx += n_samples

    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.95

    # Write 16-bit mono WAV
    with wave.open(out_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        for s in audio:
            wf.writeframes(struct.pack('<h', int(s * 32767)))

    print(f"WAV written to: {out_path}")


def write_midi(melody, out_path=OUTPUT_MIDI, tempo_bpm=60):
    mid = MidiFile()
    track = MidiTrack()
    mid.tracks.append(track)

    # Set tempo (microseconds per beat)
    tempo = mido.bpm2tempo(tempo_bpm)
    track.append(mido.MetaMessage('set_tempo', tempo=tempo))

    ticks_per_beat = mid.ticks_per_beat
    # convert seconds to ticks via tempo
    note_seconds = NOTE_DURATION
    ticks = int(mido.second2tick(note_seconds, ticks_per_beat, tempo))

    # Use channel 0, velocity 64
    for m in melody:
        track.append(Message('note_on', note=int(m), velocity=64, time=0))
        track.append(Message('note_off', note=int(m), velocity=64, time=ticks))

    mid.save(out_path)
    print(f"MIDI written to: {out_path}")

# Main File

def main():
    parser = argparse.ArgumentParser(description="Generate Bhairav melody with Simulated Annealing")
    parser.add_argument('--length', type=int, default=20, help='number of notes in melody')
    parser.add_argument('--iter', type=int, default=7000, help='simulated annealing iterations')
    parser.add_argument('--wav', action='store_true', help='write WAV file')
    parser.add_argument('--midi', action='store_true', help='write MIDI file')
    args = parser.parse_args()

    melody, score = simulated_annealing(length=args.length, iterations=args.iter)
    print(f"Best score: {score}")

    # Show the melody as sargam labels
    for i, m in enumerate(melody, start=1):
        label = pitch_to_label.get(m, f"m{m}")
        print(f"{i:2d}. {label}  (MIDI {m})")

    if args.wav:
        synthesize_wav(melody)
    if args.midi:
        write_midi(melody)

if __name__ == '__main__':
    main()
