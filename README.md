
# 🎵 AI Music Composer — Advanced Python Markov Generator

An intelligent, extensible **AI Music Composer** built entirely in **Python**, designed to generate realistic multi-voice musical compositions using **Markov Chains** and rule-based musical logic.

---

## 🚀 Features

### 🧠 AI & Composition Logic
- **Markov Chain (n-gram) learning** for melodic modeling.
- Learns from any folder of **MIDI** files — even short melodies.
- **Interval-based training** for key-invariant generation.
- **Multiple voices**: melody, bass, chords, and drums.
- **Scale & tonality system** with selectable modes (C Major, A Minor, etc.).
- **Automatic variations**: inversion, retrograde, random transposition.
- **Rhythmic pattern generation** for drums and accompaniment.

### 🎹 Output & Format
- Exports to **multi-track MIDI** files.
- Writes a companion **JSON report** (metadata, parameters, structure).
- Realistic **velocity variation** for natural-sounding playback.

### 🧩 Extendable Design
- Modular architecture: replace the Markov model with any ML model (e.g. LSTM, Transformer).
- Easy to add instruments, rhythm patterns, or harmonic rules.

---

## 🛠️ Installation

Install Python dependencies:
```bash
pip install mido python-rtmidi numpy
```

Clone or download the project:
```bash
git clone https://github.com/yourusername/ai-music-composer.git
cd ai-music-composer
```

(Optional) Add your own MIDI files for training:
```
data/
 ├── melody1.mid
 ├── melody2.mid
 └── ...
```

---

## 🎼 Usage

Run the composer directly from the command line:
```bash
python ai_music_composer.py --midi_dir data --out output.mid --bars 32 --order 4 --voices 4 --scale C_major --tempo 120
```

### Parameters
| Argument | Type | Default | Description |
|-----------|------|----------|-------------|
| `--midi_dir` | str | `data` | Folder with training MIDI files |
| `--order` | int | `4` | Markov order (n-gram size) |
| `--bars` | int | `32` | Number of bars (4/4) to generate |
| `--voices` | int | `4` | Number of parallel musical parts |
| `--seed` | int | `60` | Starting pitch (Middle C) |
| `--scale` | str | `C_major` | Musical scale or mode |
| `--tempo` | int | `120` | BPM of generated piece |
| `--out` | str | `out.mid` | Output MIDI filename |

---

## 🎧 Example

```bash
python ai_music_composer.py --midi_dir jazz_samples --out jazz_generated.mid --bars 48 --order 5 --voices 3 --scale A_minor --tempo 140
```

Output:
```
[done] File scritto: jazz_generated.mid con 3 voci, scala A_minor, tempo 140 BPM.
```

This will generate a full-length composition with melody, bass, and chord progression inspired by your training MIDI files.

---

## 🧱 Project Structure
```
ai_music_composer.py     # Main script
README.md                # This documentation
data/                    # Training MIDI folder
output.mid               # Generated MIDI
output.mid.json          # Metadata (bars, scale, tempo, etc.)
```

---

## 🧠 How It Works
1. **Data Extraction:** Parses all input MIDI files, extracts a monophonic melodic line, and quantizes durations to 1/16 notes.
2. **Learning Phase:** Converts pitches to **interval tokens** and trains an n-gram frequency model.
3. **Generation Phase:** Produces a new melodic sequence, reconstructs pitches from intervals, and applies random harmonic/rhythmic variations.
4. **Multi-Voice Synthesis:** Derives additional parts (bass, chords, drums) from the melody.
5. **Output Rendering:** Writes all tracks into a multi-track MIDI file and saves configuration metadata.

---

## 🧩 Future Enhancements
- 🎶 Add LSTM/Transformer neural composition option (PyTorch).
- 🎷 Add style-based rhythm generators (e.g. jazz swing, rock beat, EDM loop).
- 🎚️ Real-time MIDI output for live improvisation.
- 🎧 Direct audio rendering (WAV export via simple synth).

---

## 📜 License
MIT License © 2025 — Open Source Music AI Project

---

## 🤝 Contributing
Pull requests and feature suggestions are welcome! Feel free to open issues or share your generated tracks.

---

### 🎹 Example MIDI Workflow

1. Collect a few monophonic `.mid` files in `data/`.
2. Run the script to generate a 4-voice piece.
3. Open the output in **MuseScore**, **Ableton Live**, or **FL Studio**.
4. Enjoy and remix your AI-composed music!

---


