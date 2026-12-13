# AI-Powered Grocery Shopping Assistant

An egocentric, real-time multimodal AI assistant for grocery shopping. By combining wearable video (GoPro Hero 8) with open-vocabulary object detection (YOLO-World) and natural language recipe parsing, the assistant dynamically identifies required recipe ingredients on store shelves, filters transient false alarms via multi-frame temporal voting, and maintains a live shopping checklist.

---

## Team Members

- **Olina Zheng** (`oz36`)
- **Shannon Liu** (`sjl356`)
- **Paige Yun** (`phy6`)

---

## System Architecture

```
[ Recipe Text ]
       │
       ▼
[ NLP Ingredient Parser ]  ──► Extracts clean food items: ['red onion', 'garlic', 'mozzarella']
       │
       ▼
[ YOLO-World set_classes ] ──► Encodes text vocabulary into detection head once (offline)
       │
       ▼
[ GoPro Hero 8 Video Feed ]──► Streams 1080p @ 30 FPS over USB-C via GoPro Webcam app
       │
       ▼
[ Real-Time Inference ]    ──► YOLO-World on Apple Silicon MPS (Metal GPU)
       │
       ▼
[ Temporal Voting Filter ] ──► Sustained N-frame confirmation to prevent flicker
       │
       ▼
[ Shopping Checklist HUD ] ──► Live visual overlay & auditory notifications
```

---

## Project Structure

```
ai-powered-shopping/
├── README.md                        # Project overview & documentation
├── project_proposal.md              # Formal CS 4701 Milestone 2 proposal
├── milestone3_status_report.md      # Milestone 3 status report
├── requirements.txt                 # Python package dependencies
├── .gitignore                       # Files and directories ignored by Git
├── recipes/                         # Sample recipes
├── src/
│   ├── __init__.py
│   ├── main.py                      # Main CLI pipeline & telemetry logging
│   ├── camera.py                    # AVFoundation live stream & offline video replay
│   ├── recipe_parser.py             # CRF NLP parser, scaling, allergens, MiniLM canonicalizer
│   ├── detector.py                  # YOLO-World v2 open-vocabulary detector (MPS/CUDA/CPU)
│   ├── tracker.py                   # Two-stage temporal voting & checklist state tracker
│   ├── audio.py                     # Rate-limited macOS spoken & chime notifications
│   └── ui.py                        # OpenCV HUD checklist & bounding-box overlay
├── tests/                           # Unit tests (13 tests across parser, tracker, audio, replay)
└── benchmarks/                      # Reproducible NLP, CV/temporal ablation, & user study scripts
```

---

## Setup & Quickstart

### Prerequisites
- macOS with Python 3.10+ (Apple Silicon MPS supported out of the box)
- GoPro Hero 8 Black connected via USB-C with the **GoPro Webcam** desktop app running (optional if replaying recorded video via `--video`)

### Installation
```bash
git clone https://github.com/shannon-jliu/ai-powered-shopping.git
cd ai-powered-shopping
pip install -r requirements.txt
```

---

## Usage

### Live Camera Mode (GoPro / FaceTime)
```bash
# Scan connected cameras
python -m src.main --scan

# Run live assistant with default pasta recipe
python -m src.main --camera 0 --recipe recipes/sample_pasta.txt

# Scale recipe to 2x servings and warn on dairy/gluten allergens
python -m src.main --camera 0 --servings 2 --allergens dairy,gluten
```

### Offline Video Replay & Telemetry Mode
```bash
python -m src.main --video path/to/shopping.mp4 --conf 0.12 --frames 3 --log-events run_events.json
```

**Interactive Controls:**
- `SPACE` or `c`: Confirm currently spotted (`[SPOTTED]`) items into your cart (`[IN CART]`)
- `1`–`9`: Manually check or uncheck any checklist item
- `q` or `ESC`: Quit and print the shopping session summary

---

## Testing & Benchmarks

```bash
# Run all unit tests
python -m unittest discover -s tests -v

# Run 50-recipe NLP + semantic canonicalization benchmark
python -m benchmarks.eval_nlp

# Run CV + temporal voting ablation benchmark
python -m benchmarks.eval_cv_temporal

# Analyze A/B user study & NASA-TLX results from CSV
python -m benchmarks.analyze_user_study --csv benchmarks/user_study_template.csv
```
