# Andaaz Se

**Turn Dadi's running cooking commentary into a step-by-step recipe a first-timer can actually follow.**

Built for **Amazon Winter Hack**, *Andaaz Se* solves two core multimodal gaps in heirloom home-cooking videos:
1. **Asynchronous Speech-to-Action Alignment:** When Dadi says *"thoda sa ghee daal do"* 2–3 seconds before or after actually pouring, cross-modal temporal attention aligns her words to the exact visual action window—and filters out retrospective prep chatter (*"pehle maine gajar ghis liya tha"*).
2. **Uncalibrated Quantity & State Translation:** Translates vague units (*thoda sa, ek chutki, mutthi bhar*) into calibrated measurements with uncertainty ranges, extracts playable 3-second evidence clips, and pins critical visual checkpoints like **`ready_for_milk_glossy`** (how carrots should look before milk goes in).

## Architecture

- **`andaaz_se/features/video_features.py`**: Extracts 24-D spatiotemporal pan ROI features (color/carrot/milk ratios, specular ghee gloss, Laplacian texture granularity, hand/utensil rim entry, frame-diff motion, pre/post pan state deltas, steam haze) + silent action spike detection + OpenCV keyframe/subclip export.
- **`andaaz_se/features/audio_text.py`**: Code-mixed Hinglish/Hindi cue detector with word-level timestamp anchoring, retrospective chatter tagging, and hashing n-gram + lexical prior encoding (plus optional `faster-whisper` ASR adapter).
- **`andaaz_se/model.py`**: `AndaazMultimodalModel` (PyTorch) — Temporal Transformer visual encoder + text encoder + cross-modal temporal attention alignment + multi-task heads (`live_vs_chatter`, `action_type`, `quantity_bucket`, heteroscedastic `volume_ml`, and `cooking_state`).
- **`andaaz_se/pipeline.py`**: End-to-end inference pipeline producing `recipe.json`, `recipe.md`, keyframe PNGs, and aligned MP4 subclips (with optional Amazon Bedrock / Nova refinement hook).

## Quickstart

```bash
# 1. Train & evaluate on the MP4 cooking benchmark
python3 -m andaaz_se.train --num-train 20 --num-val 8 --epochs 35

# 2. Run end-to-end inference on the held-out demo video
python3 -m andaaz_se.cli --demo --out-dir outputs/demo_recipe

# 3. Launch the interactive Heirloom Kitchen Web UI (http://127.0.0.1:8505)
python3 -m andaaz_se.server

# 4. Run tests
pytest -v
```
