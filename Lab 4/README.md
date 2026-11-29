# Lab 4 — Narrow-domain speech synthesis

This folder is separate from Labs 1–3. It generates a 16-unit/two-candidate synthetic source–filter inventory offline, normalizes queue announcement text, compares fixed concatenation with DP unit selection/cross-fade, explores duration/pitch, and generates HMM-style and neural parametric demos.

Run:

    pip install -r requirements.txt
    python lab4_tts_pipeline.py

The inventory is synthetic speech-like audio, not natural Vietnamese recordings. No pretrained offline Vietnamese TTS model was installed in the environment; the local MLP backend is trained on synthetic acoustic parameters and is not a pretrained TTS system. See outputs/report_Lab04.md and outputs/ratings_template.csv. Subjective ratings are left blank for real listeners.

