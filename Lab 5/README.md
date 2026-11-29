# Lab 5 — Speech enhancement, speaker recognition and separation

Standalone Lab 5 folder. A deterministic synthetic source-filter dataset is generated offline: three speaker-like identities, two noise types and two separation sources. It is not recorded human speech.

Run:

    pip install -r requirements.txt
    python lab5_pipeline.py

Outputs include noisy/enhanced WAVs, speaker-ID/verification scores, ICA mixtures/separated audio, figures, CSVs and report. Subjective ratings are not fabricated; the report distinguishes objective measurements from listening evaluation.

