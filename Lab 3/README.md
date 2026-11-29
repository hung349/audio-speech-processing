# Lab 3 — Advanced speech recognition with HMM

This folder is separate from Lab 1 and Lab 2. It creates a reproducible offline synthetic dataset: five command-like signal classes, eight WAVs per class (six train, two test), mono PCM16 at 16 kHz. Signals are speech-like but are not natural spoken Vietnamese.

Run:

    pip install -r requirements.txt
    python lab3_hmm_pipeline.py

Open Lab03.ipynb and run all cells. Results are in outputs/report_Lab03.md and the CSV files. The diagonal Gaussian HMM, Forward-Backward/Baum-Welch, and Viterbi are implemented in NumPy/SciPy to avoid native compiler requirements on Python 3.14.

