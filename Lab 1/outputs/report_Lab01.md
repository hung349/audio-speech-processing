# Lab 1 — Phân tích và xử lý tín hiệu âm thanh số

> Dataset tạo offline: speech-like tổng hợp có harmonic/formant/fricative và melody stereo tổng hợp. Không phải giọng người thật hay nhạc thương mại; dùng để kiểm tra pipeline DSP.

## A–B. Metadata và miền thời gian

| Tín hiệu | Fs | Kênh | Thời lượng s | PCM | Peak | RMS | Energy | Clipping % |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| speech_synthetic | 44100 Hz | 1 | 6.00 | PCM_16 | 0.9200 | 0.1888 | 9436.0 | 0.000 |
| music_synthetic_stereo | 44100 Hz | 2 | 8.00 | PCM_16 | 0.7284 | 0.1966 | 13642.7 | 0.000 |

Waveform toàn tệp/đoạn đầu 1 s ở figures. Stereo được downmix bằng trung bình kênh. Hai đoạn 0.5 s có năng lượng thấp/cao ở metrics.csv.

## C. FFT

| Tín hiệu | delta-f NFFT=1024 | delta-f NFFT=8192 | Ba peak Hz |
|---|---:|---:|---|
| speech_synthetic | 43.07 | 5.38 | [306.85, 156.12, 462.96] |
| music_synthetic_stereo | 43.07 | 5.38 | [296.08, 64.6, 586.78] |

NFFT lớn làm frequency-bin spacing nhỏ hơn; zero-padding không làm tăng true resolution nếu độ dài frame giữ nguyên.

## D–E. STFT và cửa sổ

Spectrogram so sánh frame 10/25/50 ms, hop 10 ms, cùng thang màu. Frame ngắn giữ transient nhưng phân giải tần số thấp hơn. Hamming giảm side-lobe/leakage, đổi lại main-lobe rộng hơn. Xem figures/*_stft.png và *_windows.png.

## F. FIR

LPF 2 kHz và HPF 3 kHz, Hamming 201 taps. Delay nhóm 100 mẫu = 2.268 ms tại 44.1 kHz. Audio ở outputs; response và phổ trước/sau ở figures.

## G. Quantization, resampling, coding

| Tín hiệu | SNR 4b | SNR 8b | SNR 16b | PCM bit/s | PCM bytes | MP3 kbps | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| speech_synthetic | 17.49 | 40.72 | 93.87 | 705600 | 529200 | 129.3 | 5.46 |
| music_synthetic_stereo | 13.55 | 38.75 | 86.75 | 1411200 | 1411200 | 129.2 | 10.92 |

Resample 16/8 kHz dùng resample_poly có anti-aliasing. WAV lượng tử hóa lưu PCM16 nhưng mẫu đã lượng tử hiệu dụng 4/8/16 bit.

## Câu hỏi báo cáo

1. Fs=44.1 kHz có Nyquist 22.05 kHz; cao hơn giới hạn sẽ alias nếu không lọc.
2. Tăng NFFT 2048→8192 giảm bin spacing; frame không đổi nên true resolution không tăng.
3. Hamming giảm leakage/side-lobe nhưng main-lobe rộng hơn rectangular.
4. FIR 201 taps trễ 100 mẫu, khoảng 2.268 ms ở 44.1 kHz.
5. Tăng bit depth giảm bước lượng tử và thường tăng SNR; mức RMS nhỏ so với full scale dùng ít mức và giảm SNR.
6. WAV 16-bit stereo 44.1 kHz, 60 s = 10,584,000 byte (10.584 MB); MP3 128 kbps ≈960,000 byte, ratio ≈11.025:1.
7. SNR không mô hình hóa masking/thính giác. Nhiễu ngoài dải nhạy có thể giảm SNR nhưng khó nghe; lọc có thể làm mất transient dù SNR tốt hơn.

## Hạn chế

Dataset tổng hợp không thay tiếng nói/nhạc thật trong đánh giá chủ quan. MP3 được mã hóa 128 kbps bằng ffmpeg.