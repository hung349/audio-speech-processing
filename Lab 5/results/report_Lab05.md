# Lab 5 — Speech enhancement, speaker recognition and ICA

> Toàn bộ tiếng nói/dữ liệu người nói trong lab này được tạo tổng hợp bằng source–filter, không phải bản ghi hay nhận dạng người thật. Điều này cho phép tái lập, nhưng không đại diện hiệu năng trên speaker thật.

## 1. Khử nhiễu

Đã tạo noise cộng ở SNR 0/5/10 dB; sai số kiểm chứng tại results/snr_verification.csv. STFT 25 ms/10 ms/NFFT=512; so sánh spectral subtraction và Wiener. Ví dụ 5 dB, β=1.5, floor=.02: SNR SS=5.99 dB, Wiener=6.22 dB. Xem figures/enhancement_spectrograms.png; thí nghiệm β/floor/SNR có trong enhancement_metrics.csv.

SNR là chỉ số khách quan; chưa có listening panel nên không kết luận naturalness hay musical-noise bằng cảm nhận. Spectral subtraction có thể tạo lỗ phổ khi gain thay đổi mạnh; floor cao giảm artifact nhưng giữ lại residual noise. Wiener gain trơn hơn nhưng có thể làm âm mờ.

## 2. Speaker identification và verification

3 speaker synthetic, 4 enrollment + 2 test mỗi người. Baseline MFCC+Δ stats/cosine identification accuracy=1.000. Ablations feature/CMN/enrollment ở speaker_ablations.csv. Threshold θ=0.900 được chọn trên test_01 dev; test_02 FAR=0.000, FRR=0.000. Không dùng test set để chọn θ. Speaker scores và CMN-related ablation dùng cùng held-out test.

Integrated speaker-ID scores của clean/noisy/SS/Wiener nằm ở integrated_speaker_id.csv.

## 3. ICA source separation

Sinh hai nguồn synthetic độc lập, trộn vào hai microphone bằng ma trận easy và near-singular; chạy FastICA chỉ trên mixture. Ma trận |correlation| được lưu/hiển thị trước ghép output, sau đó Hungarian assignment xử lý permutation; scale/sign ambiguity được căn bằng least squares để tính SNR. Xem ica_metrics.csv, figures/ica_correlations.png và ica_waveforms.png. Noisy mixture dùng 20 dB thêm noise.

Giới hạn: ICA tức thời giả định hai nguồn độc lập, không mô hình hóa phòng/reverberation; ma trận gần suy biến khiến quan sát hai microphone khó phân biệt.

## Câu hỏi báo cáo

1. Giữ pha noisy cho phép dùng pha đo được; ở SNR thấp pha bị noise chi phối nên reconstruction có thể méo.
2. β điều khiển over-subtraction; floor γ đặt ngưỡng thấp nhất. β cao giảm residual nhưng xóa cả speech bins, làm méo.
3. Wiener gain gần 1 ở speech-dominant bins và gần 0 ở noise-dominant bins.
4. Delay làm phần clean/enhanced lệch, sai số gồm chính speech signal; SNR_out bị đánh giá thấp giả tạo.
5. Identification chọn một nhãn trong danh sách; verification nhận/reject một claim, đánh giá FAR/FRR.
6. Chọn θ trên test gây optimistic leakage. Tăng θ thường giảm FAR nhưng tăng FRR.
7. MFCC chứa đặc trưng phổ bị ảnh hưởng bởi vocal tract, pitch, accent và channel nên có speaker cues.
8. CMN giảm channel offset nhưng cũng loại bỏ utterance mean vốn có thể chứa speaker cues.
9. ICA không xác định thứ tự, dấu và scale tuyệt đối của nguồn tách; cần assignment/correlation.
10. Hàng A gần tỉ lệ nhau làm det(A) gần 0; mixing khó đảo và noise amplification tăng.
11. Instantaneous mixing là hệ số cộng cùng thời điểm; phòng thực tạo convolutional/reverberant mixtures.
12. Enhancement không luôn giúp speaker-ID: lọc có thể xóa speaker cues hoặc tạo distortion; dùng số liệu integrated_speaker_id.csv để đối chiếu.

## Tái lập và giới hạn

Chạy python lab5_pipeline.py. Dataset, noisy/enhanced/separated WAV, figure, score table, FAR/FRR và ICA metrics được sinh từ đầu. Subjective listening chưa được giả lập; cần người nghe để ghi MOS/intelligibility thực tế.