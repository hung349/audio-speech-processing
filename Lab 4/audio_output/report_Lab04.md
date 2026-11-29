# Lab 4 — Tổng hợp tiếng nói trong miền hẹp

> Dữ liệu unit được tổng hợp offline bằng source–filter; các WAV có đặc trưng âm học nhưng không phải phát âm tiếng Việt tự nhiên. Không có pretrained Vietnamese TTS model trong máy. Không tải model không rõ nguồn: backend neural bên dưới là MLP nhỏ tự huấn luyện trên tham số tổng hợp, chỉ để minh họa pipeline và không thể xem là pretrained TTS.

## A. Text normalization và inventory

Inventory có 16 unit, hai candidate mỗi unit, mono PCM16 16 kHz. Metadata duration/RMS tại lab4_data/metadata.csv; histogram tại figures/inventory_stats.png. Ví dụ normalization: Mời khách hàng số 23 đến quầy 5. → moi khach hang so hai ba den quay nam.

## B–C. Concatenation, unit selection, smoothing

raw_concat.wav ghép candidate cố định, không cross-fade; best_concat.wav chọn path tối thiểu theo DP, target cost duration/RMS và join cost phổ/RMS rồi cross-fade 15 ms. Chi tiết path tại outputs/unit_selection_costs.csv. Mean sample jump: 0ms=0.00000, 15ms=0.00000. Mean RMS jump: 0ms=0.00829, 15ms=0.01109. Mean spectral discontinuity: 0ms=1675.95, 15ms=1358.48. Xem figures/concat_boundaries.png và join_spectrograms.png.

Cross-fade giảm discontinuity nhưng nếu tăng quá dài sẽ trộn lẫn hai word-unit, làm suy yếu phụ âm ở biên. Bảng 0/5/15/30 ms ở outputs/crossfade_experiment.csv.

## D. Prosody/source–filter

F0 ước lượng từ autocorrelation của moi_01: Unit=moi_01, Fs=16000, autocorrelation lag=109 samples, F0≈146.8 Hz. Thay đổi speed 0.8×/1.2× và pitch ±2 semitone ở outputs/concat_speed_*.wav / concat_pitch_*.wav. Pitch shift có thể gây artifact; source–filter tách chu kỳ kích thích F0 khỏi spectral envelope/formant.

## E. HMM-based parameter synthesis

hmm_tts.wav sinh từ chuỗi trạng thái trái-sang-phải 3 state/unit và trajectory F0/F1 proxy. Đây là demo state-parameter có hướng dẫn, không phải HMM acoustically trained. HMM-style generation chọn/sinh trajectory tham số; concatenation phát lại waveform có sẵn. Xem figures/hmm_parameter_tracks.png.

## F. Neural backend và so sánh

Không có pretrained TTS model trong cache máy. Để tuân thủ offline và không tải model ngẫu nhiên, local_neural_demo là MLP được huấn luyện trên tham số unit tổng hợp; đầu ra neural_tts.wav là demo neural parametric, không phải neural speech synthesizer pretrained hay giọng tự nhiên. Cùng ba câu được sinh bởi unit selection, HMM demo và local MLP; latency/RTF/file size tại outputs/backend_comparison.csv.

## G. Đánh giá

Token coverage trong pipeline là 100% vì mọi token có unit, nhưng đây không phải intelligibility perceptual. MOS/naturalness/continuity cần người nghe thật; outputs/ratings_template.csv để tổ chức listening test, không điền số giả. Tín hiệu synthetic nên các nhận xét về naturalness trong report chỉ là phân tích kỹ thuật.

## Câu hỏi báo cáo

1. Các unit tự nhiên riêng lẻ có context/coarticulation khác nhau; nối thẳng gây mismatch phase, RMS, F0, formant và duration.
2. Target cost đo mức unit phù hợp vị trí/ngữ cảnh mong muốn; join cost đo tương thích biên hai unit. Chỉ tối ưu join có thể chọn unit rất êm nhưng sai từ/nhịp/mục tiêu.
3. Cross-fade dài chồng hai unit lâu, làm mờ onset/coda phụ âm và giảm intelligibility.
4. F0 do chu kỳ excitation; formant do vocal-tract filter. Tăng F0 không đồng nghĩa dịch formant nếu source và filter điều khiển riêng.
5. PSOLA đặt lại các đoạn quanh pitch epoch với khoảng cách mới rồi overlap-add; kéo dài quá mức có thể lặp chu kỳ, gây buzziness, nhất là voiced fricative.
6. Delta feature ràng buộc thay đổi giữa frame/state, giúp trajectory tham số bớt nhảy.
7. Inventory nhỏ có ít context/speaker/prosody; nhiều câu cần unit phù hợp mới nghe tự nhiên.
8. Concatenative phát lại waveform đơn vị ghi sẵn; neural TTS dự đoán biểu diễn âm học từ text và vocoder sinh waveform, tổng quát hóa nhưng cần model/data.
9. Model ngẫu nhiên không kiểm soát version/giọng/license và có thể không offline; so sánh cần model cố định trước giờ lab.
10. MOS cao nhưng intelligibility thấp chỉ hợp nội dung nghệ thuật/ambient có thể chấp nhận không hiểu lời; không hợp chỉ dẫn/an toàn.

## Tái lập và giới hạn

Chạy python lab4_tts_pipeline.py để tái tạo dataset/audio/figures/metrics. Yêu cầu pretrained neural TTS chỉ có thể hoàn tất khi có sẵn model offline phù hợp; phần local MLP hiện chỉ là minh họa.