# Lab 3 — Nhận dạng tiếng nói nâng cao với HMM

> Dataset tổng hợp offline: tín hiệu speech-like có harmonic/formant, không phải phát âm tiếng Việt tự nhiên. Kết quả minh họa pipeline, không phải đánh giá ASR thực.

## A. Dataset và features

5 lớp; 40 WAV mono PCM16, 16 kHz; mỗi lớp 6 train + 2 test, không trùng utterance. Features 13 MFCC + Δ + Δ² = 39 chiều, energy trim và CMVN theo từng utterance. Heatmap tại figures/dynamic_features.png.

## B–D. Gaussian HMM
Diagonal Gaussian HMM trái-sang-phải, 5 state/lớp; train bằng Baum–Welch, decode Viterbi. Test accuracy=1.000; train time=6.59s. Xem acoustic scores, confusion, transition matrix, convergence và Viterbi paths.
Môi trường hiện có Python 3.14; hmmlearn cần biên dịch native extension nhưng thiếu MSVC. Để pipeline chạy được, phần Gaussian HMM, Forward–Backward/Baum–Welch và Viterbi được cài đặt tường minh bằng NumPy/SciPy; topology chỉ self/next-state.

## E. DTW baseline

Cùng split: static MFCC+DTW accuracy=1.000; HMM 39-D accuracy=1.000. HMM train=6.59s; toàn bộ DTW test=1.67s. Với data ít, DTW tránh ước lượng tham số nhưng phải giữ templates; HMM học state/emission nhưng nhạy khởi tạo và lượng dữ liệu.

## E1–E2 và robustness

State count và 13-vs-39 features: outputs/experiments.csv. Noise mismatch 15 dB SNR accuracy=1.000; confusion tại figures/hmm_noise_confusion.png. Full covariance không thử vì chỉ 6 mẫu train/lớp chưa đủ để ước lượng 39×39 covariance ổn định.

## F–G. Lexicon và bigram

lexicon.txt dùng placeholder phone symbols SYN_* vì PDF không cung cấp phone inventory; đây không phải phiên âm chuẩn. corpus.txt minh họa unigram/bigram và add-k smoothing k=.5. Re-ranking: score=logP(X|model)/T + λ logP(word|prev), λ=0,.1,.3,1. Accuracy: 0:1.000, 0.1:1.000, 0.3:1.000, 1:1.000. Chi tiết λ=.3 tại outputs/lm_reranking.csv.

## Câu hỏi báo cáo

1. Forward dùng log-sum-exp để cộng likelihood mọi state path; Viterbi dùng max để lấy path tốt nhất.
2. γ_t(i) là posterior responsibility của state i cho frame t; ξ_t(i,j) là responsibility của chuyển i→j.
3. Baum–Welch mắc local optimum do khởi tạo, data ít/mất cân bằng, quá nhiều state hoặc emission không phù hợp.
4. Diagonal covariance chỉ cần D variance thay D(D+1)/2 tham số nên giảm overfit khi data ít.
5. Delta đưa local motion vào emission mà giả thiết độc lập có điều kiện không biểu diễn trực tiếp.
6. Whole-word HMM không cần lexicon; phone/subword HMM cần từ điển ánh xạ từ sang chuỗi phone.
7. Self-loop cho state giữ nhiều frame hơn, hỗ trợ từ được nói chậm.
8. Cùng utterance, chia log-likelihood cho T không đổi argmax; hữu ích khi threshold hoặc so khác độ dài.
9. DTW path căn chỉnh frame của hai chuỗi; Viterbi path là chuỗi latent state của một model.
10. Closed set luôn chọn một nhãn; reject dùng ngưỡng log-likelihood/frame và top1-top2 margin, calibrate trên unknown validation.

## Tái lập

Cài dependencies theo requirements.txt rồi chạy python lab3_hmm_pipeline.py. Script tạo dataset, models, plots, CSV, audio noise sample và report.