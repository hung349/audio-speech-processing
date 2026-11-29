from pathlib import Path
import csv,json,math,time,warnings
import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from scipy.signal import butter,sosfilt
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay,accuracy_score
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"lab5_data"; CLEAN=DATA/"clean"; NOISE=DATA/"noise"; SEP=DATA/"separation"
OUT=ROOT/"results"/"audio"; FIG=ROOT/"results"/"figures"
FS=16000; NFFT=512; WIN=400; HOP=160
SPEAKERS=["spk01","spk02","spk03"]
PROFILES={
"spk01":(112,(520,1200,2600)),
"spk02":(153,(430,1750,2850)),
"spk03":(198,(700,1450,3100))}

def synth_speech(speaker,utt=0,duration=2.6):
    f0base,form=PROFILES[speaker]; n=int(duration*FS); t=np.arange(n)/FS
    rng=np.random.default_rng(5100+100*SPEAKERS.index(speaker)+utt)
    # Three repeated synthetic syllabic formant trajectories; speaker identity changes pitch/formants.
    syllable=.62; phase=np.zeros(n); f0=np.zeros(n); formants=np.zeros((n,3))
    sequence=[(0,.48),(0,.28),(1,.52),(2,.35),(1,.43)]
    # tile phrase-like voiced intervals with short gaps and speaker-specific spectral structure
    for j,(shift,rate) in enumerate(sequence):
        a=int((.10+j*.48)*FS); b=min(n,a+int(syllable*FS))
        if b<=a: continue
        local=np.arange(b-a)/FS
        f0seg=f0base*rate + 3*np.sin(2*np.pi*(2.5+j*.3)*local+utt*.2)
        f0[a:b]=f0seg
        fspec=np.array(form,float)*np.array([1+.10*shift,1-.07*shift,1+.04*shift])
        formants[a:b]=fspec[None,:]
    voiced=f0>0
    # Smooth phrase envelopes and add short gaps.
    env=np.zeros(n)
    for j in range(5):
        a=int((.10+j*.48)*FS); b=min(n,a+int(syllable*FS))
        if b>a:
            q=np.arange(b-a); e=np.minimum(1,q/(.025*FS))*np.minimum(1,(b-a-q)/(.035*FS))
            env[a:b]=np.maximum(env[a:b],e)
    phase[voiced]=2*np.pi*np.cumsum(f0[voiced])/FS
    y=np.zeros(n)
    for h in range(1,36):
        hz=h*f0
        gain=(np.exp(-.5*((hz-formants[:,0])/145)**2)+np.exp(-.5*((hz-formants[:,1])/180)**2)+np.exp(-.5*((hz-formants[:,2])/230)**2))/h
        y+=gain*np.sin(h*phase+.07*h)*voiced
    y*=env
    # Add soft aspiration/frication, retaining known independent source structure.
    noise=rng.normal(size=n); hp=sosfilt(butter(3,2500,btype="highpass",fs=FS,output="sos"),noise)
    y+=.025*hp*env
    y*=.18/(np.sqrt(np.mean(y*y))+1e-12)
    return y.astype(np.float64)

def create_dataset():
    for d in [CLEAN,NOISE,SEP]: d.mkdir(parents=True,exist_ok=True)
    for sp in SPEAKERS:
        (CLEAN/sp).mkdir(parents=True,exist_ok=True)
        for i in range(1,7):
            role="enroll" if i<=4 else "test"
            utterance_index=i if i<=4 else i-4
            sf.write(CLEAN/sp/f"{sp}_{role}_{utterance_index:02d}.wav",synth_speech(sp,i),FS,subtype="PCM_16")
    rng=np.random.default_rng(700)
    n=3*FS; t=np.arange(n)/FS
    fan=.025*rng.normal(size=n)+.04*np.sin(2*np.pi*120*t)+.018*np.sin(2*np.pi*240*t)
    caf=.03*rng.normal(size=n)
    for fc,start in [(400,.25),(900,1.0),(600,2.0)]:
        idx=(t>start)&(t<start+.4); caf[idx]+=.06*np.sin(2*np.pi*fc*t[idx])*np.hanning(idx.sum())
    sf.write(NOISE/"fan.wav",fan,FS,subtype="PCM_16"); sf.write(NOISE/"cafeteria.wav",caf,FS,subtype="PCM_16")
    s1=synth_speech("spk01",8,3.0); s2=synth_speech("spk02",9,3.0)
    sf.write(SEP/"source_A.wav",s1,FS,subtype="PCM_16"); sf.write(SEP/"source_B.wav",s2,FS,subtype="PCM_16")

def read_audio(path):
    x,sr=sf.read(path,dtype="float64",always_2d=True)
    if x.shape[1]>1: x=x.mean(axis=1)
    else: x=x[:,0]
    if sr!=FS: x=librosa.resample(x,orig_sr=sr,target_sr=FS)
    return x
def power(x): return float(np.mean(np.asarray(x,dtype=float)**2)+1e-15)
def snr_db(s,estimate):
    n=min(len(s),len(estimate)); s=s[:n]; e=estimate[:n]-s
    return float(10*np.log10((np.sum(s*s)+1e-15)/(np.sum(e*e)+1e-15)))
def add_noise(s,v,target):
    if len(v)<len(s): v=np.tile(v,int(np.ceil(len(s)/len(v))))
    v=v[:len(s)]
    alpha=np.sqrt(power(s)/(power(v)*10**(target/10)))
    return s+alpha*v,alpha

def stft(x):
    return librosa.stft(x,n_fft=NFFT,hop_length=HOP,win_length=WIN,window="hann")
def istft(S,n):
    return librosa.istft(S,hop_length=HOP,win_length=WIN,window="hann",length=n)
def enhance(y,noise,beta=1.5,floor=.02,method="ss"):
    Y=stft(y); N=stft(noise)
    pn=np.mean(np.abs(N)**2,axis=1,keepdims=True)
    py=np.abs(Y)**2
    if method=="ss":
        p=np.maximum(py-beta*pn,floor*pn)
        z=np.sqrt(p)*np.exp(1j*np.angle(Y))
    else:
        ps=np.maximum(py-pn,0)
        gain=ps/(ps+pn+1e-12)
        # light time/frequency smoothing reduces isolated musical-noise bins
        gain=librosa.decompose.nn_filter(gain,aggregate=np.median,metric="cosine",width=3) if False else gain
        z=gain*Y
    return istft(z,len(y))
def mfcc_embedding(x,cmn=False,with_delta=True):
    M=librosa.feature.mfcc(y=x,sr=FS,n_mfcc=20,n_fft=NFFT,win_length=WIN,hop_length=HOP,window="hann")
    if cmn: M=M-np.mean(M,axis=1,keepdims=True)
    mats=[M]
    if with_delta: mats.append(librosa.feature.delta(M,order=1,mode="nearest"))
    e=np.concatenate([a.mean(axis=1) for a in mats]+[a.std(axis=1) for a in mats])
    return e/(np.linalg.norm(e)+1e-12)
def cosine(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
def enroll_models(with_delta=True,cmn=False,count=4):
    models={}
    for sp in SPEAKERS:
        paths=sorted((CLEAN/sp).glob("*_enroll_*.wav"))[:count]
        e=np.stack([mfcc_embedding(read_audio(p),cmn,with_delta) for p in paths])
        m=e.mean(axis=0); models[sp]=m/(np.linalg.norm(m)+1e-12)
    return models
def predict(models,x,with_delta=True,cmn=False):
    e=mfcc_embedding(x,cmn,with_delta); scores={s:cosine(e,m) for s,m in models.items()}
    return max(scores,key=scores.get),scores
def snr_case():
    s=read_audio(CLEAN/"spk01"/"spk01_test_02.wav"); v=read_audio(NOISE/"fan.wav")
    records=[]; examples={}
    for target in [0,5,10]:
        y,_=add_noise(s,v,target); measured=snr_db(s,y); examples[target]=y
        for beta in [1.,1.5,2.]:
            for floor in [0.,.02,.05]:
                ss=enhance(y,v,beta,floor,"ss"); w=enhance(y,v,beta,floor,"wiener")
                records.append({"snr_target":target,"snr_measured":measured,"beta":beta,"floor":floor,
                    "ss_snr_out":snr_db(s,ss),"ss_delta_snr":snr_db(s,ss)-measured,
                    "wiener_snr_out":snr_db(s,w),"wiener_delta_snr":snr_db(s,w)-measured})
        if target==5:
            write_wav(OUT/"noisy_5dB.wav",y)
            write_wav(OUT/"enhanced_ss.wav",enhance(y,v,1.5,.02,"ss"))
            write_wav(OUT/"enhanced_wiener.wav",enhance(y,v,1.5,.02,"wiener"))
    with (ROOT/"results"/"enhancement_metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys()); w.writeheader(); w.writerows(records)
    # Main spectrogram comparison, clean/noisy/enhanced.
    y=examples[5]; ss=enhance(y,v,1.5,.02,"ss"); ww=enhance(y,v,1.5,.02,"wiener")
    fig,axs=plt.subplots(4,1,figsize=(10,10))
    for ax,x,title in zip(axs,[s,y,ss,ww],["Clean","Noisy 5 dB","Spectral subtraction","Wiener"]):
        D=np.abs(stft(x)); ax.imshow(20*np.log10(np.maximum(D,1e-7)),origin="lower",aspect="auto",cmap="magma",vmin=-75,vmax=5)
        ax.set(title=title,ylabel="Frequency bin")
    axs[-1].set_xlabel("STFT frame"); plt.tight_layout(); plt.savefig(FIG/"enhancement_spectrograms.png",dpi=145); plt.close()
    plt.figure(figsize=(7,4))
    for method,col in [("ss_snr_out","tab:blue"),("wiener_snr_out","tab:orange")]:
        vals=[np.mean([r[method] for r in records if r["snr_target"]==q and r["beta"]==1.5 and r["floor"]==.02]) for q in [0,5,10]]
        plt.plot([0,5,10],vals,"o-",label=method.replace("_snr_out",""),color=col)
    plt.xlabel("Input SNR (dB)"); plt.ylabel("Output SNR (dB)"); plt.title("Enhancement SNR"); plt.grid(alpha=.2); plt.legend(); plt.tight_layout(); plt.savefig(FIG/"enhancement_snr.png",dpi=145); plt.close()
    return s,v,examples

def write_wav(path,x):
    x=np.asarray(x,float); peak=np.max(np.abs(x))+1e-12
    if peak>.98: x=x*(.98/peak)
    sf.write(path,x,FS,subtype="PCM_16")

def speaker_experiments(s,noise,examples):
    # Baseline MFCC+delta; clean speaker models from enrollment only.
    models=enroll_models(True,False,4); rows=[]; truth=[]; pred=[]
    main_test={}
    for sp in SPEAKERS:
        x=read_audio(CLEAN/sp/f"{sp}_test_02.wav")
        p,sc=predict(models,x,True,False); truth.append(sp); pred.append(p)
        rows.append({"condition":"clean","true":sp,"pred":p,**{f"score_{k}":v for k,v in sc.items()}})
        main_test[sp]=x
    cm=confusion_matrix(truth,pred,labels=SPEAKERS)
    ConfusionMatrixDisplay(cm,display_labels=SPEAKERS).plot(cmap="Blues",values_format="d",colorbar=False)
    plt.title("Speaker identification, clean"); plt.tight_layout(); plt.savefig(FIG/"speaker_confusion.png",dpi=145); plt.close()
    # Feature/CMN/enrollment ablations on held-out test_02.
    ablations=[]
    for name,delta,cmn in [("MFCC-only",False,False),("MFCC+delta",True,False),("MFCC+delta+CMN",True,True)]:
        m=enroll_models(delta,cmn,4); yt=[]; yp=[]
        for sp in SPEAKERS:
            p,_=predict(m,main_test[sp],delta,cmn); yt.append(sp); yp.append(p)
        ablations.append({"experiment":"feature","setting":name,"accuracy":accuracy_score(yt,yp)})
    for count in [1,2,4]:
        m=enroll_models(True,False,count); yt=[]; yp=[]
        for sp in SPEAKERS:
            p,_=predict(m,main_test[sp],True,False); yt.append(sp); yp.append(p)
        ablations.append({"experiment":"enrollment","setting":count,"accuracy":accuracy_score(yt,yp)})
    # Speaker verification: test_01 is dev for threshold, test_02 is held-out final test.
    def trials(test_index):
        ts=[]
        for actual in SPEAKERS:
            x=read_audio(CLEAN/actual/f"{actual}_test_{test_index:02d}.wav")
            for claimed in SPEAKERS:
                ts.append((cosine(mfcc_embedding(x),models[claimed]),int(actual==claimed),actual,claimed))
        return ts
    dev=trials(1); test=trials(2)
    thresholds=np.linspace(-1,1,401); far=[]; frr=[]
    for th in thresholds:
        far.append(np.mean([score>=th for score,label,*_ in dev if label==0]))
        frr.append(np.mean([score<th for score,label,*_ in dev if label==1]))
    idx=int(np.argmin(np.abs(np.array(far)-np.array(frr)))); theta=float(thresholds[idx])
    tfar=np.mean([score>=theta for score,label,*_ in test if label==0]); tfrr=np.mean([score<theta for score,label,*_ in test if label==1])
    plt.figure(figsize=(7,4)); plt.plot(thresholds,far,label="FAR"); plt.plot(thresholds,frr,label="FRR"); plt.axvline(theta,color="k",ls="--",label=f"dev threshold={theta:.2f}")
    plt.xlabel("Cosine threshold"); plt.ylabel("Rate"); plt.title("Verification FAR–FRR (threshold from dev)"); plt.grid(alpha=.2); plt.legend(); plt.tight_layout(); plt.savefig(FIG/"far_frr.png",dpi=145); plt.close()
    verrows=[{"split":"dev" if j==0 else "test","theta":theta,"FAR":float(np.mean([q[0]>=theta for q in d if q[1]==0])),"FRR":float(np.mean([q[0]<theta for q in d if q[1]==1])),"EER_gap_dev":abs(far[idx]-frr[idx]) if j==0 else ""} for j,d in enumerate([dev,test])]
    # Noisy/enhanced speaker-ID on same spk01 utterance, same clean models.
    v=read_audio(NOISE/"fan.wav"); base=main_test["spk01"]
    idrows=[]
    for snr in [0,5,10]:
        y,_=add_noise(base,v,snr)
        for cond,z in [("noisy",y),("spectral_subtraction",enhance(y,v,1.5,.02,"ss")),("wiener",enhance(y,v,1.5,.02,"wiener"))]:
            p,sc=predict(models,z,True,False); idrows.append({"input_snr":snr,"condition":cond,"true":"spk01","pred":p,**{f"score_{k}":v for k,v in sc.items()}})
    for filename,data in [("speaker_id_scores.csv",rows),("speaker_ablations.csv",ablations),("verification_metrics.csv",verrows),("integrated_speaker_id.csv",idrows)]:
        with (ROOT/"results"/filename).open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
    return accuracy_score(truth,pred),theta,float(tfar),float(tfrr),ablations,idrows

def separate(A,S,noise_snr=None):
    X=A@S
    if noise_snr is not None:
        rng=np.random.default_rng(912); n=rng.normal(size=X.shape)
        n*=np.sqrt(np.mean(X*X,axis=1,keepdims=True)/(10**(noise_snr/10)*(np.mean(n*n,axis=1,keepdims=True)+1e-12)))
        X=X+n
    model=FastICA(n_components=2,whiten="unit-variance",random_state=0,max_iter=2000,tol=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",ConvergenceWarning)
        Y=model.fit_transform(X.T).T
    C=np.abs(np.corrcoef(np.vstack([S,Y]))[:2,2:])
    ri,ci=linear_sum_assignment(-C)
    aligned=np.zeros_like(S); pairs=[]
    for i,j in zip(ri,ci):
        y=Y[j]; scale=np.dot(S[i],y)/(np.dot(y,y)+1e-12); aligned[i]=y*scale
        pairs.append((i,j,float(C[i,j])))
    return X,Y,aligned,C,pairs
def ica_experiments():
    s1=read_audio(SEP/"source_A.wav"); s2=read_audio(SEP/"source_B.wav"); L=min(len(s1),len(s2))
    S=np.vstack([s1[:L]/(np.sqrt(power(s1[:L]))+1e-12),s2[:L]/(np.sqrt(power(s2[:L]))+1e-12)])
    matrices={"easy":np.array([[1.,.6],[.4,1.]]),"near_singular":np.array([[1.,.95],[.9,1.]])}
    rows=[]; first=None
    for name,A in matrices.items():
        X,Y,Z,C,pairs=separate(A,S)
        rows.append({"matrix":name,"determinant":np.linalg.det(A),"abs_corr_00":C[0,0],"abs_corr_01":C[0,1],
          "abs_corr_10":C[1,0],"abs_corr_11":C[1,1],"matched_mean_abs_corr":np.mean([p[2] for p in pairs]),
          "matched_snr_source1":snr_db(S[0],Z[0]),"matched_snr_source2":snr_db(S[1],Z[1])})
        if name=="easy": first=(A,X,Y,Z,C,pairs)
    A,X,Y,Z,C,pairs=first
    sf.write(OUT/"mix_mic1.wav",X[0],FS,subtype="PCM_16"); sf.write(OUT/"mix_mic2.wav",X[1],FS,subtype="PCM_16")
    write_wav(OUT/"separated_1.wav",Z[0]); write_wav(OUT/"separated_2.wav",Z[1])
    # Noisy mixture robustness under the easy matrix.
    Xn,Yn,Zn,Cn,pn=separate(A,S,20)
    rows.append({"matrix":"easy_plus_20dB_noise","determinant":np.linalg.det(A),"abs_corr_00":Cn[0,0],"abs_corr_01":Cn[0,1],
      "abs_corr_10":Cn[1,0],"abs_corr_11":Cn[1,1],"matched_mean_abs_corr":np.mean([p[2] for p in pn]),
      "matched_snr_source1":snr_db(S[0],Zn[0]),"matched_snr_source2":snr_db(S[1],Zn[1])})
    write_wav(OUT/"separated_noisy_1.wav",Zn[0]); write_wav(OUT/"separated_noisy_2.wav",Zn[1])
    with (ROOT/"results"/"ica_metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    fig,axs=plt.subplots(2,2,figsize=(8,7))
    for ax,mat,title in [(axs[0,0],C,"|corr| easy mixture"),(axs[0,1],Cn,"|corr| noisy mixture"),
                         (axs[1,0],np.abs(np.corrcoef(np.vstack([S,Z]))[:2,2:]),"matched clean"),
                         (axs[1,1],np.abs(np.corrcoef(np.vstack([S,Zn]))[:2,2:]),"matched noisy")]:
        ax.imshow(mat,vmin=0,vmax=1,cmap="Blues"); ax.set(title=title,xlabel="ICA output",ylabel="Reference")
        for i in range(2):
            for j in range(2): ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center")
    plt.tight_layout(); plt.savefig(FIG/"ica_correlations.png",dpi=145); plt.close()
    fig,axs=plt.subplots(4,1,figsize=(10,8))
    for ax,x,title in zip(axs,[S[0],S[1],X[0],Z[pairs[0][1]]],["Source A","Source B","Mic 1 mixture","One ICA estimate"]):
        ax.plot(np.arange(len(x))/FS,x,lw=.4); ax.set(title=title,xlabel="Time (s)",ylabel="Amplitude"); ax.grid(alpha=.2)
    plt.tight_layout(); plt.savefig(FIG/"ica_waveforms.png",dpi=145); plt.close()
    return rows

def main():
    for d in [OUT,FIG]: d.mkdir(parents=True,exist_ok=True)
    create_dataset()
    s,v,examples=snr_case()
    idacc,theta,far,frr,ablations,idrows=speaker_experiments(s,v,examples)
    icarows=ica_experiments()
    # Input/output waveform and noisy SNR verification table.
    snrrows=[]
    for q,y in examples.items(): snrrows.append({"target_snr_db":q,"measured_snr_db":snr_db(s,y),"error_db":snr_db(s,y)-q})
    with (ROOT/"results"/"snr_verification.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=snrrows[0].keys()); w.writeheader(); w.writerows(snrrows)
    ssrow=next(r for r in __import__("csv").DictReader((ROOT/"results"/"enhancement_metrics.csv").open(encoding="utf-8-sig")) if r["snr_target"]=="5" and r["beta"]=="1.5" and r["floor"]=="0.02")
    md=["# Lab 5 — Speech enhancement, speaker recognition and ICA","",
    "> Toàn bộ tiếng nói/dữ liệu người nói trong lab này được tạo tổng hợp bằng source–filter, không phải bản ghi hay nhận dạng người thật. Điều này cho phép tái lập, nhưng không đại diện hiệu năng trên speaker thật.","",
    "## 1. Khử nhiễu","",
    f"Đã tạo noise cộng ở SNR 0/5/10 dB; sai số kiểm chứng tại results/snr_verification.csv. STFT 25 ms/10 ms/NFFT=512; so sánh spectral subtraction và Wiener. Ví dụ 5 dB, β=1.5, floor=.02: SNR SS={float(ssrow['ss_snr_out']):.2f} dB, Wiener={float(ssrow['wiener_snr_out']):.2f} dB. Xem figures/enhancement_spectrograms.png; thí nghiệm β/floor/SNR có trong enhancement_metrics.csv.","",
    "SNR là chỉ số khách quan; chưa có listening panel nên không kết luận naturalness hay musical-noise bằng cảm nhận. Spectral subtraction có thể tạo lỗ phổ khi gain thay đổi mạnh; floor cao giảm artifact nhưng giữ lại residual noise. Wiener gain trơn hơn nhưng có thể làm âm mờ.","",
    "## 2. Speaker identification và verification","",
    f"3 speaker synthetic, 4 enrollment + 2 test mỗi người. Baseline MFCC+Δ stats/cosine identification accuracy={idacc:.3f}. Ablations feature/CMN/enrollment ở speaker_ablations.csv. Threshold θ={theta:.3f} được chọn trên test_01 dev; test_02 FAR={far:.3f}, FRR={frr:.3f}. Không dùng test set để chọn θ. Speaker scores và CMN-related ablation dùng cùng held-out test.","",
    "Integrated speaker-ID scores của clean/noisy/SS/Wiener nằm ở integrated_speaker_id.csv.","",
    "## 3. ICA source separation","",
    "Sinh hai nguồn synthetic độc lập, trộn vào hai microphone bằng ma trận easy và near-singular; chạy FastICA chỉ trên mixture. Ma trận |correlation| được lưu/hiển thị trước ghép output, sau đó Hungarian assignment xử lý permutation; scale/sign ambiguity được căn bằng least squares để tính SNR. Xem ica_metrics.csv, figures/ica_correlations.png và ica_waveforms.png. Noisy mixture dùng 20 dB thêm noise.","",
    "Giới hạn: ICA tức thời giả định hai nguồn độc lập, không mô hình hóa phòng/reverberation; ma trận gần suy biến khiến quan sát hai microphone khó phân biệt.","",
    "## Câu hỏi báo cáo","","1. Giữ pha noisy cho phép dùng pha đo được; ở SNR thấp pha bị noise chi phối nên reconstruction có thể méo.","2. β điều khiển over-subtraction; floor γ đặt ngưỡng thấp nhất. β cao giảm residual nhưng xóa cả speech bins, làm méo.","3. Wiener gain gần 1 ở speech-dominant bins và gần 0 ở noise-dominant bins.","4. Delay làm phần clean/enhanced lệch, sai số gồm chính speech signal; SNR_out bị đánh giá thấp giả tạo.","5. Identification chọn một nhãn trong danh sách; verification nhận/reject một claim, đánh giá FAR/FRR.","6. Chọn θ trên test gây optimistic leakage. Tăng θ thường giảm FAR nhưng tăng FRR.","7. MFCC chứa đặc trưng phổ bị ảnh hưởng bởi vocal tract, pitch, accent và channel nên có speaker cues.","8. CMN giảm channel offset nhưng cũng loại bỏ utterance mean vốn có thể chứa speaker cues.","9. ICA không xác định thứ tự, dấu và scale tuyệt đối của nguồn tách; cần assignment/correlation.","10. Hàng A gần tỉ lệ nhau làm det(A) gần 0; mixing khó đảo và noise amplification tăng.","11. Instantaneous mixing là hệ số cộng cùng thời điểm; phòng thực tạo convolutional/reverberant mixtures.","12. Enhancement không luôn giúp speaker-ID: lọc có thể xóa speaker cues hoặc tạo distortion; dùng số liệu integrated_speaker_id.csv để đối chiếu.","",
    "## Tái lập và giới hạn","","Chạy python lab5_pipeline.py. Dataset, noisy/enhanced/separated WAV, figure, score table, FAR/FRR và ICA metrics được sinh từ đầu. Subjective listening chưa được giả lập; cần người nghe để ghi MOS/intelligibility thực tế."]
    (ROOT/"results"/"report_Lab05.md").write_text("\n".join(md),encoding="utf-8")
    print({"speaker_id_accuracy":idacc,"verification_threshold":theta,"test_far":far,"test_frr":frr,
           "ica_matched_corr":icarows[0]["matched_mean_abs_corr"],"snr_check":snrrows})
if __name__=="__main__": main()

