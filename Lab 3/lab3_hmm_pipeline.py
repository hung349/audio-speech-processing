from pathlib import Path
import csv,json,math,pickle,time
import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from scipy.signal import butter,sosfilt
from sklearn.metrics import accuracy_score,confusion_matrix,ConfusionMatrixDisplay

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"dataset"; FIG=ROOT/"figures"; OUT=ROOT/"outputs"; MODELS=ROOT/"models"
FS=16000; WIN=400; HOP=160
LABELS=["mo","dong","len","xuong","dung"]
VI={"mo":"mở","dong":"đóng","len":"lên","xuong":"xuống","dung":"dừng"}
PROFILES={
 "mo":[(520,950,2450),(760,1350,2650),(500,1050,2500)],
 "dong":[(420,850,2750),(520,1250,2250),(360,900,3000)],
 "len":[(470,2050,2900),(680,1850,2800),(510,2200,3000)],
 "xuong":[(360,720,2300),(420,1020,2600),(460,920,2000)],
 "dung":[(410,1020,2500),(520,1450,2800),(400,920,2200)]}

def create_dataset():
    rng=np.random.default_rng(303)
    for split in ["train","test"]:
        for lab in LABELS: (DATA/split/lab).mkdir(parents=True,exist_ok=True)
    for lab,phases in PROFILES.items():
        for idx in range(8):
            split="train" if idx<6 else "test"; rep=idx+1
            f0=112+17*LABELS.index(lab)+rng.normal(0,2)
            dur=float(rng.uniform(.62,.86)); start=int(.24*FS)
            n=int((.24+dur+.30)*FS); x=np.zeros(n); end=start+int(dur*FS)
            t=np.arange(end-start)/FS
            phase=2*np.pi*np.cumsum(f0+3*np.sin(2*np.pi*2.8*t))/FS
            voice=np.zeros_like(t); edges=np.linspace(0,len(t),4,dtype=int)
            for q,(f1,f2,f3) in enumerate(phases):
                a,b=edges[q],edges[q+1]; part=np.zeros(b-a)
                for h in range(1,42):
                    gain=sum(np.exp(-.5*((h*f0-f)/145)**2) for f in (f1,f2,f3))
                    part+=gain/h*np.sin(h*phase[a:b]+.11*h)
                voice[a:b]=part
            env=np.minimum(1,np.arange(len(t))/(.035*FS))*np.minimum(1,np.arange(len(t))[::-1]/(.055*FS))
            voice=voice*env/(np.max(np.abs(voice))+1e-9); x[start:end]=.65*voice
            # Class dependent onset/coda frication, plus modest recording variability.
            for pos,cut in [(start-int(.07*FS),start),(end,min(n,end+int(.07*FS)))]:
                if cut>pos:
                    noise=rng.normal(size=cut-pos)
                    noise=sosfilt(butter(3,1800+300*LABELS.index(lab),btype="highpass",fs=FS,output="sos"),noise)
                    x[pos:cut]+=.055*noise*np.sin(np.linspace(0,np.pi,cut-pos))/(np.max(np.abs(noise))+1e-9)
            x*=rng.uniform(.86,1.05); x+=rng.normal(0,.0015,len(x)); x=np.clip(x,-.98,.98)
            sf.write(DATA/split/lab/f"{lab}_{rep:02d}.wav",x,FS,subtype="PCM_16")

def extract_feature(path,static=False):
    y,_=librosa.load(str(path),sr=FS,mono=True)
    y,_=librosa.effects.trim(y,top_db=32,frame_length=WIN,hop_length=HOP)
    if len(y)<WIN: y=np.pad(y,(0,WIN-len(y)))
    y=librosa.effects.preemphasis(y,coef=.97)
    c=librosa.feature.mfcc(y=y,sr=FS,n_mfcc=13,n_fft=512,win_length=WIN,hop_length=HOP,
        window="hamming",n_mels=26,fmin=20,fmax=FS/2,center=False)
    if static: F=c.T
    else:
        d=librosa.feature.delta(c,order=1,mode="nearest")
        dd=librosa.feature.delta(c,order=2,mode="nearest")
        F=np.vstack([c,d,dd]).T
    F=(F-F.mean(axis=0,keepdims=True))/(F.std(axis=0,keepdims=True)+1e-5)
    return F.astype(float),c

class DiagGaussianHMM:
    """Left-to-right diagonal Gaussian HMM, trained by constrained Baum-Welch."""
    def __init__(self,n_states=5,n_iter=35,tol=1e-3,var_floor=.05):
        self.n_states=n_states; self.n_iter=n_iter; self.tol=tol; self.var_floor=var_floor
    def log_emit(self,X):
        dif=X[:,None,:]-self.means[None,:,:]; d=X.shape[1]
        return -.5*(d*np.log(2*np.pi)+np.sum(np.log(self.vars)[None,:,:]+dif*dif/self.vars[None,:,:],axis=2))
    def logA(self): return np.where(self.trans>0,np.log(np.maximum(self.trans,1e-300)),-np.inf)
    def fit(self,seqs):
        S,D=self.n_states,seqs[0].shape[1]; buckets=[[] for _ in range(S)]
        for X in seqs:
            cuts=np.linspace(0,len(X),S+1,dtype=int)
            for s in range(S):
                part=X[cuts[s]:max(cuts[s]+1,cuts[s+1])]
                if len(part): buckets[s].append(part)
        self.means=np.stack([np.concatenate(b).mean(axis=0) for b in buckets])
        self.vars=np.stack([np.concatenate(b).var(axis=0)+self.var_floor for b in buckets])
        self.trans=np.zeros((S,S))
        for s in range(S-1): self.trans[s,s]=.7; self.trans[s,s+1]=.3
        self.trans[-1,-1]=1.; self.start=np.zeros(S); self.start[0]=1.
        self.history=[]; A=self.logA()
        for it in range(self.n_iter):
            occ=np.zeros(S); sx=np.zeros((S,D)); sx2=np.zeros((S,D)); tc=np.zeros((S,S)); total=0.
            for X in seqs:
                E=self.log_emit(X); T=len(X); alpha=np.full((T,S),-np.inf)
                alpha[0]=np.log(np.maximum(self.start,1e-300))+E[0]
                for t in range(1,T): alpha[t]=E[t]+logsumexp(alpha[t-1][:,None]+A,axis=0)
                ll=float(logsumexp(alpha[-1])); total+=ll
                beta=np.zeros((T,S))
                for t in range(T-2,-1,-1): beta[t]=logsumexp(A+E[t+1][None,:]+beta[t+1][None,:],axis=1)
                g=np.exp(alpha+beta-ll); g/=g.sum(axis=1,keepdims=True)+1e-300
                occ+=g.sum(axis=0); sx+=g.T@X; sx2+=g.T@(X*X)
                for t in range(T-1):
                    xi=alpha[t][:,None]+A+E[t+1][None,:]+beta[t+1][None,:]-ll
                    tc+=np.exp(xi)
            self.history.append(total); self.means=sx/(occ[:,None]+1e-12)
            self.vars=np.maximum(sx2/(occ[:,None]+1e-12)-self.means**2,self.var_floor)
            for s in range(S-1):
                z=tc[s,s]+tc[s,s+1]+1e-12; stay=np.clip(tc[s,s]/z,.05,.98)
                self.trans[s,s]=stay; self.trans[s,s+1]=1-stay
            self.trans[-1,:]=0; self.trans[-1,-1]=1.; A=self.logA()
            if it and abs(self.history[-1]-self.history[-2])<self.tol: break
        self.converged=len(self.history)>1 and abs(self.history[-1]-self.history[-2])<self.tol
        return self
    def score(self,X):
        E=self.log_emit(X); A=self.logA(); S=self.n_states
        a=np.full((len(X),S),-np.inf); a[0]=np.log(np.maximum(self.start,1e-300))+E[0]
        for t in range(1,len(X)): a[t]=E[t]+logsumexp(a[t-1][:,None]+A,axis=0)
        return float(logsumexp(a[-1]))
    def decode(self,X):
        E=self.log_emit(X); A=self.logA(); T,S=len(X),self.n_states
        d=np.full((T,S),-np.inf); bp=np.zeros((T,S),int); d[0]=np.log(np.maximum(self.start,1e-300))+E[0]
        for t in range(1,T):
            v=d[t-1][:,None]+A; bp[t]=np.argmax(v,axis=0); d[t]=E[t]+np.max(v,axis=0)
        path=np.zeros(T,int); path[-1]=int(np.argmax(d[-1])); ll=float(np.max(d[-1]))
        for t in range(T-1,0,-1): path[t-1]=bp[t,path[t]]
        return ll,path

def dtw_score(X,Y):
    C=np.linalg.norm(X[:,None,:]-Y[None,:,:],axis=2); n,m=C.shape
    D=np.full((n+1,m+1),np.inf); D[0,0]=0.
    for i in range(1,n+1):
        for j in range(1,m+1): D[i,j]=C[i-1,j-1]+min(D[i-1,j],D[i,j-1],D[i-1,j-1])
    return float(D[n,m]/(n+m))
def files(split,lab): return sorted((DATA/split/lab).glob("*.wav"))
def loadsets(static=False):
    tr={l:[extract_feature(p,static)[0] for p in files("train",l)] for l in LABELS}
    te={l:[(p,extract_feature(p,static)[0]) for p in files("test",l)] for l in LABELS}
    return tr,te
def train_models(train,S=5,n_iter=30):
    models={}; total=0.
    for lab,seqs in train.items():
        t=time.perf_counter(); models[lab]=DiagGaussianHMM(S,n_iter).fit(seqs); total+=time.perf_counter()-t
    return models,total
def score_all(models,X): return {l:m.score(X) for l,m in models.items()}
def eval_models(models,test):
    yt=[]; yp=[]; rows=[]; scores=[]
    for lab in LABELS:
        for p,X in test[lab]:
            s=score_all(models,X); rank=sorted(s.items(),key=lambda z:z[1],reverse=True)
            yt.append(lab); yp.append(rank[0][0])
            rows.append({"file":str(p.relative_to(ROOT)),"true":lab,"pred":rank[0][0],"top1":rank[0][1],"top2":rank[1][1],"margin":rank[0][1]-rank[1][1]})
            scores.append({"file":p.name,"true":lab,**s})
    return accuracy_score(yt,yp),yt,yp,rows,scores
def save_cm(yt,yp,title,name):
    ConfusionMatrixDisplay(confusion_matrix(yt,yp,labels=LABELS),display_labels=[VI[x] for x in LABELS]).plot(cmap="Blues",values_format="d",colorbar=False)
    plt.title(title); plt.tight_layout(); plt.savefig(FIG/name,dpi=145); plt.close()
def make_lexicon_lm():
    corpus=["mo len dung","mo dong dung","dong len mo","len mo dung","xuong len dung","mo len mo","dong xuong dung","len dong mo"]
    (ROOT/"corpus.txt").write_text("\n".join(corpus)+"\n",encoding="utf-8")
    lex={l:[l.upper()+"_1",l.upper()+"_2"] for l in LABELS}
    (ROOT/"lexicon.txt").write_text("\n".join(l+" "+" ".join(lex[l]) for l in LABELS)+"\n",encoding="utf-8")
    uni={l:0 for l in LABELS}; bi={}
    for line in corpus:
        ws=line.split()
        for w in ws: uni[w]+=1
        for a,b in zip(ws,ws[1:]): bi[(a,b)]=bi.get((a,b),0)+1
    return lambda a,b,k=.5:(bi.get((a,b),0)+k)/(uni.get(a,0)+k*len(LABELS))

def run_lab():
    for d in [FIG,OUT,MODELS]: d.mkdir(parents=True,exist_ok=True)
    if not any(DATA.glob("train/*/*.wav")): create_dataset()
    meta=[]
    for split in ["train","test"]:
        for lab in LABELS:
            for p in files(split,lab):
                i=sf.info(p); meta.append({"split":split,"label":lab,"file":p.name,"fs":i.samplerate,"channels":i.channels,"duration_s":i.duration,"subtype":i.subtype,"bytes":p.stat().st_size})
    with (OUT/"dataset_metadata.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=meta[0].keys()); w.writeheader(); w.writerows(meta)
    train,test=loadsets(False); strn,stest=loadsets(True)
    fig,axs=plt.subplots(2,3,figsize=(12,6))
    for row,lab in enumerate(["mo","len"]):
        _,c=extract_feature(files("train",lab)[0])
        for col,(mat,title) in enumerate([(c,"MFCC"),(librosa.feature.delta(c,order=1,mode="nearest"),"Delta"),(librosa.feature.delta(c,order=2,mode="nearest"),"Delta²")]):
            axs[row,col].imshow(mat,origin="lower",aspect="auto",cmap="magma"); axs[row,col].set(title=f"{VI[lab]}: {title}",xlabel="Frame",ylabel="Coefficient")
    plt.tight_layout(); plt.savefig(FIG/"dynamic_features.png",dpi=145); plt.close()
    tic=time.perf_counter(); models,train_s=train_models(train,5,35); train_s=time.perf_counter()-tic
    with (MODELS/"whole_word_hmms.pkl").open("wb") as f: pickle.dump(models,f)
    for l,m in models.items(): np.savetxt(MODELS/f"{l}_transition_matrix.csv",m.trans,delimiter=",",fmt="%.6f")
    hmm_acc,yt,yp,rows,scores=eval_models(models,test)
    for filename,data in [("hmm_scores.csv",scores),("test_predictions.csv",rows)]:
        with (OUT/filename).open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
    save_cm(yt,yp,"5-state Gaussian HMM","hmm_confusion.png")
    fig,axs=plt.subplots(1,2,figsize=(10,4)); axs[0].imshow(models["mo"].trans,cmap="Blues",vmin=0,vmax=1)
    axs[0].set(title="Left-to-right transition matrix",xlabel="Next state",ylabel="Current state")
    for i,j in zip(*np.where(models["mo"].trans>0)): axs[0].text(j,i,f"{models['mo'].trans[i,j]:.2f}",ha="center",va="center")
    axs[1].plot(models["mo"].history,marker="o"); axs[1].set(title="Baum-Welch log likelihood",xlabel="Iteration",ylabel="Train log likelihood"); axs[1].grid(alpha=.2)
    plt.tight_layout(); plt.savefig(FIG/"hmm_topology_convergence.png",dpi=145); plt.close()
    for lab in ["mo","len"]:
        p,X=test[lab][0]; ll,path=models[lab].decode(X)
        plt.figure(figsize=(9,3)); plt.step(np.arange(len(path)),path,where="post"); plt.yticks(range(5))
        plt.xlabel("Frame"); plt.ylabel("State"); plt.title(f"Viterbi {p.name}, logp={ll:.1f}"); plt.grid(alpha=.2)
        plt.tight_layout(); plt.savefig(FIG/f"viterbi_{lab}.png",dpi=145); plt.close()
    # Static MFCC + DTW baseline on precisely the same held-out files.
    dyt=[]; dyp=[]; drows=[]; dt=0.
    for lab in LABELS:
        for p,X in stest[lab]:
            t=time.perf_counter(); sc={w:min(dtw_score(X,T) for T in strn[w]) for w in LABELS}; dt+=time.perf_counter()-t
            rank=sorted(sc.items(),key=lambda z:z[1]); dyt.append(lab); dyp.append(rank[0][0]); drows.append({"file":p.name,"true":lab,"pred":rank[0][0],"distance":rank[0][1]})
    dtw_acc=accuracy_score(dyt,dyp); save_cm(dyt,dyp,"Static MFCC + DTW","dtw_confusion.png")
    ex=[]
    for S in [3,5,7]:
        tic=time.perf_counter(); mm,_=train_models(train,S,25); a,*_=eval_models(mm,test)
        ex.append({"experiment":"state_count","setting":S,"accuracy":a,"train_s":time.perf_counter()-tic})
    tic=time.perf_counter(); sm,_=train_models(strn,5,30); a13,*_=eval_models(sm,stest)
    ex.extend([{"experiment":"feature","setting":"13 MFCC","accuracy":a13,"train_s":time.perf_counter()-tic},
               {"experiment":"feature","setting":"39 MFCC+delta+delta2","accuracy":hmm_acc,"train_s":train_s}])
    with (OUT/"experiments.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=ex[0].keys()); w.writeheader(); w.writerows(ex)
    with (OUT/"dtw_predictions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=drows[0].keys()); w.writeheader(); w.writerows(drows)
    # Mismatch: held-out utterances with reproducible additive noise at 15 dB SNR.
    nyt=[]; nyp=[]; nf=OUT/"noise_test"; nf.mkdir(exist_ok=True)
    for lab in LABELS:
        for p,_ in test[lab]:
            y,sr=sf.read(p); seed=sum((i+1)*ord(c) for i,c in enumerate(p.name)); rng=np.random.default_rng(seed)
            z=rng.normal(size=len(y)); z*=np.sqrt(np.mean(y*y)/(10**1.5*np.mean(z*z)))
            npth=nf/p.name; sf.write(npth,np.clip(y+z,-1,1),sr)
            X,_=extract_feature(npth); ss=score_all(models,X); nyt.append(lab); nyp.append(max(ss,key=ss.get))
    noise_acc=accuracy_score(nyt,nyp); save_cm(nyt,nyp,"HMM with 15 dB noise","hmm_noise_confusion.png")
    # Bigram add-k LM and lambda sweep.
    prob=make_lexicon_lm(); lm_acc={}; lmrows=[]
    for weight in [0,.1,.3,1.]:
        ytrue=[]; yhat=[]
        for lab in LABELS:
            prev=LABELS[(LABELS.index(lab)-1)%len(LABELS)]
            for p,X in test[lab]:
                sc=score_all(models,X); total={w:sc[w]/len(X)+weight*np.log(prob(prev,w)) for w in LABELS}
                chosen=max(total,key=total.get); ytrue.append(lab); yhat.append(chosen)
                if weight==.3: lmrows.append({"file":p.name,"previous":prev,"true":lab,"prediction":chosen,"lambda":weight,**{f"score_{w}":total[w] for w in LABELS}})
        lm_acc[weight]=accuracy_score(ytrue,yhat)
    with (OUT/"lm_reranking.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=lmrows[0].keys()); w.writeheader(); w.writerows(lmrows)
    lines=["# Lab 3 — Nhận dạng tiếng nói nâng cao với HMM","",
    "> Dataset tổng hợp offline: tín hiệu speech-like có harmonic/formant, không phải phát âm tiếng Việt tự nhiên. Kết quả minh họa pipeline, không phải đánh giá ASR thực.","",
    "## A. Dataset và features","",
    f"5 lớp; {len(meta)} WAV mono PCM16, 16 kHz; mỗi lớp 6 train + 2 test, không trùng utterance. Features 13 MFCC + Δ + Δ² = 39 chiều, energy trim và CMVN theo từng utterance. Heatmap tại figures/dynamic_features.png.","",
    "## B–D. Gaussian HMM",
    f"Diagonal Gaussian HMM trái-sang-phải, 5 state/lớp; train bằng Baum–Welch, decode Viterbi. Test accuracy={hmm_acc:.3f}; train time={train_s:.2f}s. Xem acoustic scores, confusion, transition matrix, convergence và Viterbi paths.",
    "Môi trường hiện có Python 3.14; hmmlearn cần biên dịch native extension nhưng thiếu MSVC. Để pipeline chạy được, phần Gaussian HMM, Forward–Backward/Baum–Welch và Viterbi được cài đặt tường minh bằng NumPy/SciPy; topology chỉ self/next-state.","",
    "## E. DTW baseline","",
    f"Cùng split: static MFCC+DTW accuracy={dtw_acc:.3f}; HMM 39-D accuracy={hmm_acc:.3f}. HMM train={train_s:.2f}s; toàn bộ DTW test={dt:.2f}s. Với data ít, DTW tránh ước lượng tham số nhưng phải giữ templates; HMM học state/emission nhưng nhạy khởi tạo và lượng dữ liệu.","",
    "## E1–E2 và robustness","",
    f"State count và 13-vs-39 features: outputs/experiments.csv. Noise mismatch 15 dB SNR accuracy={noise_acc:.3f}; confusion tại figures/hmm_noise_confusion.png. Full covariance không thử vì chỉ 6 mẫu train/lớp chưa đủ để ước lượng 39×39 covariance ổn định.","",
    "## F–G. Lexicon và bigram","",
    "lexicon.txt dùng placeholder phone symbols SYN_* vì PDF không cung cấp phone inventory; đây không phải phiên âm chuẩn. corpus.txt minh họa unigram/bigram và add-k smoothing k=.5. Re-ranking: score=logP(X|model)/T + λ logP(word|prev), λ=0,.1,.3,1. Accuracy: "+", ".join(f"{k:g}:{v:.3f}" for k,v in lm_acc.items())+". Chi tiết λ=.3 tại outputs/lm_reranking.csv.","",
    "## Câu hỏi báo cáo","",
    "1. Forward dùng log-sum-exp để cộng likelihood mọi state path; Viterbi dùng max để lấy path tốt nhất.","2. γ_t(i) là posterior responsibility của state i cho frame t; ξ_t(i,j) là responsibility của chuyển i→j.","3. Baum–Welch mắc local optimum do khởi tạo, data ít/mất cân bằng, quá nhiều state hoặc emission không phù hợp.","4. Diagonal covariance chỉ cần D variance thay D(D+1)/2 tham số nên giảm overfit khi data ít.","5. Delta đưa local motion vào emission mà giả thiết độc lập có điều kiện không biểu diễn trực tiếp.","6. Whole-word HMM không cần lexicon; phone/subword HMM cần từ điển ánh xạ từ sang chuỗi phone.","7. Self-loop cho state giữ nhiều frame hơn, hỗ trợ từ được nói chậm.","8. Cùng utterance, chia log-likelihood cho T không đổi argmax; hữu ích khi threshold hoặc so khác độ dài.","9. DTW path căn chỉnh frame của hai chuỗi; Viterbi path là chuỗi latent state của một model.","10. Closed set luôn chọn một nhãn; reject dùng ngưỡng log-likelihood/frame và top1-top2 margin, calibrate trên unknown validation.","",
    "## Tái lập","","Cài dependencies theo requirements.txt rồi chạy python lab3_hmm_pipeline.py. Script tạo dataset, models, plots, CSV, audio noise sample và report."]
    (OUT/"report_Lab03.md").write_text("\n".join(lines),encoding="utf-8")
    nb={"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3"}},
        "cells":[{"cell_type":"markdown","metadata":{},"source":["# Lab 3 — Gaussian HMM for isolated commands\n","Rebuild synthetic data, compute MFCC and deltas, train left-to-right Gaussian HMMs with Baum–Welch, decode Viterbi, compare DTW, and evaluate LM/noise. Synthetic speech-like audio is not natural Vietnamese speech."]},
        {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["from lab3_hmm_pipeline import run_lab\n","results = run_lab()"]},
        {"cell_type":"markdown","metadata":{},"source":["See outputs/report_Lab03.md, CSV tables, figures, models, lexicon.txt and corpus.txt."]}]}
    (ROOT/"Lab03.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")
    return {"hmm_accuracy":hmm_acc,"dtw_accuracy":dtw_acc,"noise_accuracy":noise_acc,"lm":lm_acc,"train_seconds":train_s}

if __name__=="__main__": print(run_lab())

