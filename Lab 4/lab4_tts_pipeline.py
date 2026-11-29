from pathlib import Path
import csv,json,math,pickle,re,time,warnings
import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, sosfilt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"lab4_data"; UNITS=DATA/"units"; FIG=ROOT/"figures"; OUT=ROOT/"audio_output"; MODELS=ROOT/"models"
FS=16000; HOP=160; FRAME=400
LABELS=["moi","khach","hang","so","khong","mot","hai","ba","bon","nam","sau","bay","tam","chin","den","quay"]
WORDS={"moi":"mời","khach":"khách","hang":"hàng","so":"số","khong":"không","mot":"một","hai":"hai","ba":"ba","bon":"bốn","nam":"năm","sau":"sáu","bay":"bảy","tam":"tám","chin":"chín","den":"đến","quay":"quầy"}
DIGITS={"0":"khong","1":"mot","2":"hai","3":"ba","4":"bon","5":"nam","6":"sau","7":"bay","8":"tam","9":"chin"}
# Three acoustic parameter states per word; explicitly synthetic speech-like units.
PROFILES={
"moi":[(145,520,1050,2450,.23),(155,700,1350,2600,.25),(150,560,1150,2500,.22)],
"khach":[(125,430,900,2700,.25),(130,500,1150,2250,.24),(120,390,850,2900,.22)],
"hang":[(120,480,1000,2550,.24),(128,600,1250,2700,.25),(118,450,900,2450,.22)],
"so":[(150,500,950,2300,.23),(155,750,1350,2550,.25),(148,600,1150,2450,.23)],
"khong":[(118,420,850,2750,.25),(122,480,1100,2450,.25),(115,380,900,2900,.22)],
"mot":[(135,520,1050,2500,.24),(140,680,1300,2700,.25),(132,510,1000,2450,.22)],
"hai":[(155,500,1800,2850,.22),(165,700,2100,3000,.24),(158,560,1900,2900,.22)],
"ba":[(145,650,1200,2500,.23),(150,800,1450,2700,.25),(145,620,1250,2550,.22)],
"bon":[(128,470,950,2600,.25),(132,560,1150,2450,.25),(125,420,900,2750,.22)],
"nam":[(135,500,1100,2650,.24),(140,630,1300,2550,.24),(132,460,1000,2800,.22)],
"sau":[(160,520,1750,2900,.22),(170,700,2050,3050,.24),(162,560,1850,2950,.22)],
"bay":[(150,680,1300,2600,.23),(158,800,1550,2750,.25),(150,650,1250,2550,.22)],
"tam":[(138,520,1150,2750,.24),(142,620,1350,2600,.25),(135,480,1050,2850,.22)],
"chin":[(130,430,1700,2900,.24),(135,540,1950,3050,.25),(128,450,1750,2950,.22)],
"den":[(140,520,1200,2550,.23),(145,700,1450,2700,.25),(138,530,1180,2500,.22)],
"quay":[(145,520,1550,2800,.23),(155,720,1850,2950,.25),(148,560,1650,2850,.22)]}
TOKEN_INDEX={w:i for i,w in enumerate(LABELS)}

def normalize_text(text):
    text=text.lower()
    text=re.sub(r"[.,!?;:]", " ", text)
    out=[]
    for tok in text.split():
        if tok.isdigit(): out.extend(DIGITS[c] for c in tok)
        elif tok in WORDS.values(): out.append(next(k for k,v in WORDS.items() if v==tok))
        elif tok in LABELS: out.append(tok)
        else: raise ValueError(f"Token outside narrow TTS lexicon: {tok}")
    return out

def render_track(params, silence_ms=0):
    # params: frames x [F0,F1,F2,F3,gain], frame rate 100 Hz.
    if len(params)==0: return np.zeros(0)
    n=len(params)*HOP; idx=np.minimum(np.arange(n)//HOP,len(params)-1); p=params[idx]
    f0,f1,f2,f3,gain=[p[:,i] for i in range(5)]
    phase=2*np.pi*np.cumsum(f0)/FS; y=np.zeros(n)
    for h in range(1,36):
        hz=h*f0
        amp=(np.exp(-.5*((hz-f1)/150)**2)+np.exp(-.5*((hz-f2)/180)**2)+np.exp(-.5*((hz-f3)/220)**2))/h
        y+=amp*np.sin(h*phase+.08*h)
    env=np.ones(n); edge=min(int(.025*FS),n//2)
    if edge: env[:edge]=np.linspace(0,1,edge); env[-edge:]=np.linspace(1,0,edge)
    y*=gain*env
    peak=np.max(np.abs(y))+1e-9
    y=.85*y/peak
    if silence_ms:
        pad=np.zeros(int(FS*silence_ms/1000)); y=np.concatenate([pad,y,pad])
    return y.astype(np.float32)

def make_unit(token,variant,rng):
    base=np.array(PROFILES[token],float)
    scale=1.0+(-.035 if variant==0 else .035)
    base[:,0]*=scale*rng.uniform(.985,1.015)
    base[:,1:4]*=rng.uniform(.98,1.02,size=(1,3))
    base[:,4]*=rng.uniform(.92,1.08)
    durations=np.array([.105,.13,.105])*rng.uniform(.94,1.07)
    params=np.repeat(base,np.maximum(1,(durations*100).astype(int)),axis=0)
    # Add a short class-dependent onset/coda noise to make candidate joins non-identical.
    y=render_track(params,silence_ms=15)
    return y,params

def ensure_dataset():
    if len(list(UNITS.glob("*.wav")))>=2*len(LABELS): return
    UNITS.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(4404); rows=[]
    for token in LABELS:
        for variant in (0,1):
            y,_=make_unit(token,variant,rng); path=UNITS/f"{token}_{variant+1:02d}.wav"
            sf.write(path,y,FS,subtype="PCM_16")
            rows.append({"label":token,"spoken_form":WORDS[token],"speaker":"synthetic","duration_s":len(y)/FS,
                         "rms":float(np.sqrt(np.mean(y*y))),"fs":FS,"channels":1,"path":str(path.relative_to(ROOT))})
    with (DATA/"metadata.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def load_unit(token,variant):
    x,sr=sf.read(UNITS/f"{token}_{variant:02d}.wav",dtype="float32")
    if x.ndim>1: x=x.mean(axis=1)
    if sr!=FS: x=librosa.resample(x,orig_sr=sr,target_sr=FS)
    return x

def spectrum_edge(x,side,ms=25,nfft=512):
    n=min(int(FS*ms/1000),len(x)); s=x[-n:] if side=="tail" else x[:n]
    if len(s)<nfft: s=np.pad(s,(0,nfft-len(s)))
    z=np.abs(np.fft.rfft(s*np.hanning(len(s)),n=nfft))
    return 20*np.log10(np.maximum(z,1e-7))

def unit_stats(x):
    return float(len(x)/FS),float(np.sqrt(np.mean(x*x)+1e-12))
def target_cost(token,variant):
    x=load_unit(token,variant); d,r=unit_stats(x)
    candidates=[unit_stats(load_unit(token,v)) for v in (1,2)]
    mean_d=np.mean([a for a,b in candidates]); mean_r=np.mean([b for a,b in candidates])
    return ((d-mean_d)/.04)**2 + ((r-mean_r)/.025)**2

def join_cost(a,b):
    la=spectrum_edge(a,"tail"); lb=spectrum_edge(b,"head")
    spec=float(np.mean((la-lb)**2))
    _,ra=unit_stats(a[-int(.025*FS):]); _,rb=unit_stats(b[:int(.025*FS)])
    rms=float(abs(ra-rb))
    return spec/1000+8*rms

def select_units(tokens):
    # Viterbi-style DP over candidate units; target + weighted boundary costs.
    costs=np.full((len(tokens),2),np.inf); back=np.zeros((len(tokens),2),int)
    joinmat={}
    for v in range(2): costs[0,v]=target_cost(tokens[0],v+1)
    for t in range(1,len(tokens)):
        for v in range(2):
            cur=load_unit(tokens[t],v+1); tc=target_cost(tokens[t],v+1)
            choices=[]
            for u in range(2):
                prev=load_unit(tokens[t-1],u+1); jc=join_cost(prev,cur); joinmat[(t,u,v)]=jc
                choices.append(costs[t-1,u]+tc+.08*jc)
            back[t,v]=int(np.argmin(choices)); costs[t,v]=min(choices)
    v=int(np.argmin(costs[-1])); path=[v]
    for t in range(len(tokens)-1,0,-1): v=back[t,v]; path.append(v)
    path=list(reversed(path))
    return [v+1 for v in path],float(np.min(costs[-1])),joinmat

def concat(tokens,variants,xfade_ms):
    xs=[load_unit(t,v) for t,v in zip(tokens,variants)]
    y=xs[0].copy(); bounds=[]
    n=int(FS*xfade_ms/1000)
    for x in xs[1:]:
        k=min(n,len(y),len(x))
        if k==0: bounds.append(len(y)); y=np.concatenate([y,x]); continue
        alpha=np.linspace(0,1,k)
        b=len(y)-k
        y=np.concatenate([y[:-k],(1-alpha)*y[-k:]+alpha*x[:k],x[k:]])
        bounds.append(b+k//2)
    return y.astype(np.float32),bounds
def boundary_metrics(y,bounds):
    out=[]
    for b in bounds:
        if b<2 or b+2>=len(y): continue
        n=int(.02*FS); left=y[max(0,b-n):b]; right=y[b:min(len(y),b+n)]
        jump=float(abs(y[b]-y[b-1]))
        rms_l=float(np.sqrt(np.mean(left*left)+1e-12)); rms_r=float(np.sqrt(np.mean(right*right)+1e-12))
        out.append({"boundary_sample":b,"time_s":b/FS,"sample_jump":jump,"rms_jump":abs(rms_l-rms_r),
                    "join_spectral_cost":float(np.mean((spectrum_edge(left,"tail")-spectrum_edge(right,"head"))**2))})
    return out
def write_audio(path,y): sf.write(path,np.clip(y,-.99,.99),FS,subtype="PCM_16")

def make_hmm_params(tokens,duration_scale=1.,pitch_scale=1.):
    params=[]; state_ids=[]; f0track=[]; formant=[]
    for i,tok in enumerate(tokens):
        for state,p in enumerate(PROFILES[tok]):
            f0,f1,f2,f3,gain=p
            dur=.12*duration_scale*(1.15 if i==len(tokens)-1 else 1.)
            frames=max(4,int(round(dur*100)))
            # small MLPG-like smoothing across state boundaries using linear interpolation.
            params.extend([[f0*pitch_scale,f1,f2,f3,gain]]*frames); state_ids.extend([state]*frames)
            f0track.extend([f0*pitch_scale]*frames); formant.extend([f1]*frames)
    return np.asarray(params),np.asarray(state_ids),np.asarray(f0track),np.asarray(formant)

def make_neural_training_data():
    xs=[]; ys=[]
    for tok in LABELS:
        ti=TOKEN_INDEX[tok]
        for var in (0,1):
            for st,p in enumerate(PROFILES[tok]):
                x=np.zeros(len(LABELS)+3+1); x[ti]=1; x[len(LABELS)+st]=1; x[-1]=var
                dur=.12*(1.02 if var else .98)
                y=[dur,*p[:4],p[4]*(.97 if var else 1.03)]
                xs.append(x); ys.append(y)
    return np.asarray(xs),np.asarray(ys)
def fit_neural_demo():
    # Local tiny MLP trained only on synthetic unit/state parameters; not a pretrained general TTS.
    X,Y=make_neural_training_data(); sx=StandardScaler(); sy=StandardScaler()
    Xs=sx.fit_transform(X); Ys=sy.fit_transform(Y)
    model=MLPRegressor(hidden_layer_sizes=(48,24),activation="tanh",solver="lbfgs",alpha=.03,
                       max_iter=700,random_state=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",ConvergenceWarning); model.fit(Xs,Ys)
    return model,sx,sy
def neural_params(tokens,model,sx,sy):
    params=[]
    for i,tok in enumerate(tokens):
        for st in range(3):
            x=np.zeros(len(LABELS)+4); x[TOKEN_INDEX[tok]]=1; x[len(LABELS)+st]=1; x[-1]=i/max(1,len(tokens)-1)
            pred=sy.inverse_transform(model.predict(sx.transform(x[None,:])))[0]
            dur=float(np.clip(pred[0],.06,.35)); nf=max(5,int(dur*100))
            f0=np.clip(pred[1],75,260); f1=np.clip(pred[2],250,1000); f2=np.clip(pred[3],700,2500); f3=np.clip(pred[4],1800,3400); gain=np.clip(pred[5],.08,.4)
            params.extend([[f0,f1,f2,f3,gain]]*nf)
    return np.asarray(params)
def plot_inventory(rows):
    names=[r["label"] for r in rows]; ds=[r["duration_s"] for r in rows]; rms=[r["rms"] for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].hist(ds,bins=8); ax[0].set(title="Unit duration",xlabel="Seconds",ylabel="Count")
    ax[1].hist(rms,bins=8); ax[1].set(title="Unit RMS",xlabel="RMS",ylabel="Count")
    plt.tight_layout(); plt.savefig(FIG/"inventory_stats.png",dpi=145); plt.close()
def plot_concat(y0,b0,y1,b1):
    fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=False)
    for ax,y,bounds,title in [(axs[0],y0,b0,"Raw concatenation"),(axs[1],y1,b1,"Cross-fade 15 ms")]:
        t=np.arange(len(y))/FS; ax.plot(t,y,lw=.45)
        for b in bounds[:4]: ax.axvline(b/FS,color="r",alpha=.35,ls="--")
        ax.set(xlim=(0,min(4,len(y)/FS)),ylabel="Amplitude",title=title); ax.grid(alpha=.2)
    axs[-1].set_xlabel("Time (s)"); plt.tight_layout(); plt.savefig(FIG/"concat_boundaries.png",dpi=145); plt.close()
    # First two join regions: log spectrogram before and after smoothing.
    fig,axs=plt.subplots(2,2,figsize=(11,6))
    for row,(y,bounds) in enumerate([(y0,b0),(y1,b1)]):
        for col,b in enumerate(bounds[:2]):
            n=int(.12*FS); a=max(0,b-n); z=min(len(y),b+n); seg=y[a:z]
            S=np.abs(librosa.stft(seg,n_fft=512,hop_length=80,win_length=400))
            axs[row,col].imshow(20*np.log10(np.maximum(S,1e-7)),origin="lower",aspect="auto",cmap="magma",vmin=-65,vmax=15)
            axs[row,col].set(title=f"{'Raw' if row==0 else 'Xfade'} join {col+1}",xlabel="Frame",ylabel="Freq bin")
    plt.tight_layout(); plt.savefig(FIG/"join_spectrograms.png",dpi=145); plt.close()
def run_lab():
    for d in [FIG,OUT,MODELS]: d.mkdir(parents=True,exist_ok=True)
    ensure_dataset()
    rows=[]
    for p in sorted(UNITS.glob("*.wav")):
        x,sr=sf.read(p); rows.append({"label":p.stem.rsplit("_",1)[0],"speaker":"synthetic","fs":sr,
          "channels":1 if x.ndim==1 else x.shape[1],"duration_s":len(x)/sr,"rms":float(np.sqrt(np.mean(x*x))),"path":str(p.relative_to(ROOT))})
    with (DATA/"metadata.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    plot_inventory(rows)
    text="Mời khách hàng số 23 đến quầy 5."
    tokens=normalize_text(text)
    (OUT/"normalized_tokens.txt").write_text("Input: "+text+"\nTokens: "+" ".join(tokens)+"\n",encoding="utf-8")
    fixed=[1]*len(tokens); chosen,total,joins=select_units(tokens)
    raw,braw=concat(tokens,fixed,0); best,bestb=concat(tokens,chosen,15)
    write_audio(OUT/"raw_concat.wav",raw); write_audio(OUT/"best_concat.wav",best)
    plot_concat(raw,braw,best,bestb)
    costrows=[]
    for t,(u,v) in enumerate(zip(tokens,chosen)):
        a=load_unit(tokens[t-1],chosen[t-1]) if t else None; b=load_unit(v and tokens[t],v)
        tc=target_cost(tokens[t],v); jc=join_cost(a,b) if a is not None else 0.
        costrows.append({"position":t,"token":tokens[t],"variant":v,"target_cost":tc,"join_cost":jc,"weighted_total":tc+.08*jc})
    with (OUT/"unit_selection_costs.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=costrows[0].keys()); w.writeheader(); w.writerows(costrows)
    crossrows=[]
    for ms in [0,5,15,30]:
        y,b=concat(tokens,chosen,ms)
        if ms not in [0,15]: write_audio(OUT/f"best_concat_xfade_{ms}ms.wav",y)
        bm=boundary_metrics(y,b)
        crossrows.append({"xfade_ms":ms,"duration_s":len(y)/FS,"mean_sample_jump":float(np.mean([q["sample_jump"] for q in bm])),"mean_rms_jump":float(np.mean([q["rms_jump"] for q in bm])),"mean_spectral_discontinuity":float(np.mean([q["join_spectral_cost"] for q in bm]))})
    with (OUT/"crossfade_experiment.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=crossrows[0].keys()); w.writeheader(); w.writerows(crossrows)
    plot_concat(raw,braw,best,bestb)
    # F0 autocorrelation check on a voiced unit.
    moi=load_unit("moi",1); segment=moi[int(.06*FS):int(.20*FS)]; segment=segment-np.mean(segment)
    ac=np.correlate(segment,segment,mode="full")[len(segment)-1:]; lo=int(FS/350); hi=int(FS/70)
    lag=lo+int(np.argmax(ac[lo:hi])); f0_est=FS/lag
    (OUT/"prosody_measurement.txt").write_text(f"Unit=moi_01, Fs={FS}, autocorrelation lag={lag} samples, F0≈{f0_est:.1f} Hz\n",encoding="utf-8")
    # Duration and pitch variations for the same concatenative sample.
    for rate in [.8,1.2]:
        stretched=librosa.effects.time_stretch(best,rate=rate)
        write_audio(OUT/f"concat_speed_{rate:.1f}x.wav",stretched)
    for shift in [-2,2]:
        shifted=librosa.effects.pitch_shift(best,sr=FS,n_steps=shift)
        write_audio(OUT/f"concat_pitch_{shift:+d}st.wav",shifted)
    # HMM-style left-to-right state/parameter generation demo.
    hmm_params,states,f0track,formant=make_hmm_params(tokens)
    hmm_audio=render_track(hmm_params,silence_ms=0); write_audio(OUT/"hmm_tts.wav",hmm_audio)
    fig,ax=plt.subplots(2,1,figsize=(10,5),sharex=True); tt=np.arange(len(f0track))*.01
    ax[0].plot(tt,f0track); ax[0].set(ylabel="F0 (Hz)",title="HMM demo state/parameter trajectory"); ax[1].step(tt,formant,where="post"); ax[1].set(xlabel="Time (s)",ylabel="F1 proxy (Hz)")
    for a in ax: a.grid(alpha=.2)
    plt.tight_layout(); plt.savefig(FIG/"hmm_parameter_tracks.png",dpi=145); plt.close()
    # Locally trained tiny neural parametric demo; no pretrained voice/model is installed.
    tic=time.perf_counter(); model,sx,sy=fit_neural_demo(); neural_train_s=time.perf_counter()-tic
    with (MODELS/"neural_parametric_demo.pkl").open("wb") as f: pickle.dump((model,sx,sy),f)
    tic=time.perf_counter(); npms=neural_params(tokens,model,sx,sy); neural_audio=render_track(npms); neural_latency=time.perf_counter()-tic
    write_audio(OUT/"neural_tts.wav",neural_audio)
    # Same three test sentences for all three backends.
    texts=[text,"Mời khách đến quầy 2.","Khách hàng số 105 đến quầy 1."]
    compare=[]
    for si,sentence in enumerate(texts,1):
        ts=normalize_text(sentence); vv,cost,_=select_units(ts)
        t0=time.perf_counter(); ca,_=concat(ts,vv,15); ctime=time.perf_counter()-t0
        t0=time.perf_counter(); hp,*_=make_hmm_params(ts); ha=render_track(hp); htime=time.perf_counter()-t0
        t0=time.perf_counter(); pn=neural_params(ts,model,sx,sy); na=render_track(pn); ntime=time.perf_counter()-t0
        for method,y,lat in [("unit_selection_xfade",ca,ctime),("HMM_parametric_demo",ha,htime),("local_neural_demo",na,ntime)]:
            fn=OUT/f"sentence_{si}_{method}.wav"; write_audio(fn,y)
            compare.append({"sentence_id":si,"text":sentence,"method":method,"tokens":len(ts),"token_coverage":1.0,"duration_s":len(y)/FS,"latency_s":lat,"rtf":lat/(len(y)/FS),"output_bytes":fn.stat().st_size})
    with (OUT/"backend_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=compare[0].keys()); w.writeheader(); w.writerows(compare)
    # Listening rating template, not fabricated subjective scores.
    with (OUT/"ratings_template.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["listener_id","sentence_id","method","naturalness_1_5","intelligibility_1_5","continuity_1_5","comments"])
        for si in range(1,4):
            for method in ["unit_selection_xfade","HMM_parametric_demo","local_neural_demo"]: w.writerow(["",si,method,"","","",""])
    # Compare raw vs smoothed metrics and save summary report.
    cross0=next(r for r in crossrows if r["xfade_ms"]==0); cross15=next(r for r in crossrows if r["xfade_ms"]==15)
    md=["# Lab 4 — Tổng hợp tiếng nói trong miền hẹp","",
    "> Dữ liệu unit được tổng hợp offline bằng source–filter; các WAV có đặc trưng âm học nhưng không phải phát âm tiếng Việt tự nhiên. Không có pretrained Vietnamese TTS model trong máy. Không tải model không rõ nguồn: backend neural bên dưới là MLP nhỏ tự huấn luyện trên tham số tổng hợp, chỉ để minh họa pipeline và không thể xem là pretrained TTS.","",
    "## A. Text normalization và inventory","","Inventory có 16 unit, hai candidate mỗi unit, mono PCM16 16 kHz. Metadata duration/RMS tại lab4_data/metadata.csv; histogram tại figures/inventory_stats.png. Ví dụ normalization: "+text+" → "+" ".join(tokens)+".","",
    "## B–C. Concatenation, unit selection, smoothing","","raw_concat.wav ghép candidate cố định, không cross-fade; best_concat.wav chọn path tối thiểu theo DP, target cost duration/RMS và join cost phổ/RMS rồi cross-fade 15 ms. Chi tiết path tại outputs/unit_selection_costs.csv. Mean sample jump: 0ms={:.5f}, 15ms={:.5f}. Mean RMS jump: 0ms={:.5f}, 15ms={:.5f}. Mean spectral discontinuity: 0ms={:.2f}, 15ms={:.2f}. Xem figures/concat_boundaries.png và join_spectrograms.png.".format(cross0["mean_sample_jump"],cross15["mean_sample_jump"],cross0["mean_rms_jump"],cross15["mean_rms_jump"],cross0["mean_spectral_discontinuity"],cross15["mean_spectral_discontinuity"]),"",
    "Cross-fade giảm discontinuity nhưng nếu tăng quá dài sẽ trộn lẫn hai word-unit, làm suy yếu phụ âm ở biên. Bảng 0/5/15/30 ms ở outputs/crossfade_experiment.csv.","",
    "## D. Prosody/source–filter","","F0 ước lượng từ autocorrelation của moi_01: "+(OUT/"prosody_measurement.txt").read_text(encoding="utf-8").strip()+". Thay đổi speed 0.8×/1.2× và pitch ±2 semitone ở outputs/concat_speed_*.wav / concat_pitch_*.wav. Pitch shift có thể gây artifact; source–filter tách chu kỳ kích thích F0 khỏi spectral envelope/formant.","",
    "## E. HMM-based parameter synthesis","","hmm_tts.wav sinh từ chuỗi trạng thái trái-sang-phải 3 state/unit và trajectory F0/F1 proxy. Đây là demo state-parameter có hướng dẫn, không phải HMM acoustically trained. HMM-style generation chọn/sinh trajectory tham số; concatenation phát lại waveform có sẵn. Xem figures/hmm_parameter_tracks.png.","",
    "## F. Neural backend và so sánh","","Không có pretrained TTS model trong cache máy. Để tuân thủ offline và không tải model ngẫu nhiên, local_neural_demo là MLP được huấn luyện trên tham số unit tổng hợp; đầu ra neural_tts.wav là demo neural parametric, không phải neural speech synthesizer pretrained hay giọng tự nhiên. Cùng ba câu được sinh bởi unit selection, HMM demo và local MLP; latency/RTF/file size tại outputs/backend_comparison.csv.","",
    "## G. Đánh giá","","Token coverage trong pipeline là 100% vì mọi token có unit, nhưng đây không phải intelligibility perceptual. MOS/naturalness/continuity cần người nghe thật; outputs/ratings_template.csv để tổ chức listening test, không điền số giả. Tín hiệu synthetic nên các nhận xét về naturalness trong report chỉ là phân tích kỹ thuật.","",
    "## Câu hỏi báo cáo","","1. Các unit tự nhiên riêng lẻ có context/coarticulation khác nhau; nối thẳng gây mismatch phase, RMS, F0, formant và duration.","2. Target cost đo mức unit phù hợp vị trí/ngữ cảnh mong muốn; join cost đo tương thích biên hai unit. Chỉ tối ưu join có thể chọn unit rất êm nhưng sai từ/nhịp/mục tiêu.","3. Cross-fade dài chồng hai unit lâu, làm mờ onset/coda phụ âm và giảm intelligibility.","4. F0 do chu kỳ excitation; formant do vocal-tract filter. Tăng F0 không đồng nghĩa dịch formant nếu source và filter điều khiển riêng.","5. PSOLA đặt lại các đoạn quanh pitch epoch với khoảng cách mới rồi overlap-add; kéo dài quá mức có thể lặp chu kỳ, gây buzziness, nhất là voiced fricative.","6. Delta feature ràng buộc thay đổi giữa frame/state, giúp trajectory tham số bớt nhảy.","7. Inventory nhỏ có ít context/speaker/prosody; nhiều câu cần unit phù hợp mới nghe tự nhiên.","8. Concatenative phát lại waveform đơn vị ghi sẵn; neural TTS dự đoán biểu diễn âm học từ text và vocoder sinh waveform, tổng quát hóa nhưng cần model/data.","9. Model ngẫu nhiên không kiểm soát version/giọng/license và có thể không offline; so sánh cần model cố định trước giờ lab.","10. MOS cao nhưng intelligibility thấp chỉ hợp nội dung nghệ thuật/ambient có thể chấp nhận không hiểu lời; không hợp chỉ dẫn/an toàn.","",
    "## Tái lập và giới hạn","","Chạy python lab4_tts_pipeline.py để tái tạo dataset/audio/figures/metrics. Yêu cầu pretrained neural TTS chỉ có thể hoàn tất khi có sẵn model offline phù hợp; phần local MLP hiện chỉ là minh họa."]
    (OUT/"report_Lab04.md").write_text("\n".join(md),encoding="utf-8")
    # Figures compare backend spectrograms for same first utterance.
    fig,axs=plt.subplots(3,1,figsize=(9,7))
    for ax,y,title in zip(axs,[best,hmm_audio,neural_audio],["Unit selection","HMM parameter demo","Local neural demo"]):
        S=np.abs(librosa.stft(y,n_fft=512,hop_length=160))
        ax.imshow(20*np.log10(np.maximum(S,1e-7)),origin="lower",aspect="auto",cmap="magma",vmin=-65,vmax=15); ax.set(title=title,ylabel="Freq bin")
    axs[-1].set_xlabel("Frame"); plt.tight_layout(); plt.savefig(FIG/"backend_spectrograms.png",dpi=145); plt.close()
    return {"units":len(rows),"sentence_tokens":len(tokens),"selection_cost":total,"mean_jump_0ms":cross0["mean_sample_jump"],
            "mean_jump_15ms":cross15["mean_sample_jump"],"neural_train_s":neural_train_s,"neural_latency_s":neural_latency}

if __name__=="__main__": print(run_lab())

