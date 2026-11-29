from pathlib import Path
import csv,json,math,subprocess
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import resample_poly,find_peaks

ROOT=Path(__file__).resolve().parent
FS=44100
AUDIO,FIG,OUT=ROOT/"audio",ROOT/"figures",ROOT/"outputs"

def create_dataset():
    AUDIO.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(457)
    x=np.zeros(FS*6)
    syll=[(.25,.55,130,(700,1200,2600)),(1,.38,145,(500,1800,2500)),(1.65,.5,125,(800,1100,2800)),
          (2.45,.42,155,(400,2100,2900)),(3.15,.5,135,(650,1400,2700)),(4,.42,150,(500,1700,2500)),(4.75,.55,128,(750,1250,2650))]
    for st,d,f0,form in syll:
        a,b=int(st*FS),int((st+d)*FS); t=np.arange(b-a)/FS
        phase=2*np.pi*np.cumsum(f0+4*np.sin(2*np.pi*3*t))/FS
        v=np.zeros_like(t)
        for h in range(1,35):
            gain=sum(np.exp(-.5*((h*f0-f)/170)**2) for f in form)
            v+=gain/h*np.sin(h*phase+.13*h)
        x[a:b]+=.32*v*np.sin(np.linspace(0,np.pi,len(t)))**.7/(np.max(np.abs(v))+1e-9)
    for st,d in [(.05,.12),(.83,.1),(1.48,.1),(2.23,.12),(3.82,.1),(4.57,.1),(5.42,.12)]:
        a,b=int(st*FS),int((st+d)*FS)
        noise=signal.sosfilt(signal.butter(4,2500,btype="highpass",fs=FS,output="sos"),rng.normal(size=b-a))
        x[a:b]+=.06*noise*np.sin(np.linspace(0,np.pi,b-a))**1.2/(np.max(np.abs(noise))+1e-9)
    x*=.92/max(np.max(np.abs(x)),1e-9)
    sf.write(AUDIO/"input_speech_synthetic.wav",x,FS,subtype="PCM_16")
    n=8*FS; t=np.arange(n)/FS; m=np.zeros((n,2))
    for j,f0 in enumerate([261.63,329.63,392,349.23,293.66,392,329.63,261.63]):
        a,b=j*FS,(j+1)*FS; u=np.arange(FS)/FS
        env=np.exp(-4.2*u)*(1-np.exp(-100*u))
        tone=sum(np.sin(2*np.pi*f0*h*u+.04*h)/h**1.35 for h in range(1,12))
        pan=.25 if j%2==0 else .75
        m[a:b,0]+=.26*env*tone*np.sqrt(1-pan); m[a:b,1]+=.26*env*tone*np.sqrt(pan)
    bass=.09*np.sin(2*np.pi*65.4*t)*(.5+.5*np.sin(2*np.pi*.5*t))
    m[:,0]+=bass; m[:,1]+=bass; m*=.88/max(np.max(np.abs(m)),1e-9)
    sf.write(AUDIO/"input_music_synthetic_stereo.wav",m,FS,subtype="PCM_16")

def db(x): return 20*np.log10(np.maximum(np.abs(x),1e-12))
def savefig(n): plt.tight_layout(); plt.savefig(FIG/n,dpi=140); plt.close()
def quant(x,b):
    q=2**(b-1)-1
    return np.round(np.clip(x,-1,1)*q)/q
def snr(x,y): return float(10*np.log10((np.sum(x*x)+1e-30)/(np.sum((x-y)**2)+1e-30)))

def process(path):
    raw,sr=sf.read(path,dtype="float64",always_2d=True); info=sf.info(path)
    x=raw.mean(axis=1); name=path.stem.replace("input_",""); dur=len(x)/sr
    peak=float(np.max(np.abs(x))); rms=float(np.sqrt(np.mean(x*x))); energy=float(np.sum(x*x))
    clip=float(np.mean(np.abs(x)>=.999)*100); t=np.arange(len(x))/sr
    fig,ax=plt.subplots(2,1,figsize=(10,6))
    ax[0].plot(t,x,lw=.35); ax[0].set(xlabel="Time (s)",ylabel="Amplitude",title=name+" waveform"); ax[0].grid(alpha=.2)
    z=t<1; ax[1].plot(t[z],x[z],lw=.5); ax[1].set(xlabel="Time (s)",ylabel="Amplitude",title="First second"); ax[1].grid(alpha=.2)
    savefig(name+"_waveform.png")
    L=round(.5*sr); H=round(.25*sr); starts=np.arange(0,max(1,len(x)-L+1),H)
    energies=np.array([np.mean(x[a:a+L]**2) for a in starts])
    lo=int(starts[np.argmin(energies)]); hi=int(starts[np.argmax(energies)]); seg=x[hi:hi+L]
    fig,axs=plt.subplots(2,1,figsize=(9,6)); peaks=[]
    for ax,nfft in zip(axs,[1024,8192]):
        S=np.abs(np.fft.rfft(seg*np.hamming(len(seg)),n=nfft)); f=np.fft.rfftfreq(nfft,1/sr)
        ax.plot(f,db(S)); ax.set(xlim=(0,10000),ylabel="Magnitude dB",title=f"NFFT {nfft}; delta-f {sr/nfft:.2f} Hz"); ax.grid(alpha=.2)
        if nfft==8192:
            p,_=find_peaks(S,distance=max(1,int(40/(sr/nfft)))); p=p[np.argsort(S[p])[-3:][::-1]]
            peaks=[round(float(f[k]),2) for k in p]
    axs[-1].set_xlabel("Frequency (Hz)"); savefig(name+"_fft.png")
    fig,axs=plt.subplots(3,1,figsize=(10,9))
    for ax,ms in zip(axs,[10,25,50]):
        ll=round(sr*ms/1000); hop=round(sr*.01)
        f,tt,S=signal.spectrogram(x,fs=sr,window="hamming",nperseg=ll,noverlap=ll-hop,nfft=2**int(np.ceil(np.log2(ll))),mode="magnitude")
        ax.pcolormesh(tt,f,db(S),shading="auto",vmin=-90,vmax=-20,cmap="magma")
        ax.set(ylim=(0,8000),ylabel="Hz",title=f"Frame {ms} ms, hop 10 ms")
    axs[-1].set_xlabel("Time (s)"); savefig(name+"_stft.png")
    f=np.fft.rfftfreq(8192,1/sr)
    plt.figure(figsize=(9,4)); plt.plot(f,db(np.fft.rfft(seg,n=8192)),label="Rectangular")
    plt.plot(f,db(np.fft.rfft(seg*np.hamming(len(seg)),n=8192)),label="Hamming")
    plt.xlim(0,8000); plt.ylim(-100,None); plt.xlabel("Frequency Hz"); plt.ylabel("Magnitude dB")
    plt.title("Rectangular vs Hamming, same frame/NFFT"); plt.legend(); plt.grid(alpha=.2); savefig(name+"_windows.png")
    taps=201; lp=signal.firwin(taps,2000,fs=sr,window="hamming"); hp=signal.firwin(taps,3000,pass_zero=False,fs=sr,window="hamming")
    yl=signal.lfilter(lp,[1],x); yh=signal.lfilter(hp,[1],x)
    sf.write(OUT/(name+"_lowpass_2k.wav"),yl,sr,subtype="PCM_16"); sf.write(OUT/(name+"_highpass_3k.wav"),yh,sr,subtype="PCM_16")
    f,hl=signal.freqz(lp,worN=8192,fs=sr); _,hh=signal.freqz(hp,worN=8192,fs=sr)
    plt.figure(figsize=(9,4)); plt.plot(f,db(hl),label="LPF 2 kHz"); plt.plot(f,db(hh),label="HPF 3 kHz")
    plt.xlabel("Frequency Hz"); plt.ylabel("Gain dB"); plt.ylim(-100,5); plt.title("FIR response, 201 taps"); plt.legend(); plt.grid(alpha=.2); savefig(name+"_filter_response.png")
    ys=yl[hi:hi+len(seg)]
    fft_f=np.fft.rfftfreq(8192,1/sr)
    plt.figure(figsize=(9,4)); plt.plot(fft_f,db(np.fft.rfft(seg*np.hamming(len(seg)),n=8192)),label="Before")
    plt.plot(fft_f,db(np.fft.rfft(ys*np.hamming(len(ys)),n=8192)),label="After LPF"); plt.xlim(0,10000)
    plt.xlabel("Frequency Hz"); plt.ylabel("Magnitude dB"); plt.title("Spectrum before/after"); plt.legend(); plt.grid(alpha=.2); savefig(name+"_filter_spectrum.png")
    qs={}
    for b in [4,8,16]:
        y=quant(x,b); qs[b]=snr(x,y); sf.write(OUT/(f"{name}_{b}bit.wav"),y,sr,subtype="PCM_16")
    res={}
    for target in [16000,8000]:
        g=math.gcd(sr,target); res[target]=resample_poly(x,target//g,sr//g)
        sf.write(OUT/(f"{name}_{target}Hz.wav"),res[target],target,subtype="PCM_16")
    fig,axs=plt.subplots(3,1,figsize=(9,7))
    for ax,y,rate,title in [(axs[0],x,sr,"Original"),(axs[1],res[16000],16000,"16 kHz"),(axs[2],res[8000],8000,"8 kHz")]:
        y=y[:2*rate]; sp=np.abs(np.fft.rfft(y*np.hamming(len(y)),n=8192)); fq=np.fft.rfftfreq(8192,1/rate)
        ax.plot(fq,db(sp)); ax.set(xlim=(0,8000),ylabel="dB",title=title); ax.grid(alpha=.2)
    axs[-1].set_xlabel("Frequency Hz"); savefig(name+"_resampling.png")
    mp3=OUT/(name+"_128kbps.mp3"); mp3rate=None; ratio=None; note=""
    try:
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-i",str(path),"-codec:a","libmp3lame","-b:a","128k",str(mp3)],check=True)
        mp3rate=mp3.stat().st_size*8/dur; ratio=(sr*16*raw.shape[1])/mp3rate
    except Exception as exc: note=str(exc)
    br=sr*16*raw.shape[1]
    return dict(name=name,fs=sr,channels=raw.shape[1],duration=dur,subtype=info.subtype,file_bytes=path.stat().st_size,
        peak=peak,rms=rms,energy=energy,clipping_pct=clip,low_energy_segment_s=lo/sr,high_energy_segment_s=hi/sr,
        fft_peaks_hz=peaks,delta_f_1024=sr/1024,delta_f_8192=sr/8192,quant_snr_db=qs,pcm_bitrate=br,
        pcm_size_bytes=br*dur/8,mp3_bitrate=mp3rate,compression_ratio=ratio,fir_delay_ms=(taps-1)/2/sr*1000,mp3_note=note)

def run_lab():
    for d in [AUDIO,FIG,OUT]: d.mkdir(parents=True,exist_ok=True)
    sources=[AUDIO/"input_speech_synthetic.wav",AUDIO/"input_music_synthetic_stereo.wav"]
    if not all(p.exists() for p in sources): create_dataset()
    rows=[process(p) for p in sources]
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader()
        for r in rows: w.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    ix=np.arange(len(rows)); plt.figure(figsize=(7,4))
    plt.bar(ix-.18,[r["pcm_bitrate"]/1000 for r in rows],.36,label="PCM theoretical")
    plt.bar(ix+.18,[(r["mp3_bitrate"] or 0)/1000 for r in rows],.36,label="MP3 measured")
    plt.xticks(ix,[r["name"] for r in rows]); plt.ylabel("Bitrate kbps"); plt.title("PCM vs MP3"); plt.legend(); plt.grid(axis="y",alpha=.2); savefig("coding_bitrate.png")
    md=["# Lab 1 — Phân tích và xử lý tín hiệu âm thanh số","",
    "> Dataset tạo offline: speech-like tổng hợp có harmonic/formant/fricative và melody stereo tổng hợp. Không phải giọng người thật hay nhạc thương mại; dùng để kiểm tra pipeline DSP.","",
    "## A–B. Metadata và miền thời gian","","| Tín hiệu | Fs | Kênh | Thời lượng s | PCM | Peak | RMS | Energy | Clipping % |","|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for r in rows: md.append(f"| {r['name']} | {r['fs']} Hz | {r['channels']} | {r['duration']:.2f} | {r['subtype']} | {r['peak']:.4f} | {r['rms']:.4f} | {r['energy']:.1f} | {r['clipping_pct']:.3f} |")
    md+=["","Waveform toàn tệp/đoạn đầu 1 s ở figures. Stereo được downmix bằng trung bình kênh. Hai đoạn 0.5 s có năng lượng thấp/cao ở metrics.csv.","",
    "## C. FFT","","| Tín hiệu | delta-f NFFT=1024 | delta-f NFFT=8192 | Ba peak Hz |","|---|---:|---:|---|"]
    for r in rows: md.append(f"| {r['name']} | {r['delta_f_1024']:.2f} | {r['delta_f_8192']:.2f} | {r['fft_peaks_hz']} |")
    md+=["","NFFT lớn làm frequency-bin spacing nhỏ hơn; zero-padding không làm tăng true resolution nếu độ dài frame giữ nguyên.","",
    "## D–E. STFT và cửa sổ","","Spectrogram so sánh frame 10/25/50 ms, hop 10 ms, cùng thang màu. Frame ngắn giữ transient nhưng phân giải tần số thấp hơn. Hamming giảm side-lobe/leakage, đổi lại main-lobe rộng hơn. Xem figures/*_stft.png và *_windows.png.","",
    "## F. FIR","","LPF 2 kHz và HPF 3 kHz, Hamming 201 taps. Delay nhóm 100 mẫu = {:.3f} ms tại 44.1 kHz. Audio ở outputs; response và phổ trước/sau ở figures.".format(rows[0]["fir_delay_ms"]),"",
    "## G. Quantization, resampling, coding","","| Tín hiệu | SNR 4b | SNR 8b | SNR 16b | PCM bit/s | PCM bytes | MP3 kbps | ratio |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        m=f"{r['mp3_bitrate']/1000:.1f}" if r["mp3_bitrate"] else "n/a"; cr=f"{r['compression_ratio']:.2f}" if r["compression_ratio"] else "n/a"
        md.append(f"| {r['name']} | {r['quant_snr_db'][4]:.2f} | {r['quant_snr_db'][8]:.2f} | {r['quant_snr_db'][16]:.2f} | {r['pcm_bitrate']} | {r['pcm_size_bytes']:.0f} | {m} | {cr} |")
    md+=["","Resample 16/8 kHz dùng resample_poly có anti-aliasing. WAV lượng tử hóa lưu PCM16 nhưng mẫu đã lượng tử hiệu dụng 4/8/16 bit.","",
    "## Câu hỏi báo cáo","","1. Fs=44.1 kHz có Nyquist 22.05 kHz; cao hơn giới hạn sẽ alias nếu không lọc.","2. Tăng NFFT 2048→8192 giảm bin spacing; frame không đổi nên true resolution không tăng.","3. Hamming giảm leakage/side-lobe nhưng main-lobe rộng hơn rectangular.","4. FIR 201 taps trễ 100 mẫu, khoảng 2.268 ms ở 44.1 kHz.","5. Tăng bit depth giảm bước lượng tử và thường tăng SNR; mức RMS nhỏ so với full scale dùng ít mức và giảm SNR.","6. WAV 16-bit stereo 44.1 kHz, 60 s = 10,584,000 byte (10.584 MB); MP3 128 kbps ≈960,000 byte, ratio ≈11.025:1.","7. SNR không mô hình hóa masking/thính giác. Nhiễu ngoài dải nhạy có thể giảm SNR nhưng khó nghe; lọc có thể làm mất transient dù SNR tốt hơn.","",
    "## Hạn chế","","Dataset tổng hợp không thay tiếng nói/nhạc thật trong đánh giá chủ quan. MP3 được mã hóa 128 kbps bằng ffmpeg."]
    (OUT/"report_Lab01.md").write_text("\n".join(md),encoding="utf-8")
    nb={"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3"}},
    "cells":[{"cell_type":"markdown","metadata":{},"source":["# Lab 1 — Audio signal analysis and processing\n","Rebuilds offline synthetic data and runs the Lab 1 A–G pipeline. Data is synthetic, not recorded speech."]},
    {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["from lab1_audio_processing import run_lab\n","results = run_lab()\n","[(r['name'], r['duration'], r['rms'], r['quant_snr_db'][8]) for r in results]"]},
    {"cell_type":"markdown","metadata":{},"source":["Generated artifacts: audio/, figures/, outputs/. See outputs/report_Lab01.md and outputs/metrics.csv."]}]}
    (ROOT/"Lab01.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")
    print("Lab 1 complete; report:",OUT/"report_Lab01.md")
    for r in rows: print(r["name"],"duration",round(r["duration"],2),"RMS",round(r["rms"],4),"SNR8",round(r["quant_snr_db"][8],2),"dB")
    return rows

if __name__=="__main__": run_lab()

