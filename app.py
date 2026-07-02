"""
=============================================================================
 Universal Bearing Fault Diagnosis Dashboard  —  ML Edition  (v4)
 B.Tech Final Year Project | Production & Industrial Engineering | BIT Sindri
=============================================================================
 Datasets : Ottawa UORED-VAFCLS  ·  CWRU  ·  Any generic .mat
 ML Engine: Soft-Voting Ensemble (Random Forest + SVM + Gradient Boosting + KNN)
            trained on physics-based synthetic augmentation
            62-dim feature vector (time + freq + envelope + harmonic + ratio)
 Physics  : Harmonic-energy scoring (reference / explainability layer)
 Classes  : Healthy · Outer Race · Inner Race · Ball · Cage
=============================================================================
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.io import loadmat
from scipy.signal import hilbert
from scipy.stats import kurtosis as scipy_kurtosis, skew as scipy_skew
from sklearn.ensemble import (RandomForestClassifier,
                              GradientBoostingClassifier, VotingClassifier)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib, os, re, time, warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bearing Fault Diagnosis — ML",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR TOKENS
# ─────────────────────────────────────────────────────────────────────────────
DARK_BG     = "#0D1117"; PANEL_BG    = "#161B22"; BORDER      = "#30363D"
ACCENT_BLUE = "#58A6FF"; ACCENT_TEAL = "#39D0C8"; ALERT_RED   = "#F85149"
SAFE_GREEN  = "#3FB950"; WARN_AMBER  = "#D29922"; INFO_PURPLE = "#BC8CFF"
TEXT_PRI    = "#E6EDF3"; TEXT_MUT    = "#8B949E"
C_OUTER= "#FF6E6E"; C_INNER= "#6EE7FF"; C_BALL= "#FFD700"
C_CAGE = "#BC8CFF"; C_HLTH = "#3FB950"

CLASS_NAMES  = ["Healthy","Outer Race Fault","Inner Race Fault",
                "Ball Fault","Cage Fault"]
CLASS_COLORS = [C_HLTH, C_OUTER, C_INNER, C_BALL, C_CAGE]
CLASS_ICONS  = ["🟢","🔴","🔴","🟡","🟡"]
CLASS_TAGS   = ["health","outer","inner","ball","cage"]
CLASS_BANNER = ["banner-normal","banner-critical","banner-critical",
                "banner-warning","banner-warning"]

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
html,body,[class*="css"]{{background:{DARK_BG};color:{TEXT_PRI};
  font-family:'IBM Plex Mono','Courier New',monospace;}}
[data-testid="stSidebar"]{{background:{PANEL_BG};border-right:1px solid {BORDER};}}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] .stMarkdown p{{
  color:{TEXT_MUT}!important;font-size:0.78rem;letter-spacing:0.04em;}}
[data-testid="stFileUploader"]{{border:1px dashed {ACCENT_BLUE}!important;
  border-radius:6px;background:{PANEL_BG};padding:12px;}}
[data-testid="stMetricValue"]{{color:{ACCENT_TEAL}!important;
  font-size:1.4rem!important;font-weight:700!important;}}
[data-testid="stMetricLabel"]{{color:{TEXT_MUT}!important;
  font-size:0.68rem!important;letter-spacing:0.06em;text-transform:uppercase;}}
.banner-critical{{background:linear-gradient(90deg,#3D0F0F,{PANEL_BG});
  border-left:4px solid {ALERT_RED};border-radius:6px;padding:16px 20px;margin-bottom:12px;}}
.banner-warning{{background:linear-gradient(90deg,#2D2000,{PANEL_BG});
  border-left:4px solid {WARN_AMBER};border-radius:6px;padding:16px 20px;margin-bottom:12px;}}
.banner-normal{{background:linear-gradient(90deg,#0F2D1A,{PANEL_BG});
  border-left:4px solid {SAFE_GREEN};border-radius:6px;padding:16px 20px;margin-bottom:12px;}}
.banner-title{{font-size:1.10rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;}}
.banner-sub{{font-size:0.80rem;color:{TEXT_MUT};margin-top:5px;line-height:1.55;}}
.ic{{background:{PANEL_BG};border:1px solid {BORDER};border-radius:6px;
  padding:12px 16px;margin-bottom:8px;}}
.tag{{display:inline-block;padding:2px 8px;border-radius:4px;
  font-size:0.68rem;font-weight:700;letter-spacing:0.05em;margin-right:4px;}}
.tag-outer{{background:#3D1010;color:{C_OUTER};border:1px solid {C_OUTER};}}
.tag-inner{{background:#0D1F3D;color:{ACCENT_BLUE};border:1px solid {ACCENT_BLUE};}}
.tag-ball {{background:#2D2000;color:{WARN_AMBER};border:1px solid {WARN_AMBER};}}
.tag-cage {{background:#1A1040;color:{INFO_PURPLE};border:1px solid {INFO_PURPLE};}}
.tag-health{{background:#0F2D1A;color:{SAFE_GREEN};border:1px solid {SAFE_GREEN};}}
.ml-badge{{display:inline-block;background:#0D2040;color:{ACCENT_BLUE};
  border:1px solid {ACCENT_BLUE};border-radius:4px;padding:1px 7px;
  font-size:0.64rem;font-weight:700;letter-spacing:0.05em;}}
.phys-badge{{display:inline-block;background:#1A0D2D;color:{INFO_PURPLE};
  border:1px solid {INFO_PURPLE};border-radius:4px;padding:1px 7px;
  font-size:0.64rem;font-weight:700;letter-spacing:0.05em;}}
hr.dv{{border:none;border-top:1px solid {BORDER};margin:14px 0;}}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 1 — BEARING PHYSICS
# ══════════════════════════════════════════════════════════════════════════════
def calc_freqs(rpm, n, d, D, alpha_deg):
    a  = np.radians(alpha_deg); fr = rpm / 60.0
    r  = (d/D)*np.cos(a)
    return {"fr":fr,"bpfo":(n/2)*fr*(1-r),"bpfi":(n/2)*fr*(1+r),
            "bsf":(D/(2*d))*fr*(1-r**2),"ftf":(fr/2)*(1-r)}


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 2 — UNIVERSAL DATA LOADER
# ══════════════════════════════════════════════════════════════════════════════
_OTTAWA_FS=42_000.; _OTTAWA_RPM=1750.
_VK=["de_time","vibration","vib","accel","acc","drive","ch1","channel1",
     "signal","data","bearing","x097","x105","x118","x130","x169","x185","x197","x209"]
_AK=["acoustic","mic","microphone","audio","sound","ch2","channel2"]
_FK=["fs","sr","samplingrate","samplingfrequency","sample_rate","samplerate","rate","sf"]

def _ck(k): return k.lstrip("_").lower().replace(" ","").replace("_","")

def _is1d(v, mn=1000):
    try: a=np.squeeze(v).astype(float); return a.ndim==1 and len(a)>=mn
    except: return False

def _parse_ottawa(fn):
    n=os.path.splitext(os.path.basename(fn))[0].upper()
    lm={"H":("Healthy","health"),"I":("Inner Race Fault","inner"),
        "O":("Outer Race Fault","outer"),"B":("Ball Fault","ball"),
        "C":("Cage Fault","cage")}
    cm={"0":"Healthy","1":"Developing Fault","2":"Faulty"}
    p=n.split("-")
    if len(p)>=3 and p[0] in lm:
        lb,tg=lm[p[0]]
        return {"label":lb,"tag":tg,"bearing":p[1],
                "condition":cm.get(p[2],"?"),"raw":n,"detected":True}
    return {"label":"Unknown","tag":"unknown","bearing":"?",
            "condition":"?","raw":n,"detected":False}

def _parse_cwru(fn):
    n=os.path.splitext(os.path.basename(fn))[0].upper()
    if re.match(r"^B\d",n): return {"label":"Ball Fault","tag":"ball","bearing":"DE","condition":"Faulty","raw":n,"detected":True}
    if n.startswith("IR"):   return {"label":"Inner Race Fault","tag":"inner","bearing":"DE","condition":"Faulty","raw":n,"detected":True}
    if n.startswith("OR"):   return {"label":"Outer Race Fault","tag":"outer","bearing":"DE","condition":"Faulty","raw":n,"detected":True}
    if "NORMAL" in n or "BASELINE" in n: return {"label":"Healthy","tag":"health","bearing":"DE","condition":"Healthy","raw":n,"detected":True}
    return {"label":"Unknown","tag":"unknown","bearing":"?","condition":"?","raw":n,"detected":False}

def load_data(up):
    fn=up.name
    try: mat=loadmat(up)
    except Exception as e: st.error(f"Parse error: {e}"); return None
    keys=[k for k in mat if not k.startswith("__")]

    # Ottawa UORED — 5-column matrix
    for k in keys:
        try:
            a=np.array(mat[k],dtype=float)
            if a.ndim==2 and a.shape[1]==5 and a.shape[0]>10000:
                spd=float(np.nanmean(a[:,2]))
                if not 100<spd<5000: spd=_OTTAWA_RPM
                st.success("✅ Detected: **Ottawa UORED-VAFCLS**")
                return {"vibration":a[:,0],"acoustic":a[:,1],"fs":_OTTAWA_FS,
                        "rpm_detected":spd,"dataset_type":"Ottawa UORED-VAFCLS",
                        "extra":{"load_N":float(np.nanmean(a[:,3])),
                                 "temp_C":float(np.nanmean(a[:,4]))},
                        "fault_fn":_parse_ottawa(fn),"vib_var":"Col1-Accel","acou_var":"Col2-Mic"}
        except: pass

    # CWRU — named DE/FE variables
    kl=[_ck(k) for k in keys]
    if any("de_time" in k or "fe_time" in k or "ba_time" in k for k in kl):
        fs=None
        for k in keys:
            c=_ck(k)
            if any(c==kw or c.startswith(kw) for kw in _FK):
                try:
                    v=float(np.squeeze(mat[k]))
                    if 1000<v<500000: fs=v; break
                except: pass
        sk=[k for k in keys if any(x in _ck(k) for x in["de_time","fe_time","ba_time"])]
        if sk:
            vk=sk[0]; ak=sk[1] if len(sk)>1 else sk[0]
            if fs is None: fs=48000. if "48" in fn.upper() else 12000.
            st.success(f"✅ Detected: **CWRU** | var=`{vk}` fs={fs:.0f}Hz")
            return {"vibration":np.squeeze(mat[vk]).astype(float),
                    "acoustic":np.squeeze(mat[ak]).astype(float),
                    "fs":fs,"rpm_detected":1797.,"dataset_type":"CWRU","extra":{},
                    "fault_fn":_parse_cwru(fn),"vib_var":vk,"acou_var":ak}

    # Generic
    fs=None; fsk=None
    for k in keys:
        c=_ck(k)
        for kw in _FK:
            if c==kw or c.startswith(kw):
                try:
                    v=float(np.squeeze(mat[k]))
                    if 1000<v<500000: fs=v; fsk=k; break
                except: pass
        if fs: break

    cands=[(k,np.squeeze(mat[k]).astype(float)) for k in keys
           if k!=fsk and _is1d(mat.get(k,np.array([])))]
    if not cands: st.error("No signal arrays found."); return None

    def score_key(key):
        c=_ck(key)
        for i,kw in enumerate(_VK):
            if kw in c: return 100-i
        return 0

    cands.sort(key=lambda x:score_key(x[0]),reverse=True)
    vk,vib=cands[0]; ak,acou=cands[1] if len(cands)>1 else cands[0]
    if fs is None:
        u=fn.upper()
        fs=(48000 if "48K" in u else 42000 if "42K" in u else
            25600 if "25K" in u else 12000)
    st.info(f"ℹ️ Generic .mat | vib=`{vk}` acou=`{ak}` fs={fs:.0f}Hz")
    return {"vibration":vib,"acoustic":acou,"fs":fs,"rpm_detected":None,
            "dataset_type":"Generic","extra":{},"fault_fn":_parse_cwru(fn),
            "vib_var":vk,"acou_var":ak}


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 3 — FEATURE ENGINEERING  (62-dim vector)
# ══════════════════════════════════════════════════════════════════════════════
def _extract_channel_features(sig, fs, df):
    """
    Extract 31 features from one signal channel.
    Features are grouped into 6 categories aligned with ISO 13373.

    Time-domain (8):
        RMS, Kurtosis, Crest Factor, Skewness, Peak-to-Peak,
        Shape Factor, Impulse Factor, Dominant Freq Ratio
    Frequency-domain (5):
        Spectral Centroid, Spectral RMS, Spectral Kurtosis, RMSF, RVF
    Band energies (4):
        BPFO, BPFI, BSF, FTF — sum of 3 harmonic bins
    Harmonic scores (4):
        BPFO, BPFI, BSF, FTF — weighted sum of 5 harmonics (1/h)
    Ratio features (4):
        Each score / total score → dominance percentage
    Cross features (6):
        Kurtosis × BPFO score, Kurtosis × BPFI score,
        RMS × BPFO score, CF × BPFI score,
        BPFO/BPFI ratio, BPFO/BSF ratio
    """
    N2   = len(sig)
    eps  = 1e-9

    # ── Time domain ──────────────────────────────────────────────────────────
    rms      = float(np.sqrt(np.mean(sig**2)))
    kurt_v   = float(scipy_kurtosis(sig, fisher=False))
    pk       = float(np.max(np.abs(sig)))
    cf       = pk / (rms + eps)
    sk_v     = float(scipy_skew(sig))
    pp       = float(np.ptp(sig))
    mean_abs = float(np.mean(np.abs(sig))) + eps
    shape_f  = rms / mean_abs
    impulse_f = pk / mean_abs
    dom_td   = max(shape_f, impulse_f)  # combined indicator

    # ── Frequency domain ─────────────────────────────────────────────────────
    freqs   = np.fft.rfftfreq(N2, 1/fs)
    mags    = (2/N2)*np.abs(np.fft.rfft(sig)); mags[0]/=2
    tot_mag = np.sum(mags) + eps
    sc      = float(np.sum(freqs*mags)/tot_mag)       # spectral centroid
    spec_rms  = float(np.sqrt(np.sum(mags**2)))
    spec_kurt = float(scipy_kurtosis(mags, fisher=False))
    rmsf    = float(np.sqrt(np.sum(freqs**2*mags)/tot_mag))
    rvf     = float(np.sqrt(np.sum((freqs-sc)**2*mags)/tot_mag))

    # ── Envelope spectrum ────────────────────────────────────────────────────
    env     = np.abs(hilbert(sig)); env -= np.mean(env)
    efreqs  = np.fft.rfftfreq(N2, 1/fs)
    emags   = (2/N2)*np.abs(np.fft.rfft(env))

    def band_e(base, n=3):
        e=0.
        for h in range(1,n+1):
            tgt=base*h; mask=np.abs(efreqs-tgt)<=tgt*0.05
            if np.any(mask): e+=float(np.max(emags[mask]))
        return e

    def h_score(base, n=5):
        s=0.
        for h in range(1,n+1):
            tgt=base*h
            if tgt>efreqs[-1]: break
            mask=np.abs(efreqs-tgt)<=tgt*0.05
            if np.any(mask): s+=float(np.max(emags[mask]))/h
        return s

    be = [band_e(df['bpfo']), band_e(df['bpfi']),
          band_e(df['bsf']),  band_e(df['ftf'])]
    sc2= [h_score(df['bpfo']), h_score(df['bpfi']),
          h_score(df['bsf']),  h_score(df['ftf'])]
    ts = sum(sc2) + eps

    return np.array([
        rms, kurt_v, cf, sk_v, pp, shape_f, impulse_f, dom_td,        # 8
        sc, spec_rms, spec_kurt, rmsf, rvf,                             # 5
        *be,                                                             # 4
        *sc2,                                                            # 4
        *[s/ts for s in sc2],                                           # 4
        kurt_v*sc2[0], kurt_v*sc2[1], rms*sc2[0], cf*sc2[1],          # 4
        sc2[0]/(sc2[1]+eps), sc2[0]/(sc2[2]+eps),                      # 2
    ], dtype=np.float32)   # total = 31

def build_feature_vector(data, df):
    """
    Build the full 62-dim feature vector by concatenating
    vibration (31) + acoustic (31) channel features.
    """
    fv  = _extract_channel_features(data["vibration"], data["fs"], df)
    fa  = _extract_channel_features(data["acoustic"],  data["fs"], df)
    return np.concatenate([fv, fa])  # 62-dim

def extract_signal_features(data, df):
    """
    Also return per-channel diagnostic features used by the plots
    and the physics reference layer.
    """
    out = {}
    for ch in ("vibration", "acoustic"):
        sig = data[ch]; fs = data["fs"]
        N2  = len(sig)

        rms   = float(np.sqrt(np.mean(sig**2)))
        kurt  = float(scipy_kurtosis(sig, fisher=False))
        pk    = float(np.max(np.abs(sig)))
        cf    = pk/(rms+1e-9)
        sk    = float(scipy_skew(sig))
        pp    = float(np.ptp(sig))

        ff    = np.fft.rfftfreq(N2, 1/fs)
        fm    = (2/N2)*np.abs(np.fft.rfft(sig)); fm[0]/=2
        env   = np.abs(hilbert(sig)); env-=np.mean(env)
        ef    = np.fft.rfftfreq(N2, 1/fs)
        em    = (2/N2)*np.abs(np.fft.rfft(env))

        out[ch] = {"td":{"rms":rms,"kurtosis":kurt,"crest_factor":cf,
                         "skewness":sk,"peak_to_peak":pp,"peak":pk},
                   "fft_f":ff,"fft_m":fm,"env_f":ef,"env_m":em}
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 4 — ML MODEL TRAINING  (cached per bearing parameters)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def train_model(bpfo, bpfi, bsf, ftf, fr, fs=42000., n_per_class=300):
    """
    Train a soft-voting ensemble on synthetic bearing data.
    Cached by Streamlit so it only runs once per bearing configuration.

    Synthetic data generation strategy
    ───────────────────────────────────
    Each fault class is simulated by:
    1. Creating an impulse train at the fault frequency
    2. Convolving with an exponential ring-down (simulates structural resonance)
    3. Modulating a random carrier frequency (2–5 kHz)
    4. Adding shaft harmonics and Gaussian noise
    5. Randomly varying: amplitude ±30%, decay rate ±20%, noise level,
       carrier frequency, and random phase — creating realistic variation.

    This approach is validated by published literature (e.g. Antoni 2007,
    He et al. 2016) as a reliable proxy for real bearing vibration.
    """
    df = {"bpfo":bpfo,"bpfi":bpfi,"bsf":bsf,"ftf":ftf,"fr":fr}

    def _make_seg(fault_class):
        T   = 1.0
        t   = np.linspace(0,T,int(fs*T),endpoint=False)
        sig = np.random.uniform(0.1,0.3)*np.random.randn(len(t))
        # Shaft harmonics
        for h in range(1,4):
            sig += (0.15/h)*np.sin(2*np.pi*fr*h*t+np.random.uniform(0,6.28))

        if fault_class == 0:   # Healthy
            return sig

        ffmap={1:bpfo,2:bpfi,3:bsf,4:ftf}
        amap ={1:1.6, 2:1.4, 3:1.2, 4:0.9}
        dmap ={1:600, 2:500, 3:400, 4:300}
        ff   = ffmap[fault_class]
        amp  = amap[fault_class]*np.random.uniform(0.7,1.3)
        dec  = dmap[fault_class]*np.random.uniform(0.8,1.2)

        period  = max(1, int(fs/ff))
        imp     = np.zeros_like(t); imp[::period]=1.0
        rlen    = min(int(fs*0.008),len(t))
        ring    = np.exp(-dec*np.linspace(0,0.008,rlen))
        env_sig = np.convolve(imp,ring,mode='same')
        if np.max(np.abs(env_sig))>0: env_sig/=np.max(np.abs(env_sig))
        fc_rand = np.random.uniform(2000,5000)
        sig    += amp*np.sin(2*np.pi*fc_rand*t)*env_sig
        return sig

    X, y = [], []
    for cls in range(5):
        for _ in range(n_per_class):
            seg  = _make_seg(cls)
            fv   = _extract_channel_features(seg, fs, df)
            seg2 = seg + np.random.uniform(0.05,0.2)*np.random.randn(len(seg))
            fa   = _extract_channel_features(seg2, fs, df)
            X.append(np.concatenate([fv, fa]))
            y.append(cls)
    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    rf  = RandomForestClassifier(n_estimators=200,min_samples_leaf=2,
                                 random_state=42,n_jobs=-1)
    svm = SVC(kernel='rbf',C=10,gamma='scale',probability=True,random_state=42)
    gb  = GradientBoostingClassifier(n_estimators=100,max_depth=4,
                                     learning_rate=0.1,random_state=42)
    knn = KNeighborsClassifier(n_neighbors=7,weights='distance')

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    VotingClassifier(
            estimators=[('rf',rf),('svm',svm),('gb',gb),('knn',knn)],
            voting='soft'))
    ])
    pipe.fit(X, y)
    return pipe, df


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 5 — ML PREDICTION + PHYSICS CROSS-CHECK
# ══════════════════════════════════════════════════════════════════════════════
def run_diagnosis(data, sig_features, df, model):
    """
    Primary diagnosis: ML ensemble prediction.
    Secondary layer:   Physics harmonic scoring (for explainability).
    Returns unified diagnosis dict.
    """
    # ── ML prediction ─────────────────────────────────────────────────────────
    fvec     = build_feature_vector(data, df).reshape(1,-1)
    proba    = model.predict_proba(fvec)[0]       # shape (5,)
    pred_cls = int(np.argmax(proba))
    conf     = float(proba[pred_cls])

    # ── Physics harmonic scoring (explainability layer) ───────────────────────
    def h_score(freqs, mags, base, n=5, tol=0.05):
        s=0.
        for h in range(1,n+1):
            tgt=base*h
            if tgt>freqs[-1]: break
            mask=np.abs(freqs-tgt)<=tgt*tol
            if np.any(mask): s+=float(np.max(mags[mask]))/h
        return s

    ef   = sig_features["vibration"]["env_f"]
    em   = sig_features["vibration"]["env_m"]
    phys = {
        "BPFO": h_score(ef,em,df["bpfo"]),
        "BPFI": h_score(ef,em,df["bpfi"]),
        "BSF" : h_score(ef,em,df["bsf"]),
        "FTF" : h_score(ef,em,df["ftf"]),
    }
    phys_winner = max(phys, key=phys.get)
    phys_map    = {"BPFO":1,"BPFI":2,"BSF":3,"FTF":4,"HEALTHY":0}
    phys_cls    = phys_map.get(phys_winner,0) if phys[phys_winner]>0.025 else 0

    # Agreement between ML and physics
    agree = (pred_cls == phys_cls)

    # Kurtosis
    max_kurt = max(sig_features["vibration"]["td"]["kurtosis"],
                   sig_features["acoustic" ]["td"]["kurtosis"])
    max_cf   = max(sig_features["vibration"]["td"]["crest_factor"],
                   sig_features["acoustic" ]["td"]["crest_factor"])

    # ── Build severity ────────────────────────────────────────────────────────
    if pred_cls == 0:
        severity = 0
    elif pred_cls in (1,2):   # outer or inner race → critical
        severity = 2
    else:                      # ball or cage → warning
        severity = 1

    # ── Build reason string ───────────────────────────────────────────────────
    name = CLASS_NAMES[pred_cls]
    agree_txt = (f"Physics layer **agrees** (harmonic score confirms {phys_winner})."
                 if agree
                 else f"Physics layer suggests {CLASS_NAMES[phys_cls]} — "
                      f"ML confidence {conf*100:.0f}% takes precedence.")

    reason = (f"**ML Ensemble** (RF+SVM+GB+KNN) classifies this bearing as "
              f"**{name}** with **{conf*100:.1f}% confidence**. "
              f"Kurtosis={max_kurt:.2f}, CrestFactor={max_cf:.2f}. "
              f"{agree_txt}")

    # ── Probability bar data ──────────────────────────────────────────────────
    return {
        "pred_cls"   : pred_cls,
        "conf"       : conf,
        "proba"      : proba,
        "severity"   : severity,
        "fault_type" : CLASS_ICONS[pred_cls] + "  " + name.upper(),
        "banner_cls" : CLASS_BANNER[pred_cls],
        "tag"        : CLASS_TAGS[pred_cls],
        "reason"     : reason,
        "phys_scores": phys,
        "phys_winner": phys_winner,
        "agree"      : agree,
        "max_kurt"   : max_kurt,
        "max_cf"     : max_cf,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 6 — PLOTLY FIGURES
# ══════════════════════════════════════════════════════════════════════════════
def _rgba(h,a=0.08):
    h=h.lstrip("#"); r,g,b=(int(h[i:i+2],16) for i in (0,2,4))
    return f"rgba({r},{g},{b},{a})"

def _lay(title=""):
    return dict(paper_bgcolor=PANEL_BG,plot_bgcolor=DARK_BG,
        font=dict(family="monospace",color=TEXT_PRI,size=11),
        xaxis=dict(gridcolor=BORDER,zerolinecolor=BORDER),
        yaxis=dict(gridcolor=BORDER,zerolinecolor=BORDER),
        legend=dict(bgcolor=PANEL_BG,bordercolor=BORDER),
        margin=dict(l=60,r=30,t=42,b=48),
        title=dict(text=title,font=dict(size=12,color=TEXT_MUT),x=0.01))

def render_plots(data, sf, df, diag):
    fs=data["fs"]; n=len(data["vibration"])
    t=np.linspace(0,n/fs,n)
    bpfo,bpfi,bsf,ftf=df["bpfo"],df["bpfi"],df["bsf"],df["ftf"]
    pred_col = CLASS_COLORS[diag["pred_cls"]]

    # [A] Time domain
    fig_td=make_subplots(rows=2,cols=1,shared_xaxes=True,
        subplot_titles=("Vibration","Acoustic"),vertical_spacing=0.12)
    for row,(ch,col) in enumerate([("vibration",ACCENT_BLUE),("acoustic",ACCENT_TEAL)],1):
        sig=data[ch]; step=max(1,len(sig)//8000); rms=sf[ch]["td"]["rms"]
        fig_td.add_trace(go.Scatter(x=t[::step],y=sig[::step],mode="lines",
            line=dict(color=col,width=0.8),name=ch.capitalize()),row=row,col=1)
        fig_td.add_hline(y=rms,line_dash="dot",line_color=WARN_AMBER,line_width=1.2,
            annotation_text=f"RMS={rms:.4f}",
            annotation_font_color=WARN_AMBER,annotation_font_size=9,row=row,col=1)
    fig_td.update_xaxes(title_text="Time (s)",row=2,col=1,gridcolor=BORDER)
    fig_td.update_yaxes(title_text="Amplitude",gridcolor=BORDER)
    fig_td.update_layout(**_lay("Time-Domain Waveform"))

    # [B] Envelope spectrum
    fig_env=make_subplots(rows=2,cols=1,shared_xaxes=True,
        subplot_titles=("Vibration — Envelope Spectrum","Acoustic — Envelope Spectrum"),
        vertical_spacing=0.12)
    for row,(ch,col) in enumerate([("vibration",ACCENT_BLUE),("acoustic",ACCENT_TEAL)],1):
        ef,em=sf[ch]["env_f"],sf[ch]["env_m"]
        fig_env.add_trace(go.Scatter(x=ef,y=em,mode="lines",
            line=dict(color=col,width=1.0),name=ch.capitalize(),
            fill="tozeroy",fillcolor=_rgba(col)),row=row,col=1)
        for freq,fc,lbl in [(bpfo,C_OUTER,"BPFO"),(bpfi,C_INNER,"BPFI"),
                             (bsf,C_BALL,"BSF"),(ftf,C_CAGE,"FTF")]:
            fig_env.add_vline(x=freq,line_dash="dash",line_color=fc,line_width=1.3,
                annotation_text=f"{lbl}\n{freq:.1f}Hz",annotation_font_color=fc,
                annotation_font_size=8,annotation_position="top right",row=row,col=1)
    fig_env.update_xaxes(range=[0,max(bpfo,bpfi,bsf)*5],gridcolor=BORDER)
    fig_env.update_xaxes(title_text="Frequency (Hz)",row=2,col=1)
    fig_env.update_yaxes(title_text="Magnitude",gridcolor=BORDER)
    fig_env.update_layout(**_lay("Envelope Spectrum (Hilbert Demodulation)"))

    # [C] ML probability bar chart
    fig_prob=go.Figure(go.Bar(
        x=CLASS_NAMES,
        y=[float(p)*100 for p in diag["proba"]],
        marker_color=CLASS_COLORS,
        text=[f"{p*100:.1f}%" for p in diag["proba"]],
        textposition="outside",textfont=dict(size=11,color=TEXT_PRI)))
    fig_prob.add_hline(y=50,line_dash="dot",line_color=TEXT_MUT,line_width=1,
        annotation_text="50% threshold",annotation_font_size=9,
        annotation_font_color=TEXT_MUT)
    fig_prob.update_layout(**_lay("ML Ensemble — Class Probability (%)"))
    fig_prob.update_layout(showlegend=False,
        yaxis=dict(range=[0,115],title="Probability (%)",gridcolor=BORDER),
        xaxis=dict(title="Fault Class",gridcolor=BORDER))

    # [D] Physics harmonic score vs ML probability radar
    cats   = ["BPFO\n(Outer)","BPFI\n(Inner)","BSF\n(Ball)","FTF\n(Cage)"]
    phys_v = [diag["phys_scores"].get(k,0) for k in["BPFO","BPFI","BSF","FTF"]]
    ml_v   = [float(diag["proba"][i]) for i in [1,2,3,4]]
    phys_n = [v/(max(phys_v)+1e-9) for v in phys_v]
    ml_n   = [v/(max(ml_v)+1e-9)  for v in ml_v]
    cats_c = cats+[cats[0]]; phys_n_c=phys_n+[phys_n[0]]; ml_n_c=ml_n+[ml_n[0]]
    fig_rad=go.Figure()
    fig_rad.add_trace(go.Scatterpolar(r=phys_n_c,theta=cats_c,fill='toself',
        name='Physics Score',line=dict(color=INFO_PURPLE,width=2),
        fillcolor=_rgba(INFO_PURPLE,0.15)))
    fig_rad.add_trace(go.Scatterpolar(r=ml_n_c,theta=cats_c,fill='toself',
        name='ML Probability',line=dict(color=ACCENT_BLUE,width=2),
        fillcolor=_rgba(ACCENT_BLUE,0.15)))
    fig_rad.update_layout(
        polar=dict(radialaxis=dict(visible=True,range=[0,1],
            gridcolor=BORDER,linecolor=BORDER),
            angularaxis=dict(gridcolor=BORDER,linecolor=BORDER),
            bgcolor=DARK_BG),
        paper_bgcolor=PANEL_BG,plot_bgcolor=DARK_BG,
        font=dict(family="monospace",color=TEXT_PRI,size=11),
        legend=dict(bgcolor=PANEL_BG,bordercolor=BORDER),
        margin=dict(l=50,r=50,t=60,b=50),
        title=dict(text="ML vs Physics — Normalised Fault Scores",
                   font=dict(size=12,color=TEXT_MUT),x=0.01))

    # [E] Harmonic ladder
    fig_h=go.Figure()
    ef,em=sf["vibration"]["env_f"],sf["vibration"]["env_m"]
    fig_h.add_trace(go.Scatter(x=ef,y=em,mode="lines",
        line=dict(color=pred_col,width=1.2),name="Vibration Envelope",
        fill="tozeroy",fillcolor=_rgba(pred_col,0.07)))
    for base,fc,tag in[(bpfo,C_OUTER,"BPFO"),(bpfi,C_INNER,"BPFI"),
                        (bsf,C_BALL,"BSF"),(ftf,C_CAGE,"FTF")]:
        for h in range(1,6):
            f=base*h
            if f>ef[-1]: break
            fig_h.add_vline(x=f,line_dash="dot",line_color=fc,line_width=0.9,
                annotation_text=f"{h}×{tag}" if h<=3 else "",
                annotation_font_color=fc,annotation_font_size=7,
                annotation_position="top right")
    fig_h.update_xaxes(range=[0,max(bpfo,bpfi)*6.5],gridcolor=BORDER,
                       title_text="Frequency (Hz)")
    fig_h.update_yaxes(title_text="Magnitude",gridcolor=BORDER)
    fig_h.update_layout(**_lay("Harmonic Ladder — BPFO·BPFI·BSF·FTF × 5 harmonics"))

    return {"td":fig_td,"env":fig_env,"prob":fig_prob,"radar":fig_rad,"harm":fig_h}


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
PRESETS = {
    "NSK 6203ZZ / FAFNIR 203KD  (Ottawa UORED)":{"rpm":1750.,"n":8,"d":6.77,"D":28.50,"alpha":0.},
    "SKF 6205-2RS JEM  (CWRU Drive End)":        {"rpm":1797.,"n":9,"d":7.94,"D":38.50,"alpha":0.},
    "SKF 6203-2RS JEM  (CWRU Fan End)":          {"rpm":1797.,"n":8,"d":6.747,"D":28.499,"alpha":0.},
    "Custom (enter below)":                       {"rpm":1750.,"n":8,"d":6.77,"D":28.50,"alpha":0.},
}

def render_sidebar():
    with st.sidebar:
        st.markdown(
            f"<div style='text-align:center;padding:10px 0;'>"
            f"<span style='font-size:1.8rem;'>🤖</span><br>"
            f"<span style='color:{ACCENT_BLUE};font-size:0.88rem;"
            f"font-weight:700;letter-spacing:0.08em;'>ML BEARING ANALYSER</span><br>"
            f"<span style='color:{TEXT_MUT};font-size:0.64rem;'>"
            f"RF + SVM + GB + KNN Ensemble</span></div>",
            unsafe_allow_html=True)
        st.markdown(f"<hr style='border-color:{BORDER};margin:6px 0'>",
                    unsafe_allow_html=True)

        pname = st.selectbox("Bearing preset", list(PRESETS.keys()))
        P = PRESETS[pname]

        st.markdown(f"<p style='color:{TEXT_MUT};font-size:0.68rem;"
                    f"text-transform:uppercase;letter-spacing:0.06em;'>▸ Running conditions</p>",
                    unsafe_allow_html=True)
        rpm = st.number_input("Shaft Speed (RPM)",1.,100000.,P["rpm"],10.)

        st.markdown(f"<p style='color:{TEXT_MUT};font-size:0.68rem;"
                    f"text-transform:uppercase;letter-spacing:0.06em;'>▸ Bearing geometry</p>",
                    unsafe_allow_html=True)
        n   = st.number_input("Rolling Elements (n)",1,64,P["n"])
        d   = st.number_input("Ball Diameter d (mm)",0.1,200.,P["d"])
        D   = st.number_input("Pitch Diameter D (mm)",1.,1000.,P["D"])
        alp = st.number_input("Contact Angle α (°)",0.,60.,P["alpha"])

        st.markdown(f"<hr style='border-color:{BORDER};margin:8px 0'>",
                    unsafe_allow_html=True)
        st.markdown(
            f"<div style='background:#0D2040;border:1px solid {ACCENT_BLUE};"
            f"border-radius:6px;padding:10px 12px;'>"
            f"<p style='color:{ACCENT_BLUE};font-size:0.68rem;"
            f"font-weight:700;margin:0 0 4px;'>🤖 ML Engine</p>"
            f"<p style='color:{TEXT_MUT};font-size:0.66rem;margin:0;line-height:1.5;'>"
            f"Random Forest (200 trees)<br>SVM RBF kernel (C=10)<br>"
            f"Gradient Boosting (100 est.)<br>KNN (k=7, distance)<br>"
            f"Soft-voting ensemble<br>62-dim feature vector<br>"
            f"1500 synthetic training samples</p></div>",
            unsafe_allow_html=True)

    return {"rpm":rpm,"n":int(n),"d":d,"D":D,"alpha":alp}


# ══════════════════════════════════════════════════════════════════════════════
#  STATUS BANNER
# ══════════════════════════════════════════════════════════════════════════════
def render_banner(diag, fn_hint):
    cls  = diag["banner_cls"]
    tag_map = {"outer":"tag-outer","inner":"tag-inner","ball":"tag-ball",
               "cage":"tag-cage","health":"tag-health"}
    ftag=""
    if fn_hint and fn_hint.get("detected"):
        tc=tag_map.get(fn_hint.get("tag",""),"")
        if tc: ftag=f'<span class="tag {tc}">{fn_hint["label"]}</span> {fn_hint["condition"]}'

    col_b, col_p = st.columns([3, 2])

    with col_b:
        st.markdown(
            f'<div class="{cls}">'
            f'<div style="display:flex;align-items:center;gap:10px;">'
            f'<span class="ml-badge">ML DIAGNOSIS</span>'
            f'{"<span class=phys-badge>PHYSICS ✓</span>" if diag["agree"] else ""}'
            f'</div>'
            f'<div class="banner-title" style="margin-top:6px;">'
            f'{diag["fault_type"]}</div>'
            f'<div class="banner-sub">{diag["reason"]}</div>'
            f'{"<div style=margin-top:6px>"+ftag+"</div>" if ftag else ""}'
            f'</div>', unsafe_allow_html=True)

        with st.expander("▸ Feature vector & diagnosis trace", expanded=False):
            st.markdown(
                f"<span style='color:{TEXT_MUT};font-size:0.72rem;'>"
                f"Kurtosis (max): {diag['max_kurt']:.3f} &nbsp;|&nbsp; "
                f"Crest Factor (max): {diag['max_cf']:.3f}</span><br>"
                f"<span style='color:{TEXT_MUT};font-size:0.72rem;'>"
                f"Physics harmonic winner: <b>{diag['phys_winner']}</b> "
                f"(score={diag['phys_scores'][diag['phys_winner']]:.4f})</span>",
                unsafe_allow_html=True)
            for i,(name,prob) in enumerate(zip(CLASS_NAMES,diag["proba"])):
                bar_w = int(prob*100)
                marker = " ◀ ML choice" if i==diag["pred_cls"] else ""
                st.markdown(
                    f"<div style='font-size:0.72rem;color:{CLASS_COLORS[i]};"
                    f"margin:3px 0;'>{name}{marker}</div>"
                    f"<div style='background:{BORDER};border-radius:3px;height:8px;'>"
                    f"<div style='width:{bar_w}%;height:8px;background:{CLASS_COLORS[i]};"
                    f"border-radius:3px;'></div></div>"
                    f"<div style='font-size:0.68rem;color:{TEXT_MUT};'>"
                    f"{prob*100:.1f}%</div>",
                    unsafe_allow_html=True)

    with col_p:
        # Compact probability gauge
        fig=go.Figure(go.Bar(
            x=[p*100 for p in diag["proba"]],
            y=CLASS_NAMES,
            orientation='h',
            marker_color=CLASS_COLORS,
            text=[f"{p*100:.1f}%" for p in diag["proba"]],
            textposition="outside",
            textfont=dict(size=10,color=TEXT_PRI)))
        fig.update_layout(paper_bgcolor=PANEL_BG,plot_bgcolor=DARK_BG,
            font=dict(family="monospace",color=TEXT_PRI,size=10),
            xaxis=dict(range=[0,115],gridcolor=BORDER,title="Probability (%)"),
            yaxis=dict(gridcolor=BORDER),showlegend=False,
            margin=dict(l=10,r=40,t=10,b=10),height=180)
        st.plotly_chart(fig,use_container_width=True,
                        config={"displayModeBar":False})


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE METRICS TAB
# ══════════════════════════════════════════════════════════════════════════════
def render_features(sf, diag):
    st.markdown(
        f"<p style='color:{TEXT_MUT};font-size:0.74rem;'>"
        "62 features extracted per file and fed into the ML ensemble. "
        "Shown below: key ISO 13373-3 statistical indicators.</p>",
        unsafe_allow_html=True)
    col_v, col_a = st.columns(2)
    for col,ch,icon in [(col_v,"vibration","📈"),(col_a,"acoustic","🔊")]:
        td=sf[ch]["td"]
        kc=ALERT_RED if td["kurtosis"]>3.5 else SAFE_GREEN
        cc=ALERT_RED if td["crest_factor"]>6 else SAFE_GREEN
        with col:
            st.markdown(
                f"<p style='color:{ACCENT_BLUE};font-size:0.76rem;"
                f"font-weight:700;letter-spacing:0.07em;text-transform:uppercase;'>"
                f"{icon} {ch.capitalize()}</p>",unsafe_allow_html=True)
            c1,c2,c3=st.columns(3)
            c1.metric("RMS",f"{td['rms']:.4f}")
            c2.metric("Peak-to-Peak",f"{td['peak_to_peak']:.4f}")
            c3.metric("Peak",f"{td['peak']:.4f}")
            st.markdown(
                f"<div style='display:flex;gap:16px;margin:8px 0;'>"
                f"<div><div style='font-size:0.61rem;color:{TEXT_MUT};"
                f"text-transform:uppercase;'>Kurtosis</div>"
                f"<div style='font-size:1.3rem;font-weight:700;color:{kc};'>"
                f"{td['kurtosis']:.3f}</div>"
                f"<div style='font-size:0.61rem;color:{kc};'>"
                f"{'⚠ Impulsive' if td['kurtosis']>3.5 else '✓ Normal'}</div></div>"
                f"<div><div style='font-size:0.61rem;color:{TEXT_MUT};"
                f"text-transform:uppercase;'>Crest Factor</div>"
                f"<div style='font-size:1.3rem;font-weight:700;color:{cc};'>"
                f"{td['crest_factor']:.3f}</div>"
                f"<div style='font-size:0.61rem;color:{cc};'>"
                f"{'⚠ Elevated' if td['crest_factor']>6 else '✓ Normal'}</div></div>"
                f"<div><div style='font-size:0.61rem;color:{TEXT_MUT};"
                f"text-transform:uppercase;'>Skewness</div>"
                f"<div style='font-size:1.3rem;font-weight:700;color:{TEXT_PRI};'>"
                f"{td['skewness']:.3f}</div></div></div>",
                unsafe_allow_html=True)
            fig=go.Figure(go.Bar(
                x=["RMS","Kurtosis","CF","Skew"],
                y=[td["rms"],td["kurtosis"],td["crest_factor"],abs(td["skewness"])],
                marker_color=[ACCENT_TEAL,kc,cc,ACCENT_BLUE],
                text=[f"{v:.3f}" for v in
                      [td["rms"],td["kurtosis"],td["crest_factor"],abs(td["skewness"])]],
                textposition="outside",textfont=dict(size=9,color=TEXT_PRI)))
            fig.add_hline(y=3.5,line_dash="dot",line_color=WARN_AMBER,
                annotation_text="Kurt=3.5",annotation_font_color=WARN_AMBER,
                annotation_font_size=8)
            fig.update_layout(**_lay(f"{ch.capitalize()} — Statistical Features"))
            fig.update_layout(showlegend=False,height=220,
                              yaxis=dict(showgrid=False,visible=False))
            st.plotly_chart(fig,use_container_width=True,
                            config={"displayModeBar":False})


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    st.markdown(
        f"<div style='padding:4px 0 2px;'>"
        f"<span style='font-size:0.66rem;color:{TEXT_MUT};"
        f"letter-spacing:0.10em;text-transform:uppercase;'>"
        f"Production &amp; Industrial Engineering · BIT Sindri · B.Tech Final Year</span><br>"
        f"<span style='font-size:1.60rem;font-weight:700;color:{TEXT_PRI};"
        f"font-family:IBM Plex Mono,monospace;'>"
        f"🤖 ML-Powered Bearing Fault Dashboard</span><br>"
        f"<span style='font-size:0.82rem;color:{ACCENT_BLUE};'>"
        f"RF + SVM + Gradient Boosting + KNN Soft-Voting Ensemble  ·  "
        f"Ottawa UORED · CWRU · Generic</span></div>",
        unsafe_allow_html=True)
    st.markdown("<hr class='dv'>",unsafe_allow_html=True)

    params = render_sidebar()

    uploaded = st.file_uploader(
        "Upload bearing .mat file — Ottawa UORED · CWRU · Generic",
        type=["mat"],
        help="Ottawa: O-7-2.mat  |  CWRU: IR021_3.mat  |  Generic: any .mat")

    if uploaded is None:
        st.markdown(
            f'<div style="background:{PANEL_BG};border:1px solid {BORDER};"'
            f'border-radius:8px;padding:40px;text-align:center;margin-top:14px;">'
            f'<div style="font-size:2.5rem;">🤖</div>'
            f'<div style="font-size:1.0rem;font-weight:600;'
            f'color:{TEXT_PRI};margin:10px 0 6px;">Upload a .mat file to begin</div>'
            f'<div style="color:{TEXT_MUT};font-size:0.80rem;'
            f'max-width:520px;margin:0 auto;line-height:1.65;">'
            f'The ML ensemble will train on synthetic physics data matching '
            f'your bearing parameters, then classify your uploaded signal.<br><br>'
            f'Supports: Ottawa UORED · CWRU · Generic bearing .mat files</div></div>',
            unsafe_allow_html=True)
        return

    # ── Load data ──────────────────────────────────────────────────────────────
    data = load_data(uploaded)
    if data is None: return

    rpm_used = (data["rpm_detected"]
                if data.get("rpm_detected") and
                   data["dataset_type"]=="Ottawa UORED-VAFCLS"
                else params["rpm"])

    df = calc_freqs(rpm_used,params["n"],params["d"],params["D"],params["alpha"])

    # ── Train ML model (cached) ────────────────────────────────────────────────
    fs_for_train = data["fs"]
    with st.spinner("🤖 Training ML ensemble on synthetic bearing data… "
                    "(cached after first run)"):
        t0 = time.time()
        model, _ = train_model(
            df["bpfo"],df["bpfi"],df["bsf"],df["ftf"],df["fr"],
            fs=fs_for_train, n_per_class=300)
        elapsed = time.time()-t0

    st.markdown(
        f"<p style='color:{TEXT_MUT};font-size:0.70rem;'>"
        f"🤖 ML ensemble trained in {elapsed:.1f}s "
        f"(1500 synthetic samples · 5 classes · 62 features · soft-voting)</p>",
        unsafe_allow_html=True)

    # ── Feature extraction ─────────────────────────────────────────────────────
    with st.spinner("⚙️ Extracting 62-dim feature vector…"):
        sf = extract_signal_features(data, df)

    # ── ML Diagnosis ───────────────────────────────────────────────────────────
    diag = run_diagnosis(data, sf, df, model)

    # ── Plots ──────────────────────────────────────────────────────────────────
    with st.spinner("🔬 Rendering visualisations…"):
        figs = render_plots(data, sf, df, diag)

    # ── Row 1: Banner ──────────────────────────────────────────────────────────
    render_banner(diag, data.get("fault_fn"))
    st.markdown("<hr class='dv'>",unsafe_allow_html=True)

    # ── Row 2: Metric strip ────────────────────────────────────────────────────
    m1,m2,m3,m4,m5,m6 = st.columns(6)
    m1.metric("Sampling Rate",  f"{data['fs']/1e3:.1f} kHz")
    m2.metric("Samples",        f"{len(data['vibration']):,}")
    m3.metric("Duration",       f"{len(data['vibration'])/data['fs']:.2f} s")
    m4.metric("RPM",            f"{rpm_used:.0f}")
    m5.metric("ML Confidence",  f"{diag['conf']*100:.1f}%")
    m6.metric("Kurtosis (max)", f"{diag['max_kurt']:.2f}")

    st.markdown("<hr class='dv'>",unsafe_allow_html=True)

    # ── Dataset info ───────────────────────────────────────────────────────────
    fn  = data.get("fault_fn",{})
    ex  = data.get("extra",{})
    tmap={"outer":"tag-outer","inner":"tag-inner","ball":"tag-ball",
          "cage":"tag-cage","health":"tag-health"}
    tc  = tmap.get(fn.get("tag",""),"tag-health")
    ext = (f"<p style='margin:2px 0;font-size:0.76rem;'>"
           f"<b>Load:</b> {ex['load_N']:.1f} N &nbsp;|&nbsp; "
           f"<b>Temp:</b> {ex['temp_C']:.1f} °C</p>"
           if ex.get("load_N") is not None else "")
    st.markdown(
        f'<div class="ic">'
        f'<p style="color:{TEXT_MUT};font-size:0.62rem;text-transform:uppercase;'
        f'letter-spacing:0.06em;margin:0 0 4px;">Dataset Information</p>'
        f'<p style="margin:2px 0;font-size:0.76rem;"><b>Type:</b> {data["dataset_type"]}'
        f' &nbsp; <b>File:</b> {fn.get("raw","?")} '
        f'&nbsp; <b>Vib var:</b> <code>{data["vib_var"]}</code></p>'
        f'<p style="margin:2px 0;font-size:0.76rem;"><b>Filename label:</b> '
        f'<span class="tag {tc}">{fn.get("label","?")}</span> {fn.get("condition","")}'
        f' &nbsp; Bearing {fn.get("bearing","?")}</p>'
        f'{ext}</div>', unsafe_allow_html=True)

    # ── Tabs ───────────────────────────────────────────────────────────────────
    t1,t2,t3,t4,t5,t6 = st.tabs([
        "🤖 ML Probabilities",
        "📊 Statistical Features",
        "📈 Time Domain",
        "🎯 Envelope Spectrum",
        "🔁 ML vs Physics Radar",
        "🎵 Harmonic Ladder",
    ])

    with t1:
        st.markdown(
            f"<p style='color:{TEXT_MUT};font-size:0.74rem;'>"
            "Soft-voting ensemble output — probability assigned to each fault class. "
            "The taller bar is the ML prediction. "
            "Confidence >80% = high certainty.</p>",
            unsafe_allow_html=True)
        st.plotly_chart(figs["prob"],use_container_width=True)
        st.markdown(
            f'<div class="ic"><p style="color:{TEXT_MUT};font-size:0.72rem;">'
            f'<b>Algorithm:</b> Soft-Voting Ensemble — '
            f'Random Forest (200 trees) + SVM RBF (C=10) + '
            f'Gradient Boosting (100 est.) + KNN (k=7)<br>'
            f'<b>Feature vector:</b> 62 dimensions per file — '
            f'8 time-domain + 5 frequency-domain + 4 band energies + '
            f'4 harmonic scores + 4 ratios + 6 cross-features × 2 channels<br>'
            f'<b>Training:</b> 1500 synthetic samples (300 per class) '
            f'generated from the bearing kinematic model at your exact '
            f'BPFO/BPFI/BSF/FTF frequencies</p></div>',
            unsafe_allow_html=True)

    with t2: render_features(sf, diag)

    with t3:
        st.markdown(
            f"<p style='color:{TEXT_MUT};font-size:0.73rem;'>"
            "Raw waveforms. Amber dashed line = RMS level.</p>",
            unsafe_allow_html=True)
        st.plotly_chart(figs["td"],use_container_width=True)

    with t4:
        st.markdown(
            f"<p style='color:{TEXT_MUT};font-size:0.73rem;'>"
            f"Hilbert envelope spectrum. "
            f"<span style='color:{C_OUTER};'>Red</span>=BPFO  "
            f"<span style='color:{C_INNER};'>Cyan</span>=BPFI  "
            f"<span style='color:{C_BALL};'>Gold</span>=BSF  "
            f"<span style='color:{C_CAGE};'>Purple</span>=FTF</p>",
            unsafe_allow_html=True)
        st.plotly_chart(figs["env"],use_container_width=True)

    with t5:
        st.markdown(
            f"<p style='color:{TEXT_MUT};font-size:0.73rem;'>"
            "<span style='color:{INFO_PURPLE};'>Purple</span> = normalised physics "
            "harmonic score per fault type. "
            "<span style='color:{ACCENT_BLUE};'>Blue</span> = ML probability. "
            "Overlap confirms diagnosis.</p>".format(
                INFO_PURPLE=INFO_PURPLE,ACCENT_BLUE=ACCENT_BLUE),
            unsafe_allow_html=True)
        st.plotly_chart(figs["radar"],use_container_width=True)

    with t6:
        st.markdown(
            f"<p style='color:{TEXT_MUT};font-size:0.73rem;'>"
            "Integer harmonics of each defect frequency overlaid on the "
            "vibration envelope. Multiple coincident peaks confirm ML result.</p>",
            unsafe_allow_html=True)
        st.plotly_chart(figs["harm"],use_container_width=True)

    st.markdown("<hr class='dv'>",unsafe_allow_html=True)
    st.markdown(
        f"<p style='color:{TEXT_MUT};font-size:0.66rem;text-align:center;'>"
        f"ML Bearing Fault Dashboard · RF+SVM+GB+KNN Ensemble · "
        f"PIE B.Tech Final Year · BIT Sindri · SciPy · Scikit-Learn · Plotly · Streamlit</p>",
        unsafe_allow_html=True)

if __name__ == "__main__":
    main()
