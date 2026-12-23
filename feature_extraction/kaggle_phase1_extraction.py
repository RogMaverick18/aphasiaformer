import os
import warnings
from pathlib import Path
from functools import partial
import shutil
import concurrent.futures

import numpy as np
import pandas as pd
import torchaudio
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# =============================================================================
# KAGGLE CELL 1: SETUP AND INSTALLATIONS
# Run this in the first cell of your Kaggle notebook to install dependencies:
# !pip install -q opensmile praat-parselmouth pandas numpy tqdm
# =============================================================================

# =============================================================================
# KAGGLE CELL 2: PHASE 1 UNIVERSAL FEATURE EXTRACTION
# =============================================================================

# --- Kaggle Environment Config ---
# Adjust these paths if your Kaggle dataset mount names differ slightly
DATASET_CSV = "/kaggle/input/datasets/rogmaverick/aphasiabank/dataset.csv"
KAGGLE_ROOT = "/kaggle/input/datasets/rogmaverick/aphasiabank/AphasiaBank/AphasiaBank"
WAV_ROOT = "/kaggle/input/datasets/rogmaverick/aphasiabank/AphasiaBank/AphasiaBank/wav"
CACHE_DIR = "/kaggle/working/features_cache"

try:
    import opensmile
    OPENSMILE_OK = True
except ImportError:
    OPENSMILE_OK = False
    warnings.warn("opensmile not installed. Run: !pip install opensmile")

N_EGEMAPS = 88
N_ACOUSTIC = N_EGEMAPS

def _resolve_wav_path(wav_path: str) -> str:
    """Resolve the relative path from the dataset CSV to the mounted Kaggle dataset path."""
    if os.path.isabs(wav_path):
        return wav_path
    if wav_path.startswith("wav/") or wav_path.startswith("wav\\"):
        return os.path.join(KAGGLE_ROOT, wav_path)
    return os.path.join(WAV_ROOT, wav_path)

def extract_egemaps(wav_path: str) -> np.ndarray:
    if not OPENSMILE_OK:
        return np.zeros(N_EGEMAPS, dtype=np.float32)
    try:
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        df_smile = smile.process_file(wav_path)
        return df_smile.values[0].astype(np.float32)
    except Exception as e:
        print(f"\nError eGeMAPS {wav_path}: {e}")
        return np.zeros(N_EGEMAPS, dtype=np.float32)

def extract_praat(wav_path: str) -> np.ndarray:
    if not PRAAT_OK:
        return np.zeros(N_PRAAT, dtype=np.float32)
    try:
        snd = parselmouth.Sound(wav_path)
        # F0 and generic stats
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=400.0)
        f0_arr = pitch.selected_array["frequency"]
        voiced = f0_arr[f0_arr > 0]
        f0_mean = float(np.mean(voiced)) if len(voiced) else 0.0
        f0_std = float(np.std(voiced)) if len(voiced) else 0.0
        voiced_frac = len(voiced) / max(len(f0_arr), 1)
        speaking_rate = voiced_frac * len(f0_arr) / max(snd.duration, 1e-6)

        # Harmonicity
        harmonicity = snd.to_harmonicity()
        hnr_vals = harmonicity.values[harmonicity.values != -200]
        hnr_mean = float(np.mean(hnr_vals)) if len(hnr_vals) else 0.0

        # Jitter / Shimmer
        pp = praat_call(snd, "To PointProcess (periodic, cc)", 60, 400)
        try:
            jitter = praat_call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        except Exception:
            jitter = 0.0
        try:
            shimmer = praat_call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        except Exception:
            shimmer = 0.0

        # Formants (F1, F2, F3)
        formant = snd.to_formant_burg(time_step=0.01)
        times = np.arange(0, snd.duration, 0.01)

        def _mean_formant(idx: int) -> float:
            vals = []
            for t in times:
                v = formant.get_value_at_time(idx, t)
                if v is not None and np.isfinite(v) and v > 0:
                    vals.append(v)
            return float(np.mean(vals)) if vals else 0.0

        f1_mean = _mean_formant(1)
        f2_mean = _mean_formant(2)
        f3_mean = _mean_formant(3)

        return np.array([
            f0_mean, f0_std, hnr_mean,
            float(jitter) if jitter is not None else 0.0,
            float(shimmer) if shimmer is not None else 0.0,
            float(voiced_frac), float(speaking_rate),
            f1_mean, f2_mean, f3_mean,
        ], dtype=np.float32)
    except Exception as e:
        print(f"\nError Praat {wav_path}: {e}")
        return np.zeros(N_PRAAT, dtype=np.float32)

def _cache_key(wav_path: str) -> str:
    return wav_path.replace("/", "_").replace("\\", "_") + ".npy"

def process_and_save(wav_local_path: str, full_wav_path: str, cache_dir: str):
    """Processes FULL audio file using ONLY OpenSMILE."""
    key = _cache_key(wav_local_path)
    cache_path = Path(cache_dir) / key
    
    if cache_path.exists():
        try:
            feat = np.load(cache_path)
            if feat.shape[0] == N_ACOUSTIC:
                return key, True
        except:
            pass # File corrupted, re-extract

    try:
        # We now process the ENTIRE file. OpenSMILE is fast enough to handle 30-60 min files natively.
        feat = extract_egemaps(full_wav_path)
        
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, feat)
                
        return key, True
    except Exception as e:
        print(f"Failed processing {full_wav_path}: {e}")
        return key, False

def run_extraction():
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    
    print(f"Loading ALL Data from: {DATASET_CSV}")
    # Read entire dataset ignoring all filters/splits
    df = pd.read_csv(DATASET_CSV)
    print(f"Total rows in dataset: {len(df)}")
    
    unique_wavs = df['wav_path'].dropna().unique()
    print(f"Found {len(unique_wavs)} unique audio files to process.")
    
    print("Starting universal acoustic feature extraction (over FULL audio durations)...")
    tasks = []
    
    # ProcessPoolExecutor for massive speedup. Kaggle P100 usually has >=2 cores.
    with concurrent.futures.ProcessPoolExecutor() as executor:
        for wav_local in unique_wavs:
            full_path = _resolve_wav_path(wav_local)
            tasks.append(executor.submit(process_and_save, wav_local, full_path, CACHE_DIR))
            
        success_count = 0
        for fut in tqdm(concurrent.futures.as_completed(tasks), total=len(tasks), desc="Extracting"):
            key, success = fut.result()
            if success:
                success_count += 1
                
    print(f"Extraction complete. Successfully processed: {success_count} / {len(unique_wavs)}")
    
    # -------------------------------------------------------------------------
    # KAGGLE CELL 3: ZIP THE OUTPUT FOR KAGGLE DATASET UPLOAD
    # -------------------------------------------------------------------------
    zip_path = "/kaggle/working/features_cache"
    print(f"Zipping features to {zip_path}.zip...")
    shutil.make_archive(zip_path, 'zip', CACHE_DIR)
    print("Done!")
    print("ACTION REQUIRED:")
    print("1. Hit 'Save Version' in Kaggle -> Advanced Settings -> Select 'Save output for this version'.")
    print("2. Once completed, navigate to this notebook's 'Output' section.")
    print("3. Click 'New Dataset' from Output to create your static features dataset.")

if __name__ == "__main__":
    run_extraction()