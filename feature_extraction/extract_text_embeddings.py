import os
import re
import glob
import shutil
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModel

# =============================================================================
# 1. SETUP
# =============================================================================

# Paths
TRANSCRIPTS_DIR = "/kaggle/input/datasets/rogmaverick/aphasiabank/AphasiaBank/AphasiaBank/transcripts"
DATASET_CSV = "/kaggle/input/datasets/rogmaverick/aphasiabank/dataset.csv"
OUTPUT_DIR = "/kaggle/working/text_embeddings"

# ModernBERT supports 8192 context length!
MODEL_NAME = "answerdotai/ModernBERT-base"
device = "cuda" if torch.cuda.is_available() else "cpu"

# =============================================================================
# 2. CHAT PARSER
# =============================================================================

def extract_patient_text(cha_path):
    lines = []
    try:
        with open(cha_path, 'r', encoding='utf8') as f:
            is_par = False
            for line in f:
                if line.startswith('*PAR:'):
                    is_par = True
                    text = line[5:]
                elif line.startswith('*') or line.startswith('@'):
                    is_par = False
                    continue
                elif is_par:
                    text = line
                else:
                    continue
                
                if is_par:
                    text = re.sub(r'\[.*?\]', '', text)
                    text = re.sub(r'\<.*?\>', '', text)
                    text = re.sub(r'[^\w\s\.\,\?]', '', text)
                    if text.strip():
                        lines.append(text.strip())
    except Exception as e:
        print(f"Error parsing {cha_path}: {e}")
    return " ".join(lines)

# =============================================================================
# 3. EXTRACTION
# =============================================================================

def run_extraction():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    
    df = pd.read_csv(DATASET_CSV)
    unique_paths = df['wav_path'].dropna().unique()
    print(f"Found {len(unique_paths)} unique files.")
    
    print("Indexing transcript files to handle Kaggle symlinks...")
    cha_dict = {}
    search_dir = TRANSCRIPTS_DIR
    if not os.path.exists(search_dir) and os.path.exists("/kaggle/input"):
        print(f"WARNING: {search_dir} not found. Searching /kaggle/input globally...")
        search_dir = "/kaggle/input"
        
    if os.path.exists(search_dir):
        for root, _, files in os.walk(search_dir, followlinks=True):
            for f in files:
                if '.cha' in f.lower():
                    base_no_ext = os.path.splitext(f)[0]
                    cha_dict[base_no_ext] = os.path.join(root, f)
                    
    print(f"Indexed {len(cha_dict)} transcript files.")
                    
    missing, success = 0, 0
    with torch.no_grad():
        for wav_path in tqdm(unique_paths, desc="Extracting Text Embeddings"):
            cache_key = wav_path.replace("/", "_").replace("\\", "_") + "_text.npy"
            out_path = os.path.join(OUTPUT_DIR, cache_key)
            
            if os.path.exists(out_path):
                success += 1; continue
                
            # Extract base filename without extension (e.g., '1026-3')
            base_no_ext = os.path.splitext(os.path.basename(wav_path))[0]
            
            if base_no_ext in cha_dict:
                cha_full = cha_dict[base_no_ext]
            else:
                # Fallback manual path construction just in case
                parts = wav_path.replace("\\", "/").split('/')
                if len(parts) >= 4:
                    group, corpus = parts[1], parts[2]
                    cha_full = os.path.join(TRANSCRIPTS_DIR, corpus, group, f"{base_no_ext}.cha")
                    if not os.path.exists(cha_full):
                        missing += 1
                        np.save(out_path, np.zeros(768, dtype=np.float32))
                        continue
                else:
                    missing += 1
                    np.save(out_path, np.zeros(768, dtype=np.float32))
                    continue
            
            text = extract_patient_text(cha_full)
            if not text.strip():
                np.save(out_path, np.zeros(768, dtype=np.float32))
                continue
                
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=8192).to(device)
            outputs = model(**inputs)
            cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()
            np.save(out_path, cls_embedding)
            success += 1
            
    print(f"\nDone! Extracted: {success} | Missing: {missing}")
    print(f"Embeddings saved to: {OUTPUT_DIR}")
    
    print("\nZipping output directory for easy Kaggle download...")
    shutil.make_archive(OUTPUT_DIR, 'zip', OUTPUT_DIR)
    print(f"ZIP file created successfully: {OUTPUT_DIR}.zip")

if __name__ == "__main__":
    run_extraction()
