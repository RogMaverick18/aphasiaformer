"""
STEP 3 — Match labels to WAV files and build the final dataset CSV
         with stratified train / val / test splits.

WAV structure:   wav/{Control|PWA}/{Corpus}/{participant}.wav
Output:          dataset.csv  +  dataset_report.txt
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit

LABELS_CSV  = "./labels.csv"
WAV_DIR     = Path("./wav")
OUTPUT_CSV  = "./dataset.csv"
REPORT_TXT  = "./dataset_report.txt"

TRAIN_LABELS = {'ANO', 'BRO', 'WER'}
LABEL_INT    = {'ANO': 0, 'BRO': 1, 'WER': 2}

TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
RANDOM_SEED  = 42
CONF_THRESH  = 0.60        # rows below this go to 'review' split


# ── WAV index ─────────────────────────────────────────────────────────────────

def build_wav_index(wav_dir: Path) -> dict[str, Path]:
    """participant_id (lowercase) → absolute wav path"""
    return {f.stem.lower().strip(): f for f in wav_dir.rglob("*.wav")}


# ── Stratified split ──────────────────────────────────────────────────────────

def stratified_split(df: pd.DataFrame) -> pd.Series:
    """Return a Series of split labels ('train' / 'val' / 'test') aligned to df.index."""
    X = df.index.values
    y = df['final_label'].values

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=TEST_RATIO, random_state=RANDOM_SEED)
    trainval_idx, test_idx = next(sss1.split(X, y))

    sss2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=VAL_RATIO / (TRAIN_RATIO + VAL_RATIO),
        random_state=RANDOM_SEED
    )
    train_idx, val_idx = next(sss2.split(X[trainval_idx], y[trainval_idx]))

    splits = pd.Series('train', index=df.index)
    splits.iloc[trainval_idx[val_idx]] = 'val'
    splits.iloc[test_idx]              = 'test'
    return splits


# ── Main ──────────────────────────────────────────────────────────────────────

def run_dataset_builder():
    print("Loading labels...")
    labels = pd.read_csv(LABELS_CSV)
    print(f"  {len(labels)} labeled participants")

    print("Indexing WAV files...")
    # Use script-relative root so paths work regardless of working directory
    project_root = Path(__file__).parent.resolve()
    wav_index = build_wav_index(project_root / WAV_DIR)
    print(f"  {len(wav_index)} WAV files found")

    labels['pid_lower'] = labels['participant_id'].str.lower().str.strip()
    # Store relative POSIX paths (e.g. wav/PWA/ACWT/ACWT01a.wav) for portability
    labels['wav_path']  = labels['pid_lower'].map(
        lambda p: wav_index[p].relative_to(project_root).as_posix()
                  if p in wav_index else '')

    matched   = labels[labels['wav_path'] != ''].copy()
    unmatched = labels[labels['wav_path'] == ''].copy()
    print(f"  Matched: {len(matched)}   Unmatched (no WAV): {len(unmatched)}")

    if len(unmatched):
        print("\n  [!] Unmatched participants:")
        for _, row in unmatched.iterrows():
            print(f"     {row['participant_id']}  ({row['corpus']}/{row['group']})")

    # ── Training pool: ANO / BRO / WER with WAV ───────────────────────────────
    pool = matched[matched['final_label'].isin(TRAIN_LABELS)].copy().reset_index(drop=True)
    print(f"\nTraining pool (ANO/BRO/WER): {len(pool)}")
    print(pool['final_label'].value_counts().to_string())

    high = pool[pool['confidence'] >= CONF_THRESH].copy().reset_index(drop=True)
    low  = pool[pool['confidence'] <  CONF_THRESH].copy().reset_index(drop=True)
    print(f"\nHigh-confidence (>={CONF_THRESH}): {len(high)}")
    print(f"Low-confidence  (<{CONF_THRESH}): {len(low)}  -- dropped (no ground truth)")

    high['split'] = stratified_split(high)

    # ── Controls ──────────────────────────────────────────────────────────────
    controls = matched[matched['final_label'] == 'CON'].copy()
    controls['split']     = 'control'
    controls['label_int'] = -1

    # ── Assemble (low-confidence samples excluded) ────────────────────────────
    high['label_int'] = high['final_label'].map(LABEL_INT)

    dataset = pd.concat([high, controls], ignore_index=True)
    dataset = dataset.drop(columns=['pid_lower'], errors='ignore')

    # ── Deduplicate: same participant in multiple corpora (e.g. CC mirrors) ──
    SOURCE_PRIORITY = ['cha_id_line', 'demographics', 'fluency_probable',
                       'cha_features', 'group_folder']
    dataset['_src_rank'] = dataset['label_source'].map(
        lambda s: SOURCE_PRIORITY.index(s) if s in SOURCE_PRIORITY else 99)
    before = len(dataset)
    dataset = (dataset.sort_values('_src_rank')
                      .drop_duplicates(subset='participant_id', keep='first')
                      .drop(columns=['_src_rank'])
                      .reset_index(drop=True))
    dropped_dups = before - len(dataset)
    if dropped_dups:
        print(f"\n  Removed {dropped_dups} duplicate participant(s) (same person, multiple corpora)")

    col_order = ['participant_id', 'corpus', 'group', 'final_label', 'label_int',
                 'wav_path', 'split', 'label_source', 'confidence', 'boston_type_original']
    dataset = dataset[[c for c in col_order if c in dataset.columns]]
    dataset.to_csv(OUTPUT_CSV, index=False)

    # ── Report ────────────────────────────────────────────────────────────────
    lines = [
        "=" * 60,
        "APHASIA DATASET BUILD REPORT",
        "=" * 60,
        f"\nTotal rows:            {len(dataset)}",
        f"High-conf training:    {len(high)}",
        f"Dropped (low-conf):    {len(low)}",
        f"Controls:              {len(controls)}",
        f"Unmatched (no WAV):    {len(unmatched)}",
        "\nClass distribution per split:",
    ]
    for split in ['train', 'val', 'test']:
        sub = high[high['split'] == split]
        lines.append(f"\n  {split}  ({len(sub)} samples):")
        lines += [f"    {k}: {v}" for k, v in sub['final_label'].value_counts().items()]
    lines += [
        "\nLabel source (training pool):",
        pool['label_source'].value_counts().to_string(),
    ]

    report = '\n'.join(lines)
    print('\n' + report)
    Path(REPORT_TXT).write_text(report, encoding='utf-8')

    print(f"\n[OK] dataset -> {OUTPUT_CSV}")
    print(f"[OK] report  -> {REPORT_TXT}")


if __name__ == "__main__":
    run_dataset_builder()