"""
STEP 2 — Assign aphasia-type labels using a 5-tier priority system.

  Tier 0: @ID aphasia type from .cha file (file-embedded ground truth)
  Tier 1: Verified Boston Type from demo-data.xlsx (not U / NaN)
  Tier 2: Explicit @Comment label in .cha file
  Tier 3: Fluency Category from demographics  (FLU → ANO,  NFL → BRO)
  Tier 4: Rule-based classifier from CHA features

Input:  parsed_cha.csv  +  demo-data.xlsx
Output: labels.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

PARSED_CSV   = "./parsed_cha.csv"
DEMOGRAPHICS = "./demo-data.xlsx"
OUTPUT_CSV   = "./labels.csv"

# Boston Type / @ID codes to skip entirely (not usable for 3-class training)
EXCLUDE_LABELS = {'CON_APH', 'NCL', 'LATENT', 'GLO', 'TCM', 'TCS', 'MTC',
                  'OPT', 'OTH', 'NOTAPHASICBYWAB', 'ISOLATION', 'TRANSSENSORY',
                  'TRANSMOTOR', 'CONDUCTION'}
UNKNOWN_STR    = {'U', 'NAN', 'NONE', '', 'APHASIA'}

# Map @ID aphasia type strings → our 3-class labels
ID_TYPE_MAP = {
    'Anomic':          'ANO',
    'Broca':           'BRO',
    'Wernicke':        'WER',
    'Control':         'CON',
    'Conduction':      'EXCLUDE',
    'TransMotor':      'EXCLUDE',
    'TransSensory':    'EXCLUDE',
    'Global':          'EXCLUDE',
    'NotAphasicByWAB': 'EXCLUDE',
    'Isolation':       'EXCLUDE',
}


# ── Demographics loader ───────────────────────────────────────────────────────

def load_demographics() -> pd.DataFrame:
    demo = pd.read_excel(DEMOGRAPHICS, sheet_name='Time 1', header=0)
    demo = demo.rename(columns={
        'Participant ID':                              'participant_id',
        'Aphasia Type --Clin Impression -- Boston ':   'boston_type',
        'Aphasia Category -- Clin Impression':         'fluency_category',
    })
    demo['participant_id']   = demo['participant_id'].astype(str).str.strip().str.lower()
    demo['boston_type']      = demo['boston_type'].astype(str).str.strip().str.upper()
    demo['fluency_category'] = demo['fluency_category'].astype(str).str.strip().str.upper()
    return demo[['participant_id', 'boston_type', 'fluency_category']]


def is_unknown(val) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return True
    return str(val).strip().upper() in UNKNOWN_STR


# ── Tier 3: feature classifier ────────────────────────────────────────────────

def classify_from_features(row: pd.Series) -> tuple[str, float]:
    """
    Scores each class using weighted CHA features.
    Returns (label, confidence).  Label = UNK if confidence < 0.38.

    Wernicke:  neologisms, unintelligible output, relatively preserved
               utterance length
    Broca:     low MLU, phonemic paraphasia, phonological fragments
    Anomic:    near-normal MLU, high revision/self-correction rate,
               semantic paraphasia, filled pauses
    """
    mlu        = float(row.get('mlu',                0))
    pp_err     = int(row.get('err_phonemic',          0))
    sp_err     = int(row.get('err_semantic',          0))
    n_err      = int(row.get('err_neolog',            0))
    revisions  = int(row.get('revisions',             0))
    unintel    = int(row.get('unintelligible',        0))
    frags      = int(row.get('fragments',             0))
    fillers    = int(row.get('fillers',               0))
    para_rate  = float(row.get('paraphasia_rate',    0))
    rev_rate   = float(row.get('revision_rate',      0))
    unint_rate = float(row.get('unintelligible_rate',0))
    n_utts     = int(row.get('n_utterances',          0))

    if n_utts < 3:
        return 'UNK', 0.0

    # Wernicke: neologisms, unintelligible, relatively fluent
    wer = (n_err     * 4.0
         + unintel   * 2.0
         + unint_rate* 2.0
         + para_rate * 1.5
         + max(0, mlu - 3) * 0.5)

    # Broca: low MLU is the strongest single signal, plus phonemic errors
    bro = (max(0, (5.0 - mlu) * 2.5)
         + pp_err    * 2.5
         + frags     * 1.5
         - rev_rate  * 0.5)    # Broca less likely to self-correct

    # Anomic: near-normal MLU, word-finding behaviours, semantic errors
    ano = (max(0, mlu - 3.5) * 1.5
         + revisions * 1.5
         + rev_rate  * 3.0
         + sp_err    * 2.0
         + fillers   * 1.0
         + float(row.get('pauses_short', 0)) * 0.5)
    if para_rate > 5.0:        # high paraphasia → unlikely Anomic
        ano *= 0.5

    scores = {'ANO': max(0.0, ano), 'BRO': max(0.0, bro), 'WER': max(0.0, wer)}
    total  = sum(scores.values()) + 1e-9
    best   = max(scores, key=scores.get)
    conf   = round(scores[best] / total, 3)

    return ('UNK', conf) if conf < 0.38 else (best, conf)


# ── Main labeler ──────────────────────────────────────────────────────────────

def assign_labels(demo: pd.DataFrame, cha: pd.DataFrame) -> pd.DataFrame:
    cha = cha.copy()
    cha['pid_lower'] = cha['participant_id'].str.lower().str.strip()
    demo_lookup      = demo.set_index('participant_id')

    rows = []
    for _, r in cha.iterrows():
        pid    = r['pid_lower']
        corpus = r.get('corpus', '')
        group  = r.get('group', '')

        demo_row         = demo_lookup.loc[pid]      if pid in demo_lookup.index else None
        boston_type      = demo_row['boston_type']      if demo_row is not None else 'U'
        fluency_category = demo_row['fluency_category'] if demo_row is not None else 'U'

        base = dict(participant_id       = r['participant_id'],
                    corpus               = corpus,
                    group                = group,
                    boston_type_original = boston_type)

        # ── Tier 0: @ID aphasia type from CHA file (file-embedded ground truth)
        id_type = str(r.get('id_aphasia_type', '') or '').strip()
        if id_type and id_type.upper() not in UNKNOWN_STR:
            mapped = ID_TYPE_MAP.get(id_type)
            if mapped == 'CON':
                rows.append({**base, 'final_label': 'CON',
                             'label_source': 'cha_id_line', 'confidence': 1.0})
                continue
            elif mapped == 'EXCLUDE':
                rows.append({**base, 'final_label': 'EXCLUDE',
                             'label_source': 'cha_id_exclude', 'confidence': 1.0})
                continue
            elif mapped in ('ANO', 'BRO', 'WER'):
                rows.append({**base, 'final_label': mapped,
                             'label_source': 'cha_id_line', 'confidence': 1.0})
                continue

        # ── Tier 1: verified demographics label ──────────────────────────────
        bt = str(boston_type).upper()
        if not is_unknown(bt) and bt not in EXCLUDE_LABELS:
            rows.append({**base, 'final_label': bt,
                         'label_source': 'demographics', 'confidence': 1.0})
            continue

        # ── Control participants ──────────────────────────────────────────────
        if group == 'Control':
            rows.append({**base, 'final_label': 'CON',
                         'label_source': 'group_folder', 'confidence': 1.0})
            continue

        # ── Excluded label types ──────────────────────────────────────────────
        if bt in EXCLUDE_LABELS:
            rows.append({**base, 'final_label': 'EXCLUDE',
                         'label_source': 'demographics_exclude', 'confidence': 1.0})
            continue

        # ── Tier 2: @Comment in CHA ───────────────────────────────────────────
        cl = str(r.get('comment_label', '')).strip()
        if cl and cl not in ('None', 'nan', ''):
            rows.append({**base, 'final_label': cl.upper(),
                         'label_source': 'cha_comment', 'confidence': 0.92})
            continue

        # ── Tier 3: fluency category from demographics ────────────────────────
        fc = str(fluency_category).strip().upper()
        if fc == 'FLU':
            rows.append({**base, 'final_label': 'ANO',
                         'label_source': 'fluency_probable', 'confidence': 0.70})
            continue
        if fc == 'NFL':
            rows.append({**base, 'final_label': 'BRO',
                         'label_source': 'fluency_probable', 'confidence': 0.72})
            continue

        # ── Tier 4: CHA feature classifier ───────────────────────────────────
        label, conf = classify_from_features(r)
        rows.append({**base, 'final_label': label,
                     'label_source': 'cha_features', 'confidence': conf})

    return pd.DataFrame(rows)


def run_labeler():
    print("Loading demographics...")
    demo = load_demographics()
    print(f"  {len(demo)} participants in demographics")

    print("Loading parsed CHA features...")
    cha = pd.read_csv(PARSED_CSV)
    print(f"  {len(cha)} .cha files parsed")

    print("Assigning labels...")
    labeled = assign_labels(demo, cha)

    print("\n=== LABEL SUMMARY ===")
    print(labeled['final_label'].value_counts().to_string())
    print("\nLabel source:")
    print(labeled['label_source'].value_counts().to_string())

    labeled.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[OK] {len(labeled)} rows -> {OUTPUT_CSV}")


if __name__ == "__main__":
    run_labeler()