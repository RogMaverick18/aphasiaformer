"""
STEP 4 — Write demo-data-labeled.xlsx.

Adds 6 new columns to the 'Time 1' sheet:
  Final_Label        resolved aphasia type
  Label_Source       how the label was derived
  Label_Confidence   0.0 – 1.0
  In_Dataset         Yes / No  (has a matched WAV)
  Dataset_Split      train / val / test / control / review / —
  WAV_Path           absolute path to .wav file

Cells are colour-coded by label and confidence for easy review.
"""

import pandas as pd
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter

DEMOGRAPHICS = "./demo-data.xlsx"
DATASET_CSV  = "./dataset.csv"
LABELS_CSV   = "./labels.csv"
OUTPUT_XLSX  = "./demo-data-labeled.xlsx"

LABEL_FILL = {
    'ANO':     'D4EDDA',   # green
    'BRO':     'CCE5FF',   # blue
    'WER':     'FFF3CD',   # amber
    'CON':     'E2E3E5',   # grey
    'GLO':     'F8D7DA',   # red
    'EXCLUDE': 'F5C6CB',
    'UNK':     'FDE2E4',
    '—':       'FFFFFF',
}
SOURCE_FILL = {
    'cha_id_line':            'A9DFBF',   # strong green (ground truth from CHA)
    'cha_id_exclude':         'F5C6CB',   # red  (excluded type from CHA)
    'demographics':           'C3E6CB',
    'cha_comment':            'B8DAFF',
    'fluency_probable':       'FFEEBA',
    'cha_features':           'D6D8DB',
    'group_folder':           'E2E3E5',
    'demographics_exclude':   'F5C6CB',
}
SPLIT_FILL = {
    'train': 'D4EDDA', 'val': 'CCE5FF', 'test': 'FFF3CD',
    'control': 'E2E3E5', 'review': 'FFEEBA',
}
CONF_FILL = [
    (0.90, 'C3E6CB'),
    (0.70, 'FFF3CD'),
    (0.50, 'FFEEBA'),
    (0.00, 'F8D7DA'),
]


def make_fill(hex_color: str) -> PatternFill:
    return PatternFill(start_color=hex_color, end_color=hex_color, fill_type='solid')


def conf_fill(val) -> PatternFill:
    try:
        v = float(val)
        for threshold, color in CONF_FILL:
            if v >= threshold:
                return make_fill(color)
    except (TypeError, ValueError):
        pass
    return make_fill('FFFFFF')


def run_excel_updater():
    print("Loading demographics...")
    demo = pd.read_excel(DEMOGRAPHICS, sheet_name='Time 1', header=0)

    print("Loading labels / dataset index...")
    labels  = pd.read_csv(LABELS_CSV)
    dataset = pd.read_csv(DATASET_CSV)

    for df in (labels, dataset, demo):
        col = 'Participant ID' if 'Participant ID' in df.columns else 'participant_id'
        df['_pid'] = df[col].astype(str).str.lower().str.strip()

    label_lkp   = labels.drop_duplicates(subset='_pid', keep='first').set_index('_pid')
    dataset_lkp = dataset.drop_duplicates(subset='_pid', keep='first').set_index('_pid')

    def get(pid, lkp, field, default='—'):
        if pid in lkp.index:
            v = lkp.at[pid, field]
            return v if pd.notna(v) else default
        return default

    demo['Final_Label']      = demo['_pid'].apply(lambda p: get(p, label_lkp,   'final_label'))
    demo['Label_Source']     = demo['_pid'].apply(lambda p: get(p, label_lkp,   'label_source'))
    demo['Label_Confidence'] = demo['_pid'].apply(lambda p: get(p, label_lkp,   'confidence'))
    demo['In_Dataset']       = demo['_pid'].apply(lambda p: 'Yes' if p in dataset_lkp.index else 'No')
    demo['Dataset_Split']    = demo['_pid'].apply(lambda p: get(p, dataset_lkp, 'split'))
    demo['WAV_Path']         = demo['_pid'].apply(lambda p: get(p, dataset_lkp, 'wav_path'))
    demo = demo.drop(columns=['_pid'])

    # ── Write with formatting ─────────────────────────────────────────────────
    print("Writing formatted workbook...")
    with pd.ExcelWriter(OUTPUT_XLSX, engine='openpyxl') as writer:
        demo.to_excel(writer, sheet_name='Time 1', index=False)

        # Preserve other sheets
        original = pd.read_excel(DEMOGRAPHICS, sheet_name=None, header=0)
        for sheet, df in original.items():
            if sheet != 'Time 1':
                df.to_excel(writer, sheet_name=sheet, index=False)

        ws = writer.sheets['Time 1']
        headers   = [c.value for c in ws[1]]
        new_cols  = ['Final_Label', 'Label_Source', 'Label_Confidence',
                     'In_Dataset', 'Dataset_Split', 'WAV_Path']
        col_idx   = {h: headers.index(h) + 1 for h in new_cols if h in headers}

        # Header row styling
        hdr_fill = make_fill('2C3E50')
        hdr_font = Font(color='FFFFFF', bold=True, size=10)
        for col_n, cell in enumerate(ws[1], 1):
            cell.fill      = hdr_fill
            cell.font      = hdr_font
            cell.alignment = Alignment(horizontal='center', wrap_text=True)
            ws.column_dimensions[get_column_letter(col_n)].width = 16

        for h in new_cols:
            if h in col_idx:
                ws.column_dimensions[get_column_letter(col_idx[h])].width = 24

        # Data row colouring
        for row_i in range(2, ws.max_row + 1):

            if 'Final_Label' in col_idx:
                cell = ws.cell(row_i, col_idx['Final_Label'])
                cell.fill      = make_fill(LABEL_FILL.get(str(cell.value), 'FFFFFF'))
                cell.font      = Font(bold=True, size=10)
                cell.alignment = Alignment(horizontal='center')

            if 'Label_Source' in col_idx:
                cell = ws.cell(row_i, col_idx['Label_Source'])
                cell.fill      = make_fill(SOURCE_FILL.get(str(cell.value), 'FFFFFF'))
                cell.alignment = Alignment(horizontal='center')

            if 'Label_Confidence' in col_idx:
                cell = ws.cell(row_i, col_idx['Label_Confidence'])
                cell.fill          = conf_fill(cell.value)
                cell.number_format = '0.00'

            if 'Dataset_Split' in col_idx:
                cell = ws.cell(row_i, col_idx['Dataset_Split'])
                cell.fill      = make_fill(SPLIT_FILL.get(str(cell.value), 'FFFFFF'))
                cell.alignment = Alignment(horizontal='center')

            if 'In_Dataset' in col_idx:
                cell = ws.cell(row_i, col_idx['In_Dataset'])
                cell.alignment = Alignment(horizontal='center')

        ws.freeze_panes = 'B2'   # freeze header + participant ID column

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n=== EXCEL UPDATE SUMMARY ===")
    print(f"Total rows: {len(demo)}")
    print("\nFinal_Label distribution:")
    print(demo['Final_Label'].value_counts().to_string())
    print("\nLabel_Source distribution:")
    print(demo['Label_Source'].value_counts().to_string())
    print(f"\nIn_Dataset: Yes={demo['In_Dataset'].eq('Yes').sum()}  "
          f"No={demo['In_Dataset'].eq('No').sum()}")
    print(f"\n[OK] Saved -> {OUTPUT_XLSX}")


if __name__ == "__main__":
    run_excel_updater()