"""
STEP 1 — Parse all .cha transcript files.

Scans: transcripts/{Corpus}/{Group}/*.cha
Output: parsed_cha.csv
"""

import re
import csv
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

# ── Config ────────────────────────────────────────────────────────────────────
TRANSCRIPTS_DIR = Path("./transcripts")
OUTPUT_CSV      = "./parsed_cha.csv"


@dataclass
class CHAFeatures:
    participant_id: str        = ""
    corpus: str                = ""
    group: str                 = ""       # PWA / Control / Other
    cha_file: str              = ""

    # Utterance counts
    n_utterances: int          = 0
    total_words: int           = 0
    mlu: float                 = 0.0     # Mean Length of Utterance (words)

    # CHAT error codes  (AphasiaBank extended notation)
    err_phonemic: int          = 0       # [* p:n], [* p:w], [* p:m] etc.  → BRO signal
    err_semantic: int          = 0       # [* s:r], [* s:uk], [* s:ur] etc. → ANO signal
    err_neolog: int            = 0       # [* n:k], [* n:uk] etc.          → WER signal
    err_morphological: int     = 0       # [* m:...] morphological errors
    err_other: int             = 0       # [* d:sw], [* f:p] etc.
    err_total: int             = 0

    # Disfluency markers
    revisions: int             = 0       # [/] + [//] → ANO signal
    unintelligible: int        = 0       # xxx / www  → WER signal
    fragments: int             = 0       # &+ phonological fragments
    fillers: int               = 0       # uh, um, &uh, &um
    pauses_short: int          = 0       # (.)
    pauses_long: int           = 0       # (..) or (...)

    # Derived rates (per 100 words)
    paraphasia_rate: float     = 0.0
    error_rate: float          = 0.0
    revision_rate: float       = 0.0
    unintelligible_rate: float = 0.0

    # Labels extracted from the CHA file itself
    id_aphasia_type: Optional[str]     = None   # from @ID line (ground truth)
    comment_label: Optional[str]       = None   # from @Comment line
    comment_fluency: Optional[str]     = None   # from @Comment line


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_id_aphasia_type(text: str) -> Optional[str]:
    """Extract aphasia type from the @ID line for the PAR participant.

    Format: @ID: lang|corpus|PAR|age|sex|TYPE||role||score|
    Example: @ID: eng|ACWT|PAR|69;11.|female|Broca||Participant||63.9|
    """
    for line in text.splitlines():
        if line.startswith('@ID:') and '|PAR|' in line:
            fields = line.split('|')
            if len(fields) >= 6:
                atype = fields[5].strip()
                return atype if atype else None
    return None


def extract_comment_label(text: str):
    """Search @Comment / @Situation lines for explicit aphasia type or fluency."""
    aphasia_map = {
        'anomic': 'ANO', 'anomia': 'ANO',
        'broca': 'BRO',
        "wernicke's": 'WER', 'wernicke': 'WER',
        'global': 'GLO',
        'conduction': 'CON_APH',
        'transcortical motor': 'TCM',
        'transcortical sensory': 'TCS',
    }
    fluency_map = {
        'non-fluent': 'NFL', 'nonfluent': 'NFL', 'non fluent': 'NFL',
        'fluent': 'FLU',
    }
    found_label, found_fluency = None, None
    for line in text.splitlines():
        if not any(line.startswith(p) for p in ('@Comment', '@Situation', '@New Episode')):
            continue
        ll = line.lower()
        for kw, code in aphasia_map.items():
            if kw in ll and found_label is None:
                found_label = code
        for kw, code in fluency_map.items():
            if kw in ll and found_fluency is None:
                found_fluency = code
    return found_label, found_fluency


def clean_utterance(line: str) -> str:
    """Strip CHAT markup from a *PAR: line before word-counting."""
    line = re.sub(r'^\*\w+:\s*', '', line)
    line = re.sub(r'<[^>]*>\s*\[//?\]', '', line)   # retrace with scope
    line = re.sub(r'\[.*?\]', '', line)               # all bracket codes
    line = re.sub(r'&[+=\-]\S+', '', line)            # CHAT prefixes
    line = re.sub(r'\b0\b', '', line)                 # 0 (silence marker)
    line = re.sub(r'[.,?!:;+/"\']', '', line)
    line = re.sub(r'\b(xxx|www|yyy)\b', '', line, re.I)
    return line.strip()


def join_continuation_lines(text: str) -> list[str]:
    """CHAT lines starting with \\t are continuations of the previous line."""
    lines = []
    for raw in text.splitlines():
        if raw.startswith('\t') and lines:
            lines[-1] += ' ' + raw.strip()
        else:
            lines.append(raw)
    return lines


# ── Main parser ───────────────────────────────────────────────────────────────

def parse_cha_file(filepath: Path) -> CHAFeatures:
    feat = CHAFeatures()
    feat.cha_file       = str(filepath)
    feat.participant_id = filepath.stem

    # Corpus and group from path: transcripts/{Corpus}/{Group}/file.cha
    parts = filepath.parts
    try:
        tx_idx      = next(i for i, p in enumerate(parts) if p.lower() == 'transcripts')
        feat.corpus = parts[tx_idx + 1] if tx_idx + 1 < len(parts) else ''
        feat.group  = parts[tx_idx + 2] if tx_idx + 2 < len(parts) else ''
    except StopIteration:
        feat.corpus = filepath.parent.parent.name
        feat.group  = filepath.parent.name

    g = feat.group.lower()
    if g in ('pwa', 'pwas'):     feat.group = 'PWA'
    elif g in ('control', 'ctrl'): feat.group = 'Control'

    try:
        text = filepath.read_text(encoding='utf-8', errors='replace')
    except Exception:
        return feat

    feat.id_aphasia_type = extract_id_aphasia_type(text)
    feat.comment_label, feat.comment_fluency = extract_comment_label(text)
    lines = join_continuation_lines(text)

    for line in lines:
        if not line.startswith('*PAR:'):
            continue
        feat.n_utterances += 1

        # Extended CHAT error codes:  [* p:n], [* s:r], [* n:k], [* m:+ed] …
        feat.err_phonemic      += len(re.findall(r'\[\*\s+p[^\]]*\]', line, re.I))
        feat.err_semantic      += len(re.findall(r'\[\*\s+s[^\]]*\]', line, re.I))
        feat.err_neolog        += len(re.findall(r'\[\*\s+n[^\]]*\]', line, re.I))
        feat.err_morphological += len(re.findall(r'\[\*\s+m[^\]]*\]', line, re.I))
        feat.err_other         += len(re.findall(r'\[\*\s+[^psnm\s][^\]]*\]', line, re.I))

        feat.revisions        += len(re.findall(r'\[//?\]',       line))
        feat.unintelligible   += len(re.findall(r'\b(xxx|www)\b', line, re.I))
        feat.fragments        += len(re.findall(r'&\+\S+',        line))
        feat.fillers          += len(re.findall(
            r'\b(uh|um|uh-huh|mm|hmm)\b|&(uh|um)\b', line, re.I))
        feat.pauses_short     += len(re.findall(r'\(\.\)',        line))
        feat.pauses_long      += len(re.findall(r'\(\.{2,}\)',    line))
        feat.total_words      += len(clean_utterance(line).split())

    feat.err_total = (feat.err_phonemic + feat.err_semantic +
                      feat.err_neolog   + feat.err_morphological +
                      feat.err_other)

    n = max(feat.total_words, 1)
    feat.mlu                 = round(feat.total_words / max(feat.n_utterances, 1), 3)
    feat.paraphasia_rate     = round((feat.err_phonemic + feat.err_semantic + feat.err_neolog) / n * 100, 3)
    feat.error_rate          = round(feat.err_total       / n * 100, 3)
    feat.revision_rate       = round(feat.revisions       / n * 100, 3)
    feat.unintelligible_rate = round(feat.unintelligible  / n * 100, 3)
    return feat


def run_parser():
    print(f"Scanning: {TRANSCRIPTS_DIR.resolve()}")
    cha_files = [
        f for f in TRANSCRIPTS_DIR.rglob("*.cha")
        if '0docs' not in f.parts          # skip documentation folders
    ]
    print(f"Found {len(cha_files)} .cha files\n")

    results = []
    for i, f in enumerate(cha_files, 1):
        feat = parse_cha_file(f)
        results.append(asdict(feat))
        if i % 100 == 0:
            print(f"  Parsed {i}/{len(cha_files)} ...")

    if not results:
        print("No .cha files found — check TRANSCRIPTS_DIR path.")
        return

    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[OK] {len(results)} rows -> {OUTPUT_CSV}")
    print(f"    PWA:     {sum(1 for r in results if r['group'] == 'PWA')}")
    print(f"    Control: {sum(1 for r in results if r['group'] == 'Control')}")
    print(f"    With @ID aphasia type: {sum(1 for r in results if r['id_aphasia_type'])}")
    print(f"    With @Comment label:   {sum(1 for r in results if r['comment_label'])}")


if __name__ == "__main__":
    run_parser()