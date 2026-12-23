# AphasiaFormer

Feature extraction pipeline and final experimental results notebook for **AphasiaFormer** on the AphasiaBank dataset.

## Repository Structure
```text
├── Final_results.ipynb                        # End-to-end classification code, training, and final results
├── feature_extraction/
│   ├── kaggle_phase1_extraction.py            # Phase 1 acoustic feature extraction (openSMILE eGeMAPS)
│   ├── extract_text_embeddings.py             # Transcript embeddings extraction (ModernBERT-base)
│   ├── convert_audio.py                       # Audio preprocessing / conversion utility
│   └── dataset_builder/                       # CHAT (.cha) parsing, labeling, and dataset construction
│       ├── build_dataset.py
│       ├── label.py
│       ├── parse_cha.py
│       ├── run_pipeline.py
│       ├── update_excel.py
│       └── requirements.txt
└── .gitignore
```

## Notes
- Classification, model architecture, training, and evaluation code are already included inside `Final_results.ipynb`.
- Raw AphasiaBank audio/transcript data is not distributed here; request access directly from AphasiaBank and adjust dataset paths in the scripts if running locally or on Kaggle.
