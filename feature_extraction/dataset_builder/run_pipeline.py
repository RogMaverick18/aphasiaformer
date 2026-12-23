"""Run all 4 steps in order."""
from parse_cha      import run_parser
from label          import run_labeler
from build_dataset  import run_dataset_builder
from update_excel   import run_excel_updater

STEPS = [
    ("STEP 1  Parse CHA files",       run_parser),
    ("STEP 2  Assign labels",          run_labeler),
    ("STEP 3  Build dataset",          run_dataset_builder),
    ("STEP 4  Update Excel",           run_excel_updater),
]

if __name__ == "__main__":
    for title, fn in STEPS:
        print("\n" + "=" * 60)
        print(title)
        print("=" * 60)
        fn()
    print("\n" + "=" * 60)
    print("[OK] Pipeline complete")
    print("=" * 60)