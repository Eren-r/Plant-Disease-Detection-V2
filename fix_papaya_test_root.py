from pathlib import Path

path = Path("test_multicrop_api.py")
source = path.read_text(encoding="utf-8")

old = '"Papaya": Path("data/papaya"),'
new = '"Papaya": Path("data/papaya/raw_clean_v4"),'

if old not in source:
    raise SystemExit("Expected Papaya root setting not found. No changes made.")

path.write_text(source.replace(old, new, 1), encoding="utf-8")
print("Updated Papaya dataset root successfully.")
