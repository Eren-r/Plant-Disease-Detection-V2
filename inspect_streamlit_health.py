from pathlib import Path
import re

lines = Path("docker-compose.yml").read_text(encoding="utf-8").splitlines()

start = next(
    (i for i, line in enumerate(lines) if re.match(r"^  streamlit:\s*$", line)),
    None
)

if start is None:
    raise SystemExit("Streamlit service not found.")

end = len(lines)

for i in range(start + 1, len(lines)):
    if re.match(r"^  [A-Za-z0-9_-]+:\s*$", lines[i]):
        end = i
        break

print("========== COMPLETE STREAMLIT SERVICE ==========")
for i in range(start, end):
    print(f"{i + 1:03}: {lines[i]}")

print("\n========== END OF SERVICE ==========")
