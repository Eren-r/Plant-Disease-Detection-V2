from pathlib import Path
import re

path = Path("docker-compose.yml")
lines = path.read_text(encoding="utf-8").splitlines()

start = next(
    (i for i, line in enumerate(lines)
     if re.match(r"^  streamlit:\s*$", line)),
    None
)

if start is None:
    raise SystemExit("Streamlit service not found.")

end = next(
    (i for i in range(start + 1, len(lines))
     if re.match(r"^  [A-Za-z0-9_-]+:\s*$", lines[i])),
    len(lines)
)

section = lines[start:end]

if any("8501/_stcore/health" in line for line in section):
    print("Health check already configured.")
else:
    ports_index = next(
        (i for i, line in enumerate(section)
         if line.strip() == "ports:"),
        None
    )

    if ports_index is None:
        raise SystemExit("Streamlit ports section not found.")

    insert_at = ports_index + 1
    while insert_at < len(section) and (
        not section[insert_at].strip()
        or section[insert_at].startswith("      ")
    ):
        insert_at += 1

    healthcheck = [
        "    healthcheck:",
        "      test:",
        "        - CMD",
        "        - python",
        "        - -c",
        "        - >-",
        "          import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5).read()",
        "      interval: 30s",
        "      timeout: 10s",
        "      start_period: 30s",
        "      retries: 3",
    ]

    lines[start + insert_at:start + insert_at] = healthcheck
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("SUCCESS: Streamlit health check inserted.")
