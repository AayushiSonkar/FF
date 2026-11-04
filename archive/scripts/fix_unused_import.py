"""
fix_unused_import.py  -  one-off helper (delete it afterwards).

Removes ONLY the unused import of `select_corners_with_mouse` (the old OpenCV mouse window) from
src/app/streamlit_app.py. Nothing else is changed.

Safety:
- Makes a backup first: src/app/streamlit_app.py.backup5 (never overwrites an existing backup).
- If the name is still USED anywhere (not only imported), or the file mentions imshow, it STOPS and writes nothing,
  and prints those lines so you can send them to me.
- Then runs:
    python -m py_compile src/board/click_calibration.py tests/test_click_calibration.py src/app/streamlit_app.py
    python -m pytest -q tests/test_click_calibration.py tests/test_app.py

Run from the project root, .venv active:   python fix_unused_import.py
"""

import re
import subprocess
import sys
from pathlib import Path

APP = Path("src/app/streamlit_app.py")
BACKUP = Path("src/app/streamlit_app.py.backup5")
NAME = "select_corners_with_mouse"

# single line:  from src.board.board_selection import a, b, c   # optional comment
SINGLE = re.compile(r"^(from src\.board\.board_selection import )([^#\n(]+?)([ \t]*#.*)?$", re.M)
# parenthesised:  from src.board.board_selection import (\n    a,\n    b,\n)
BLOCK = re.compile(r"^from src\.board\.board_selection import \(([^)]*)\)[ \t]*(#.*)?$", re.M)


def remove_from_imports(text):
    """Remove NAME from the board_selection import statements. Returns (new_text, number_of_statements_changed)."""
    changed = 0

    def single(match):
        nonlocal changed
        names = [n.strip() for n in match.group(2).split(",") if n.strip()]
        if NAME not in names:
            return match.group(0)
        changed += 1
        names.remove(NAME)
        if not names:
            return "\0REMOVE\0"
        return match.group(1) + ", ".join(names) + (match.group(3) or "")

    def block(match):
        nonlocal changed
        if NAME not in match.group(1):
            return match.group(0)
        if "#" in match.group(1):
            raise ValueError("The multi-line import contains comments; please send me those lines.")
        changed += 1
        names = [n.strip() for n in match.group(1).replace("\n", " ").split(",") if n.strip() and n.strip() != NAME]
        if not names:
            return "\0REMOVE\0"
        return "from src.board.board_selection import (\n" + "".join(f"    {n},\n" for n in names) + ")" + (match.group(2) or "")

    text = BLOCK.sub(block, text)
    text = SINGLE.sub(single, text)
    text = re.sub(r"\0REMOVE\0\n?", "", text)
    return text, changed


def lines_with(text, word):
    return [f"{number}: {line.strip()}" for number, line in enumerate(text.splitlines(), 1) if word in line]


def main():
    if not APP.is_file():
        sys.exit(f"STOP: {APP} not found. Run this from D:\\FairStrike_Final.")
    if BACKUP.exists():
        sys.exit(f"STOP: {BACKUP} already exists. I will not overwrite a backup. Rename or remove it first.")
    original = APP.read_text(encoding="utf-8")
    print(f"Lines mentioning {NAME} before the fix:")
    print("  " + "\n  ".join(lines_with(original, NAME) or ["(none)"]))

    try:
        fixed, changed = remove_from_imports(original)
    except ValueError as error:
        sys.exit(f"STOP: nothing was changed. {error}")
    if changed == 0:
        print("\nSTOP: nothing was changed. No import statement of that name was found in the expected form.")
        sys.exit(1)
    problems = lines_with(fixed, NAME) + lines_with(fixed, "imshow")
    if problems:
        print("\nSTOP: nothing was changed. The file still uses the OpenCV mouse window in other places:")
        print("  " + "\n  ".join(problems))
        sys.exit(1)
    compile(fixed, str(APP), "exec")

    BACKUP.write_text(original, encoding="utf-8")
    APP.write_text(fixed, encoding="utf-8")
    print(f"\nRemoved the unused import. Backup: {BACKUP}")

    files = ["src/board/click_calibration.py", "tests/test_click_calibration.py", "src/app/streamlit_app.py"]
    print("\nRunning: python -m py_compile " + " ".join(files))
    if subprocess.call([sys.executable, "-m", "py_compile", *files]) != 0:
        sys.exit("STOP: a file does not compile.")
    print("OK: all files compile")
    print("\nRunning: python -m pytest -q tests/test_click_calibration.py tests/test_app.py\n")
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "tests/test_click_calibration.py", "tests/test_app.py"]))


if __name__ == "__main__":
    main()
