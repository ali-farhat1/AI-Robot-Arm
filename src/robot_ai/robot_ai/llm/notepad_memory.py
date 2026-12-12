"""
Skye's NoteBook Memory, Short Term things he wants to remember.
There is a limit to how much stuff he can keep to his mind. 

Might Consider to make this the only Short Term Memory Skye gets,
Instead of Chat-Memory. Depends on performance, with or without.
"""

import os
import json
from pathlib import Path


# -------------------------
# Memory Path
# -------------------------

BASE = str(Path(__file__).resolve().parent.parent / "memory")
NOTEPAD_MEMORY_PATH = os.path.join(BASE, "notepad.json")

# Limit To How Much Lines In NotePad
NOTEPAD_LIMIT = 15

os.makedirs(BASE, exist_ok=True)


# -------------------------
# Save / Load
# -------------------------

def _save(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def _load(path):
    if not os.path.exists(path):
        return []

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# -------------------------
# Notes
# -------------------------

def add_note(note):
    notes = _load(NOTEPAD_MEMORY_PATH)

    if len(notes) >= NOTEPAD_LIMIT:
        return "Notepad is full."

    notes.append(note)

    _save(NOTEPAD_MEMORY_PATH, notes)

    return None


def edit_note(number, new_note):
    notes = _load(NOTEPAD_MEMORY_PATH)

    if 1 <= number <= len(notes):
        notes[number - 1] = new_note
        _save(NOTEPAD_MEMORY_PATH, notes)
    else:
        return "Note doesn't exist."

    return None


def remove_note(number):
    notes = _load(NOTEPAD_MEMORY_PATH)

    if 1 <= number <= len(notes):
        notes.pop(number - 1)
        _save(NOTEPAD_MEMORY_PATH, notes)
    else:
        return "Note doesn't exist."

    return None


def get_notes():
    notes = _load(NOTEPAD_MEMORY_PATH)

    return "\n".join(
        f"Note {i}: {note}"
        for i, note in enumerate(notes, start=1)
    )
