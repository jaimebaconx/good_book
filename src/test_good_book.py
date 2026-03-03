"""
test_good_book.py — Automated test suite for The Good Book
Run from project root: python src/test_good_book.py
"""

import sys
import os
import re
from pathlib import Path

# ── Point to the same settings as good_book.py
KNOWLEDGE_FOLDER = r"E:\PythonWorkspace\goodbook\knowledge"
CHROMA_FOLDER    = r"E:\PythonWorkspace\goodbook\data\chroma"
MODEL_NAME       = "ALIENTELLIGENCE/holybible"
KJV_FILE         = r"E:\PythonWorkspace\goodbook\knowledge\bible\kjv.txt"

# ── Import shared components from good_book
sys.path.insert(0, str(Path(__file__).parent))
from good_book import (
    load_kjv_index,
    lookup_verse,
    verify_and_correct_references,
    BOOK_ALIASES,
    kjv_index,
    kjv_chapters,
)

# ── Colors for terminal output
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

passed = 0
failed = 0
warned = 0

def ok(label, detail=""):
    global passed
    passed += 1
    print(f"  {GREEN}✓{RESET} {label}" + (f" — {detail}" if detail else ""))

def fail(label, detail=""):
    global failed
    failed += 1
    print(f"  {RED}✗{RESET} {label}" + (f" — {detail}" if detail else ""))

def warn(label, detail=""):
    global warned
    warned += 1
    print(f"  {YELLOW}⚠{RESET} {label}" + (f" — {detail}" if detail else ""))

def section(title):
    print(f"\n{BOLD}{'─' * 50}{RESET}")
    print(f"{BOLD}  {title}{RESET}")
    print(f"{BOLD}{'─' * 50}{RESET}")


# ════════════════════════════════════════════════
# 1. KJV INDEX LOADING
# ════════════════════════════════════════════════
section("1. KJV Index Loading")

load_kjv_index(KJV_FILE)

if len(kjv_index) >= 24000:
    ok(f"Verse count", f"{len(kjv_index):,} verses loaded")
elif len(kjv_index) >= 20000:
    warn(f"Verse count low", f"{len(kjv_index):,} verses — some may be missing")
else:
    fail(f"Verse count critically low", f"{len(kjv_index):,} verses")

if "john 3:16" in kjv_index:
    ok("John 3:16 indexed")
else:
    fail("John 3:16 not in index")

if "genesis 1:1" in kjv_index:
    ok("Genesis 1:1 indexed")
else:
    fail("Genesis 1:1 not in index")

if "revelation 22:21" in kjv_index:
    ok("Revelation 22:21 indexed (last verse)")
else:
    warn("Revelation 22:21 not found — index may be truncated")


# ════════════════════════════════════════════════
# 2. DIRECT VERSE LOOKUP (/verse)
# ════════════════════════════════════════════════
section("2. Direct Verse Lookup (/verse)")

verse_tests = [
    ("john",          "3",  "16",  "For God so loved"),
    ("romans",        "8",  "28",  "all things work together"),
    ("1 corinthians", "13", "4",   "charity suffereth long"),
    ("psalms",        "23", "1",   "LORD is my shepherd"),
    ("genesis",       "1",  "1",   "In the beginning"),
    ("revelation",    "22", "21",  "grace"),
]

for book, chap, verse, expected_fragment in verse_tests:
    result = lookup_verse(book, chap, verse)
    if result is None:
        fail(f"{book.title()} {chap}:{verse}", "not found in index")
    elif expected_fragment.lower() in result.lower():
        ok(f"{book.title()} {chap}:{verse}", f"contains '{expected_fragment}'")
    else:
        fail(f"{book.title()} {chap}:{verse}", f"expected '{expected_fragment}' but got: {result[:80]}")


# ════════════════════════════════════════════════
# 3. CHAPTER LOOKUP (/read)
# ════════════════════════════════════════════════
section("3. Chapter Lookup (/read)")

chapter_tests = [
    ("psalms",  "23", 6,  "LORD is my shepherd"),
    ("john",    "3",  36, "For God so loved"),
    ("genesis", "1",  31, "In the beginning"),
    ("1 john",  "3",  24, "Behold, what manner"),
]

for book, chap, expected_min_verses, expected_fragment in chapter_tests:
    result = lookup_verse(book, chap, None)
    if result is None:
        fail(f"{book.title()} {chap}", "chapter not found")
        continue
    verse_count = len(re.findall(r'^\s+\d+\.', result, re.MULTILINE))
    if verse_count < expected_min_verses:
        warn(f"{book.title()} {chap}", f"only {verse_count} verses (expected {expected_min_verses}+)")
    else:
        ok(f"{book.title()} {chap}", f"{verse_count} verses found")
    if expected_fragment.lower() in result.lower():
        ok(f"  Content check", f"contains '{expected_fragment}'")
    else:
        fail(f"  Content check", f"expected '{expected_fragment}'")


# ════════════════════════════════════════════════
# 4. BOOK ALIAS MAP
# ════════════════════════════════════════════════
section("4. Book Alias Map")

alias_tests = [
    ("jn",    "john"),
    ("1cor",  "1 corinthians"),
    ("ps",    "psalms"),
    ("psa",   "psalms"),
    ("psalm", "psalms"),
    ("rev",   "revelation"),
    ("gen",   "genesis"),
    ("matt",  "matthew"),
    ("1pet",  "1 peter"),
    ("jas",   "james"),
]

for alias, expected in alias_tests:
    result = BOOK_ALIASES.get(alias)
    if result == expected:
        ok(f"'{alias}' → '{expected}'")
    else:
        fail(f"'{alias}'", f"expected '{expected}', got '{result}'")


# ════════════════════════════════════════════════
# 5. REFERENCE VERIFICATION
# ════════════════════════════════════════════════
section("5. Reference Verification (verify_and_correct_references)")

# Test: correct reference — should be unchanged
correct_answer = 'John 3:16 — "For God so loved the world, that he gave his only begotten Son"'
result = verify_and_correct_references(correct_answer)
if "corrected" not in result.lower() and "warning" not in result.lower():
    ok("Correct reference left unchanged")
else:
    fail("Correct reference was incorrectly flagged", result)

# Test: wrong reference — should be corrected
wrong_answer = 'Genesis 4:18 — "Who against hope believed in hope, that he might become the father of many nations"'
result = verify_and_correct_references(wrong_answer)
if "corrected" in result.lower():
    ok("Misattributed reference detected and corrected", result[:80])
else:
    warn("Misattributed reference not caught", f"Got: {result[:80]}")

# Test: fabricated verse — reference exists but text doesn't match
fabricated = 'John 3:16 — "And the Lord spoke unto Moses saying go forth into the wilderness"'
result = verify_and_correct_references(fabricated)
if "WARNING" in result or "corrected" in result.lower():
    ok("Fabricated text on real reference detected", result[:80])
else:
    warn("Fabricated text on real reference not caught — LLM hallucination risk")


# ════════════════════════════════════════════════
# 6. GRACEFUL FAILURE CASES
# ════════════════════════════════════════════════
section("6. Graceful Failure Cases")

bad_verse_tests = [
    ("hezekiah", "3", "16"),   # book doesn't exist
    ("john",     "99", "1"),   # chapter doesn't exist
    ("john",     "3",  "99"),  # verse doesn't exist
]

for book, chap, verse in bad_verse_tests:
    result = lookup_verse(book, chap, verse)
    if result is None:
        ok(f"{book.title()} {chap}:{verse}", "correctly returned None")
    else:
        fail(f"{book.title()} {chap}:{verse}", f"should have returned None, got: {result[:60]}")


# ════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════
total = passed + failed + warned
print(f"\n{'═' * 50}")
print(f"{BOLD}  Test Results{RESET}")
print(f"{'═' * 50}")
print(f"  {GREEN}Passed : {passed}{RESET}")
print(f"  {YELLOW}Warned : {warned}{RESET}")
print(f"  {RED}Failed : {failed}{RESET}")
print(f"  Total  : {total}")
print(f"{'═' * 50}\n")

if failed == 0:
    print(f"{GREEN}{BOLD}  All tests passed!{RESET}\n")
else:
    print(f"{RED}{BOLD}  {failed} test(s) failed — review above.{RESET}\n")
    sys.exit(1)