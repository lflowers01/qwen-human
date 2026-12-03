from pathlib import Path
from holdout import CONTROLS, CONVERSATION, IDENTITY
from verify import TESTS

train = {
    line.split(" | ", 1)[0].strip().casefold()
    for filename in ("identity-examples.txt", "full-conversation-examples.txt")
    for line in Path(filename).read_text(encoding="utf-8-sig").splitlines()
}
assert all(prompt.casefold() not in train for _, prompt in IDENTITY + CONTROLS + CONVERSATION + TESTS)
print("Holdouts do not overlap verbatim with the training questions.")
