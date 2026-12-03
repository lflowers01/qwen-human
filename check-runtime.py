import argparse
import json
import tempfile
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw

from maya import Maya, is_room_request, local_chat
from maya_perception import activity, caption, foreground_frame
from maya_store import Memory, Workspace


def wait_for(get, seconds=25):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        check = get()
        if check:
            return check
        time.sleep(0.1)
    raise AssertionError("Expected event did not appear")


def smoke(parent):
    memory = Memory(parent / "unit.sqlite")
    workspace = Workspace(parent / "unit-files")
    workspace.write("draft.txt", "one")
    workspace.write("draft.txt", "two")
    assert workspace.read("draft.txt") == "two"
    for name in ("../escape.txt", "C:escape.txt", "NUL.txt", "dir/file.txt"):
        try:
            workspace.write(name, "bad")
        except ValueError:
            pass
        else:
            raise AssertionError(name)
    entered = threading.Event()
    release = threading.Event()

    def fake(_model, messages, **_):
        if "next private thought" in messages[-1]["content"]:
            entered.set()
            assert release.wait(10)
            return "An idle reflection.", 200
        return "I can answer your message.", 500

    maya = Maya(memory, workspace, screen=False, thought_interval=0.2, request=fake)
    maya.start()
    try:
        assert entered.wait(5) and maya.inference.is_set()
        user_id = maya.submit("Can you hear me?")
        assert memory.pending()["id"] == user_id
        release.set()
        wait_for(lambda: memory.recent("reply"))
        wait_for(lambda: maya.thought_count >= 2)
    finally:
        release.set()
        maya.stop()
    for i in range(8):
        user = memory.add("user", f"Topic {i}: " + "librarian journal " * 80)
        memory.add("reply", "The journal continues. " * 80, user)
    assert not memory.recent("thought"), "Working memory must not be written as a diary"
    assert is_room_request("make me files")
    assert is_room_request("Could you write a file named hello.txt?")
    assert not is_room_request("Why do files sometimes get lost?")
    maya.recent_thoughts.clear()
    maya.recent_thoughts.extend(("I could organize the books.", *("Friday's toast is warm.",) * 4))
    maya.thought_index = 1
    assert maya.previous_idea() == "I could organize the books."
    assert maya.similar_thought("Friday's toast is warm.")
    context_event = {"id": user + 4, "text": "Find my librarian journal and explain. " * 75}
    messages = maya.chat_context(context_event)
    assert maya.count(messages) + 240 + 100 <= 2048
    assert context_event["text"] == messages[-1]["content"]
    print("PASS sandbox bounds, background inference and queued input, long context budget")


def live(parent):
    where = parent / "restart.sqlite"
    workspace = Workspace(parent / "live-files")
    memory = Memory(where)
    first = Maya(memory, workspace, screen=False, thought_interval=1)
    first.start()
    try:
        wait_for(lambda: first.thought_count >= 2)
        wait_for(first.inference.is_set)
        first.submit("Please remember that my preferred project codename is Regal Juniper.")
        wait_for(lambda: memory.recent("reply"))
    finally:
        first.stop()
    for i in range(6):
        event = memory.add("user", f"Unrelated factual note {i}.")
        memory.add("reply", "Okay.", event)
    reopened = Memory(where)
    second = Maya(reopened, workspace, screen=False, thought_interval=30)
    question = "What did I say my preferred project codename was?"
    before = second.submit(question)
    assert "Regal Juniper" in str(reopened.recall(question, before, []))
    second.start()
    try:
        reply = wait_for(lambda: next((row for row in reopened.recent("reply", 1) if row["id"] > before), None))
        assert "regal juniper" in reply["text"].lower(), reply["text"]
        second.submit("Create fridge-check.txt containing 'A fridge moves heat out.'")
        artifact = wait_for(lambda: reopened.recent("artifact"))
        assert "heat" in workspace.read(artifact[0]["text"]).lower()
        generic = second.submit("make me files")
        created = wait_for(lambda: next((row for row in reopened.recent("artifact", 6) if row["id"] > generic), None))
        assert workspace.read(created["text"]).strip()
        assert reopened.recent("reply")
        assert second.context_tokens < 1800
        print("PASS live idle inference, memory after restart, and model-directed file creation")
    finally:
        second.stop()
    observed = Maya(Memory(parent / "discovery.sqlite"), workspace, screen=False, thought_interval=1)
    boundary = "You tried to look beyond the area you are in. Nothing beyond that boundary was accessible."
    original_request = observed.request

    def try_outside(model, messages, **options):
        if options.get("schema"):
            return json.dumps({"action": "look", "name": "..", "message": "Looking"}), 100
        return original_request(model, messages, **options)

    observed.request = try_outside
    reaction = observed.project("Have a look.")
    assert reaction.strip() and observed.memory.recent("experience")[0]["text"] == boundary
    assert Memory(observed.memory.path).recent("experience")[0]["text"] == boundary
    print("PASS denied outside lookup persisted; model-generated reaction:", reaction)
    frame = Image.new("RGB", (720, 440), "#f2f2f2")
    draw = ImageDraw.Draw(frame)
    draw.rectangle((55, 130, 260, 320), fill="#d52f37")
    draw.ellipse((435, 130, 630, 325), fill="#2355bc")
    text, _ = caption(frame, local_chat)
    assert any(word in text.lower() for word in ("red", "blue", "rectangle", "circle")), text
    print("PASS local image interpretation and Windows activity signal", bool(activity()))
    actual = foreground_frame()
    if actual is not None:
        actual_text, _ = caption(actual, local_chat)
        assert actual_text.strip()
        print("PASS live active-window frame and local caption")
    else:
        print("Live foreground capture had no suitable window")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="maya-verification-") as directory:
        parent = Path(directory)
        smoke(parent)
        if args.live:
            live(parent)




