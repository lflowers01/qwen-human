import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from maya import Maya
from maya_store import Memory, Workspace


with tempfile.TemporaryDirectory(prefix="maya-agency-check-") as directory:
    root = Path(directory)
    fixed = time.time()
    outputs, spoken, decisions = [], [], []
    def fake(_, messages, **opts):
        if opts.get("schema"):
            return json.dumps(decisions.pop(0)), 80
        return "I wonder how I could make that clearer.", 80
    mem=Memory(root/"chat.sqlite")
    room=Workspace(root/"room")
    m=Maya(mem, room, output=outputs.append, screen=False, request=fake, clock=lambda: fixed)
    m.voice.say=spoken.append
    m.consider_speaking("I don't want to ask them about that.")
    assert not spoken
    decisions.append({"message":"I'd like to ask if a note could capture the silence between two people."})
    m.consider_speaking("I'd like to ask if a note could capture the silence between two people.")
    assert spoken == ["Could a note capture the silence between two people?"]
    assert spoken == [mem.recent("spontaneous")[0]["text"]]
    assert outputs[0] == "Maya: " + spoken[0]
    m.consider_speaking("I want to ask the same thing.")
    assert len(spoken)==1
    previous = m.submit("I am stepping away.")
    mem.add("reply", "See you later.", previous)
    with mem.connect() as db:
        db.execute("UPDATE events SET at=? WHERE id=?", (datetime.fromtimestamp(fixed-1800, timezone.utc).isoformat(), previous))
    q="How long was I gone, and what did you think in the exact middle of the silence?"
    event={"id":m.submit(q),"text":q}
    assert "30 min 0 s" in m.grounding(event)
    assert "No thought sampled" in m.grounding(event)
    m.thought_samples.extend([(fixed-1300, "An earlier thought."),(fixed-901,"I could draw the idea.")])
    assert "I could draw the idea." in m.grounding(event)
    assert "1 s away" in m.grounding(event)
    mem.add("reply","Thirty minutes.",event["id"])
    for direct in ("what time is it", "How long has it been silent?"):
        m.reply({"id": m.submit(direct), "text": direct})
        answer = mem.recent("reply")[0]["text"]
        expected = (datetime.fromtimestamp(fixed).astimezone().strftime("%H:%M:%S")
                    if direct == "what time is it" else "since your previous message")
        assert expected in answer
    m.recent_thoughts.extend(("A hidden one.", "Another hidden one."))
    hidden = {"id": m.submit("What did the Latest thought pane say?"), "text": "What did the Latest thought pane say?"}
    assert "No thought has been displayed" in m.grounding(hidden)
    assert "Another hidden one" not in m.grounding(hidden)
    mem.add("reply", "Nothing was displayed.", hidden["id"])
    m.display_thought("A thought the user can actually see.")
    q="Why did your thought shift topics?"
    event={"id":m.submit(q),"text":q}
    assert "the user can actually see" in m.grounding(event)
    assert "Another hidden one" not in m.grounding(event)
    mem.add("reply","I am unsure.",event["id"])
    decisions.append({"action":"rest","name":"","message":"A quiet break."})
    m.project()
    assert 115 < m.rest_until-time.monotonic() <= 120
    m.remember_thought("I want to draft a short story about two maps.")
    assert "two maps" in m.recent_intention()
    room.write("hello.py","print('isolation exercised')")
    decisions.append({"action":"run","name":"hello.py","message":"Run the existing example."})
    m.project()
    assert "isolation exercised" in mem.recent("experience")[0]["text"]
    m.mood_changed_at = time.monotonic() - 61
    decisions.append({"action":"mood","name":"uneasy","message":"The script finished with an unexpected result."})
    m.project()
    assert m.mood == "uneasy"
    assert mem.recent("mood")[0]["text"] == "uneasy"
    decisions.append({"action":"mood","name":"pleased","message":"The last exchange made things better."})
    m.project()
    assert m.mood == "uneasy"
print("PASS speech and cooldown, displayed thoughts, live clock, gap telemetry, rest, thought continuity, isolated scripts, and mood persistence")
