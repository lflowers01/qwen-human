import tempfile
import threading
import time
from pathlib import Path

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from maya import Maya
from maya_store import Memory, Workspace
from maya_tui import run_terminal

with tempfile.TemporaryDirectory(prefix="maya-terminal-test-") as directory:
    parent = Path(directory)
    memory = Memory(parent / "memory.sqlite")

    def fake(_model, messages, **options):
        if "Your next private thought" in messages[-1]["content"]:
            time.sleep(0.18)
            return "A quiet thought.", 80
        return "I'm here, and I feel curious.", 90

    maya = Maya(memory, Workspace(parent / "room"), screen=False, thought_interval=.3, request=fake)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        def type_messages():
            time.sleep(0.7)
            pipe.send_text("How do you feel?\r")
            time.sleep(0.8)
            pipe.send_text("/help\r")
            pipe.send_text("/quit\r")

        thread = threading.Thread(target=type_messages, daemon=True)
        thread.start()
        run_terminal(maya)
    assert maya.thought_count >= 2
    assert memory.recent("user")[0]["text"] == "How do you feel?"
    assert memory.recent("reply")[0]["text"] == "I'm here, and I feel curious."
    assert not memory.recent("thought")
print("PASS full-screen terminal input, separate background thought, and temporary working memory.")
