import asyncio
import time
from ctypes import windll
from collections import deque

from prompt_toolkit import Application
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Frame, TextArea

HELP = (
    "Type normally to chat or ask Maya to work with a file.\n"
    '/make <request>       Ask Maya to make or edit a file\n'
    '/room                 Show the files in her room\n'
    '/read, /run, /delete  Follow with a filename\n'
    '/quiet                Toggle the thought display\n'
    '/screen               Toggle the read-only screen feed\n'
    '/voice                Toggle spoken unsolicited messages\n'
    '/status               Show model and context use\n'
    'Page Up / Page Down   Scroll the conversation\n'
    'Ctrl+Q or /quit       Close Maya'
)


def run_terminal(maya):
    windll.kernel32.SetConsoleTitleW("Maya | local Qwen")
    events = deque(maxlen=130)
    active_loop = None
    status = "Ready"
    transcript = TextArea(
        text="Say something to Maya, or ask her to make a file.",
        read_only=True, focusable=False, scrollbar=True, style="class:transcript",
    )
    thought = TextArea(
        text="Waiting for a thought…", height=Dimension(min=1, max=3),
        read_only=True, focusable=False, style="class:thought",
    )

    def show(widget, text):
        widget.buffer.set_document(Document(text, len(text)), bypass_readonly=True)

    def log(label, message):
        events.append(f"{label}\n{message}")
        show(transcript, "\n\n".join(events))

    def paint(message):
        nonlocal status
        if message.startswith("· "):
            if maya.show_thoughts:
                show(thought, message.removeprefix("· "))
        elif message == "Maya is resting":
            status = "Ready"
        elif message.startswith("Maya: "):
            status = "Ready"
            log("Maya", message.removeprefix("Maya: "))
        elif message.startswith("Maya made "):
            log("Room", message.removeprefix("Maya made ") + " was saved.")
        else:
            status = "Check activity"
            log("Activity", message)
        app.invalidate()

    def output(message):
        if active_loop and not active_loop.is_closed():
            active_loop.call_soon_threadsafe(paint, message)

    def accept(buffer):
        nonlocal status
        message = buffer.text.strip()
        if not message:
            return False
        command, _, argument = message.partition(" ")
        try:
            if command == "/quit":
                app.exit()
            elif command == "/help":
                log("Commands", HELP)
            elif command in ("/room", "/files"):
                names = maya.workspace.names()
                log("Room", "\n".join(names) if names else "There are no files here yet.")
            elif command == "/read":
                log(argument, maya.workspace.read(argument))
            elif command == "/screen":
                if maya.screen.is_set():
                    maya.screen.clear()
                else:
                    maya.screen.set()
            elif command == "/quiet":
                maya.show_thoughts = not maya.show_thoughts
                show(thought, "Waiting for a thought…" if maya.show_thoughts else "Thought display is hidden.")
            elif command == "/voice":
                maya.voice.enabled = not maya.voice.enabled
                log("Voice", "On" if maya.voice.enabled else "Off")
            elif command == "/status":
                log("Status", f"Local Qwen3 4B · {maya.context_tokens:,} / 2,048 prompt tokens last used")
            elif command in ("/make", "/run", "/delete"):
                maya.submit(argument, "request" if command == "/make" else command[1:])
                log("You", message)
                status = "Working in the room"
            elif message.startswith("/"):
                log("Commands", "Use /help to see the available commands.")
            else:
                maya.submit(message)
                log("You", message)
                status = "Maya is responding"
        except (OSError, ValueError) as error:
            log("Activity", str(error))
        return False

    composer = TextArea(
        height=1, prompt=[("class:prompt", "You  ›  ")], multiline=False,
        accept_handler=accept, style="class:composer",
    )
    keys = KeyBindings()

    @keys.add("c-q")
    def close(event):
        event.app.exit()

    @keys.add("f1")
    def help_key(event):
        log("Commands", HELP)

    @keys.add("pageup")
    def page_up(event):
        transcript.buffer.cursor_up(10)

    @keys.add("pagedown")
    def page_down(event):
        transcript.buffer.cursor_down(10)

    def top():
        sense = "Screen on" if maya.screen.is_set() else "Screen off"
        voice = "Voice on" if maya.voice.enabled else "Voice off"
        status_label = status
        if time.monotonic() < maya.rest_until:
            status_label = "Resting"
        elif status == "Ready" and maya.inference.is_set():
            status_label = "Thinking"
        clock = time.strftime("%H:%M:%S", time.localtime(maya.clock()))
        return [("class:name", " Maya "), ("class:status", f"  {status_label}  ·  {clock}  ·  {sense}  ·  {voice} ")]

    contents = HSplit([
        Window(FormattedTextControl(top), height=1, style="class:header"),
        Frame(transcript, "Conversation"),
        Frame(thought, "Latest thought"),
        Frame(composer, "Message"),
        Window(FormattedTextControl([("class:hint", "  Enter Send   F1 Commands   PgUp Scroll   Ctrl+Q Exit")]), height=1),
    ])
    app = Application(
        layout=Layout(contents, focused_element=composer), key_bindings=keys,
        full_screen=True, mouse_support=False, refresh_interval=0.5,
        style=Style.from_dict({
            "header": "bg:#20353a", "name": "bg:#a8dec5 #132525 bold",
            "status": "#d4e5dd", "transcript": "#e5e9e7", "thought": "#bdd4c7",
            "composer": "#f2f5f2", "prompt": "#a8dec5 bold", "hint": "#b5cac0", 
            "frame.border": "#758d82", "frame.label": "#c8dcd3 bold",
        }),
    )

    def start():
        nonlocal active_loop
        active_loop = asyncio.get_running_loop()
        maya.output = output
        maya.start()

    try:
        app.run(pre_run=start)
    finally:
        maya.stop()
