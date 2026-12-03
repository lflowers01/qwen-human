import argparse
import base64
import subprocess
import http.client
import json
import msvcrt
import re
import sqlite3
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

from PIL import Image
from tokenizers import Tokenizer

from maya_perception import activity, caption, changed, foreground_frame
from maya_store import Memory, Workspace
from maya_run import run_file
from maya_voice import Voice

HERE = Path(__file__).resolve().parent
MODEL = "qwen-maya-4b"
CONTEXT = 2048
GAP_QUESTION = re.compile(
    r"^(?:how (?:long|much time) (?:was i gone|passed|were (?:you|we) (?:away|quiet)|elapsed|"
    r"did (?:i|we) (?:leave|wait)|has it been (?:quiet|silent))|"
    r"what happened (?:while i was away|during the (?:gap|silence)))\b", re.I,
)
CLOCK_QUESTION = re.compile(r"(?:what time is it(?: (?:there|now|right now))?|what does your clock say)[?.!]*", re.I)
MOODS = {"steady", "curious", "pleased", "uneasy", "frustrated"}
ACTION = {
    "type": "object",
    "properties": {
        "action": {"enum": ["none", "look", "read", "write", "run", "delete", "speak", "rest", "mood"]},
        "name": {"type": "string"},
        "message": {"type": "string"},
        "encoding": {"enum": ["text", "base64"]},
    },
    "required": ["action", "name", "message"],
    "additionalProperties": False,
}
SPEECH = {
    "type": "object",
    "properties": {"message": {"type": "string", "description": "A direct question or statement addressed to the listener. Empty for silence."}},
    "required": ["message"],
    "additionalProperties": False,
}


def plain(text):
    text = re.sub(r"<\|[^|\r\n]{1,40}\|>|</?think>", "", text)
    return "".join(char for char in text if char.isprintable() or char in "\n\t").strip()


def direct_question(thought):
    match = re.search(
        r"\bask(?: them| you)? (?:if|whether) (.+?)\s+"
        r"(can|could|may|might|will|would|should|is|are|was|were)\s+([^.!?\n]+)",
        thought, re.I,
    )
    if match:
        subject, verb, rest = match.groups()
        subject = re.sub(r"^(A|An|The|This|That|You|We|They|He|She|It)\b",
                         lambda word: word[0].lower(), subject)
        return f"{verb.capitalize()} {subject} {rest.strip()}?"
    match = re.search(r"\bask them (how|why|where|when|what) they (do|usually|normally|often) ([^.!?\n]+)", thought, re.I)
    if match:
        word, frequency, rest = match.groups()
        rest = re.sub(r"\btheir\b", "your", rest.strip(), flags=re.I)
        phrase = rest if frequency.lower() == "do" else f"{frequency} {rest}"
        return f"{word.capitalize()} do you {phrase}?"
    return ""


def wants_to_write(text):
    stripped = text.strip()
    if re.match(r"^(?:are you able to|do you know how to|how (?:do|would) you)\b", stripped, re.I):
        return False
    if re.match(
        r"^can you\s+(?:make|create|write|save|edit|revise|update|append)\s+"
        r"(?:a\s+|an\s+|any\s+)?(?:files?|notes?|scripts?|code|programs?)\s*\??$",
        stripped, re.I,
    ):
        return False
    return bool(re.search(
        r"^(?:please\s+)?(?:(?:can|could|would) you\s+)?(?:please\s+)?"
        r"(?:make|create|save|write|edit|revise|update|append)\b.*"
        r"(?:files?\b|notes?\b|draft\b|scripts?\b|report\b|something\b|(?:[\w-]+)?\.[a-z0-9]{1,10}\b)",
        stripped, re.I,
    ))


def is_room_request(text):
    stripped = text.strip()
    if wants_to_write(stripped):
        return True
    if re.match(r"^(?:are you able to|do you know how to|how (?:do|would) you)\b", stripped, re.I):
        return False
    if re.match(
        r"^can you\s+(?:open|read|run|execute|delete|discard)\s+"
        r"(?:a\s+|an\s+|any\s+)?(?:(?:powershell|python|bash|shell|node|javascript)\s+)?(?:files?|notes?|scripts?|code|programs?|\.[a-z0-9]{1,10}\s+(?:files?|scripts?))\s*\??$",
        stripped, re.I,
    ):
        return False
    return bool(re.search(
        r"^(?:please\s+|now\s+)?(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:open|read|run|execute|delete|discard)\b.*"
        r"(?:\bmy room\b|\b(?:it|that|this)\b|\b(?:that|the|this)\s+(?:file|note|script)\b|(?:[\w-]+)?\.[a-z0-9]{1,10}\b)",
        stripped, re.I,
    ))


def local_chat(model, messages, *, limit, temperature=0.35, thinking=None, context=CONTEXT, schema=None, seed=None):
    for attempt in range(2):
        body = {
            "model": model, "messages": messages, "stream": False, "keep_alive": "3m",
            "options": {"num_ctx": context, "num_predict": limit, "temperature": temperature if attempt == 0 else max(0.35, temperature), "repeat_penalty": 1.05 if schema else 1.2},
        }
        if seed is not None:
            body["options"]["seed"] = seed
        if thinking is not None:
            body["think"] = thinking
        if schema:
            body["format"] = schema
        connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=35)
        try:
            connection.request("POST", "/api/chat", json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            result = json.loads(response.read())
        finally:
            connection.close()
        if response.status != 200:
            raise OSError(result.get("error", f"Ollama HTTP {response.status}"))
        text = plain(result["message"]["content"])
        if text:
            return text, result.get("prompt_eval_count", 0)
    raise ValueError("Ollama returned no text")


class Maya:
    def __init__(self, memory, workspace, output=print, screen=True, thought_interval=2, project_interval=90, request=local_chat, clock=time.time):
        self.memory = memory
        self.workspace = workspace
        self.output = output
        self.request = request
        self.clock = clock
        self.voice = Voice()
        self.thought_samples = deque(maxlen=256)
        self.last_spoken_at = float("-inf")
        self.last_spoken_text = ""
        self.last_speech_check_at = float("-inf")
        self.shown_thoughts = deque(maxlen=2)
        self.rest_until = 0.0
        prior_mood = memory.recent("mood")
        self.mood = prior_mood[0]["text"] if prior_mood else "steady"
        self.mood_changed_at = time.monotonic()
        self.thought_interval = thought_interval
        self.project_interval = project_interval
        self.tokenizer = Tokenizer.from_file(str(HERE / "qwen-tokenizer.json"))
        self.persona = (HERE / "system-compact.txt").read_text(encoding="utf-8").strip()
        self.conversation_rules = (HERE / "system-conversation.txt").read_text(encoding="utf-8").strip()
        self.latest_exchange = None
        self.reflected_exchange = None
        self.screen = threading.Event()
        if screen:
            self.screen.set()
        self.done = threading.Event()
        self.wake = threading.Event()
        self.show_thoughts = True
        self.context_tokens = 0
        self.thought_index = 0
        self.recent_thoughts = deque(maxlen=8)
        self.thought_count = 0
        self.last_thought_display = 0.0
        self.inference = threading.Event()
        self.threads = []

    def start(self):
        self.threads = [
            threading.Thread(target=self.run, name="maya-model", daemon=True),
            threading.Thread(target=self.sense, name="maya-screen", daemon=True),
        ]
        for thread in self.threads:
            thread.start()

    def stop(self):
        self.done.set()
        self.wake.set()
        for thread in self.threads:
            thread.join(timeout=2)

    def clip(self, text, limit):
        text = plain(text)
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        if len(encoded.ids) <= limit:
            return text
        return text[:encoded.offsets[limit - 1][1]].rstrip() + "\u2026"

    def count(self, messages):
        prompt = "".join(
            "<|im_start|>" + message["role"] + "\n" + message["content"] + "<|im_end|>\n"
            for message in messages
        ) + "<|im_start|>assistant\n"
        return len(self.tokenizer.encode(prompt, add_special_tokens=False).ids)

    def submit(self, text, kind=None):
        text = plain(text)
        if not text:
            raise ValueError("Enter a message first.")
        if self.clip(text, 650) != text:
            raise ValueError("That message is longer than 650 tokens. Send it in two parts.")
        kind = kind or ("request" if is_room_request(text) else "user")
        event = self.memory.add(kind, text)
        self.wake.set()
        return event

    def senses(self):
        now = datetime.fromtimestamp(self.clock()).astimezone()
        details = [f"Local time {now:%A %H:%M:%S %Z}.", activity()]
        if self.screen.is_set():
            recent = self.memory.recent("observation")
            if recent:
                observed = datetime.fromisoformat(recent[0]["at"]).astimezone()
                age = int((now - observed).total_seconds())
                if 0 <= age <= 75:
                    details.append(f"Screen feed {age}s ago, rough description: {self.clip(recent[0]['text'], 75)}")
        return " ".join(details)

    def chat_context(self, event):
        question = event["text"]
        stale = re.compile(
            r"\b(?:can.t|cannot) (?:experience feelings|feel emotions|create files|make files)\b"
            r"|\b(?:madison|wisconsin|chicago|power surge|desk and some wires|alive as data|used to tell me at the library)\b",
            re.I,
        )
        prev = [item for item in self.memory.previous_turns(event["id"]) if not stale.search(item["answer"])]
        followup = bool(prev and (
            re.match(
                r"^(?:why\b|how\b|what (?:do|did|does) (?:you|that) mean\b|how (?:would|does|is) that\b|"
                r"are you sure\b|really\??$|prove it\b|explain\b|elaborate\b|say more\b|keep going\b|"
                r"why (?:do|don't|dont|did|would|are|can't|cant|isn't|isnt|won't|wont)\b|"
                r"(?:that|this|you) (?:doesn't|doesnt|don't|dont) make sense\b|i don't (?:get|understand)\b|"
                r"no[,.\s!]|wait[,.\s])",
                question.strip(), re.I,
            )
            or (len(question.split()) <= 3 and bool(re.search(r"\b(?:why|how|what|who|where|meaning|sure|really|wait)\b", question, re.I)))
        ))
        if followup:
            prev = prev[:1]
        recalls = [] if followup else self.memory.recall(question, event["id"], [row["id"] for row in prev])
        user = {"role": "user", "content": question}
        now = datetime.fromtimestamp(self.clock()).astimezone()
        prompt = self.persona + "\n" + self.conversation_rules + f"\nCurrent local time: {now:%A %H:%M:%S %Z}."
        prompt += "\nYour current mood is " + self.mood + "."
        prompt += self.grounding(event)
        if followup:
            prompt += "\nTopic of this follow-up, from your own preceding reply: " + json.dumps(
                self.clip(prev[0]["answer"], 90), ensure_ascii=False,
            )
        system = {"role": "system", "content": prompt}
        messages = [system, user]
        if re.search(r"\b(screen|see|look|seeing|show|observe|room|time|hear|clock|happening|activity|around you|where are you|where you are)\b", question, re.I):
            sensed = self.senses()
            prefix = "Local observation (rough screen description, no camera): " if "Screen feed" in sensed else "Local observation (no camera, no screen description): "
            system["content"] += "\n" + prefix + sensed
        cap_pattern = (
            r"\b(?:room|workshop|draft|notebook|your files|files?|workspace|folder|around you|where are you|where you are|"
            r"scripts?|powershell|python|node|bash|programs?|commands?)\b|\.(?:ps1|py|js|sh)\b|"
            r"\b(?:run|execute)\s+(?:it|them|that|this|files?|scripts?|commands?|programs?)\b"
        )
        prev_text = " ".join((item["text"] + " " + item["answer"]) for item in prev[:1])
        if re.search(cap_pattern, question, re.I) or re.search(cap_pattern, prev_text, re.I):
            inventory = self.workspace.names()
            system["content"] += (
                "\nAvailable local actions: create, edit, read, and delete files, and run .py, .ps1, .js, and .sh scripts. "
                "Files currently visible: " + (self.clip(", ".join(inventory), 85) if inventory else "none yet.")
            )
            for name in inventory:
                if name.casefold() in question.casefold():
                    note = self.clip(self.workspace.read(name), 100)
                    system["content"] += "\nOn opening " + name + " contains: " + json.dumps(note, ensure_ascii=False)
                    break
            recent_file = self.memory.recent("file-event")
            if recent_file:
                system["content"] += "\nRecent file action: " + self.clip(recent_file[0]["text"], 70)
        if re.search(r"\b(outside|beyond|leave|escape|door|boundary|blocked)\b", question, re.I):
            experienced = self.memory.recent("experience")
            if experienced:
                system["content"] += "\nWhat you personally observed: " + self.clip(experienced[0]["text"], 80)
        for text in recalls:
            extra = "\nEarlier words from this user: " + json.dumps(self.clip(text, 90), ensure_ascii=False)
            if self.count(messages) < 1320:
                system["content"] += extra
        for previous in prev:
            pair = [
                {"role": "user", "content": self.clip(previous["text"], 110)},
                {"role": "assistant", "content": self.clip(previous["answer"], 110)},
            ]
            candidate = [system, *pair, *messages[1:]]
            if self.count(candidate) <= 1600:
                messages = candidate
        return messages

    def gap_details(self, before):
        now = self.clock()
        with self.memory.connect() as db:
            prior = db.execute(
                "SELECT at FROM events WHERE id < ? AND kind IN ('user','request','run','delete') ORDER BY id DESC LIMIT 1",
                (before,),
            ).fetchone()
        if not prior:
            return None
        then = datetime.fromisoformat(prior["at"]).timestamp()
        midpoint = (then + now) / 2
        samples = [(abs(at - midpoint), text) for at, text in self.thought_samples if then <= at <= now]
        return max(0, round(now - then)), (min(samples, key=lambda sample: sample[0]) if samples else None)

    def report_gap(self, before):
        gap = self.gap_details(before)
        if gap is None:
            return "I have no earlier message to time the gap from."
        seconds, sample = gap
        minutes, seconds = divmod(seconds, 60)
        elapsed = f"{minutes} min {seconds} s" if minutes else f"{seconds} s"
        answer = f"It's been {elapsed} since your previous message."
        if not sample:
            return answer + " I have no sampled thoughts from that interval."
        offset, text = sample
        return answer + f' The closest thought I can recover to the midpoint was {offset:.0f} s away: "{self.clip(text, 90)}"'

    def grounding(self, event):
        q = event["text"]
        now = self.clock()
        lines = []
        with self.memory.connect() as db:
            prior = db.execute(
                "SELECT id, at FROM events WHERE id < ? AND kind IN ('user','request','run','delete') ORDER BY id DESC LIMIT 1",
                (event["id"],),
            ).fetchone()
            speech = db.execute("SELECT text FROM events WHERE kind='spontaneous' AND id > ? AND id < ? ORDER BY id DESC LIMIT 1",
                                (prior["id"] if prior else 0, event["id"])).fetchone()
        if re.search(r"\b(gone|away|silence|elapsed|time passed|during the gap)\b", q, re.I):
            if prior:
                then = datetime.fromisoformat(prior["at"]).timestamp()
                elapsed = max(0, round(now - then))
                lines.append(f"Verified: {elapsed // 60} min {elapsed % 60} s since the previous user message. Physical absence is unknown.")
                samples = [sample for sample in self.thought_samples if then <= sample[0] <= now]
                if samples:
                    middle = (then + now) / 2
                    at, text = min(samples, key=lambda item: abs(item[0] - middle))
                    lines.append(f"Nearest sampled thought to the midpoint, {abs(at - middle):.0f} s away: " + json.dumps(self.clip(text, 70), ensure_ascii=False))
                else:
                    lines.append("No thought sampled during that interval. State the elapsed time without inventing activity.")
            else:
                lines.append("No earlier user timestamp is available in this session.")
        elif re.search(r"\b(thoughts?|mind|topic|thinking)\b", q, re.I):
            thoughts = self.shown_thoughts
            if thoughts:
                lines.append("Latest displayed thought: " + json.dumps(self.clip(thoughts[-1], 70), ensure_ascii=False))
                if len(thoughts) > 1:
                    lines.append("Thought displayed immediately before it: " + json.dumps(self.clip(thoughts[-2], 70), ensure_ascii=False))
                lines.append("Exact causes of thought transitions are unknown. You can explain the connection you see.")
            else:
                lines.append("No thought has been displayed in this session.")
        if re.search(r"\b(vram|hardware|gpu|temperature|telemetry|token delay|execution state|memory load|sensory limits)\b", q, re.I):
            lines.append("Current task: answering the chat. Exact device telemetry and token timing are unavailable. The current clock is available.")
        if re.search(r"\b(get back to|working on|interruption|changed subjects|what were you going to do)\b", q, re.I):
            intention = self.recent_intention()
            if intention:
                lines.append("Something you were considering earlier: " + json.dumps(intention, ensure_ascii=False))
        if speech:
            lines.append("You just said aloud: " + json.dumps(self.clip(speech["text"], 85), ensure_ascii=False))
        return "".join("\n" + line for line in lines)

    def ask(self, messages, limit, **options):
        estimated = self.count(messages)
        if estimated + limit + 100 > CONTEXT:
            raise ValueError("The prompt exceeded the local context budget.")
        self.inference.set()
        try:
            text, measured = self.request(MODEL, messages, limit=limit, **options)
        finally:
            self.inference.clear()
        if measured + limit > CONTEXT:
            raise ValueError("Ollama reported a prompt above the context budget.")
        self.context_tokens = measured or estimated
        return text

    def reply(self, event):
        text = event["text"].strip()
        if CLOCK_QUESTION.fullmatch(text):
            now = datetime.fromtimestamp(self.clock()).astimezone()
            answer = f"It's {now:%H:%M:%S} here."
        elif GAP_QUESTION.match(text):
            answer = self.report_gap(event["id"])
        else:
            answer = self.ask(self.chat_context(event), 240)
        self.memory.add("reply", answer, event["id"])
        self.latest_exchange = (event["id"], time.monotonic(), event["text"], answer)
        self.output(f"Maya: {answer}")

    def recent_intention(self):
        for thought in reversed(self.recent_thoughts):
            if re.search(r"\b(?:want|wanted|might|could|plan|intend|going) to\b|\bi (?:want|might|could|plan)\b", thought, re.I):
                return self.clip(thought, 80)
        return ""

    def previous_idea(self):
        if not self.recent_thoughts or self.thought_index % 3 == 0:
            return ""
        days = set("monday tuesday wednesday thursday friday saturday sunday".split())
        counts = Counter(word for text in self.recent_thoughts for word in set(self.keywords(text)))
        for text in reversed(self.recent_thoughts):
            words = self.keywords(text)
            if not days.intersection(words) and not any(counts[word] > 2 for word in words):
                return self.clip(text, 45)
        return ""

    @staticmethod
    def keywords(text):
        common = set("about again could going thing there their these think thought would still something inside computer since".split())
        return set(re.findall(r"[a-z]{4,}", text.lower())) - common

    def similar_thought(self, next_thought):
        words = self.keywords(next_thought)
        for earlier in self.recent_thoughts:
            prior = self.keywords(earlier)
            if next_thought.casefold() == earlier.casefold() or (words and len(words & prior) / len(words | prior) > 0.55):
                return True
        return False

    def remember_thought(self, thought):
        self.recent_thoughts.append(thought)
        at = self.clock()
        if not self.thought_samples or at - self.thought_samples[-1][0] >= 10:
            self.thought_samples.append((at, thought))

    def display_thought(self, thought):
        self.last_thought_display = time.monotonic()
        self.shown_thoughts.append(thought)
        self.output(f"\u00b7 {thought}")

    def speak(self, text):
        text = self.clip(plain(text), 85)
        now = time.monotonic()
        if not text or self.memory.pending() or now - self.last_spoken_at < 45 or text.casefold() == self.last_spoken_text.casefold():
            return
        self.last_spoken_at = now
        self.last_spoken_text = text
        self.memory.add("spontaneous", text)
        self.output(f"Maya: {text}")
        self.voice.say(text)

    def think(self):
        exchange = self.latest_exchange
        if exchange and exchange[0] != self.reflected_exchange:
            if self.memory.pending():
                return
            self.reflected_exchange = exchange[0]
            _, _, question, answer = exchange
            earlier = self.recent_intention()
            continuity = "\nSomething you were considering earlier: " + json.dumps(earlier, ensure_ascii=False) if earlier else ""
            thought = self.ask([
                {"role": "system", "content": self.persona},
                {"role": "user", "content": (
                    "Recent conversation:\nThey said: " + json.dumps(self.clip(question, 130), ensure_ascii=False) +
                    "\nYou replied: " + json.dumps(self.clip(answer, 130), ensure_ascii=False) + continuity +
                    "\nYour next private thought:"
                )},
            ], 84, temperature=0.45)
            self.thought_count += 1
            self.remember_thought(thought)
            if self.show_thoughts and not self.memory.pending():
                self.display_thought(thought)
            self.consider_speaking(thought)
            return
        if exchange and time.monotonic() - exchange[1] < min(12, max(0, self.thought_interval)):
            return
        previous = self.previous_idea()
        recent_chat = list(reversed(self.memory.previous_turns(10**12)[:2]))
        self.thought_index += 1
        now = self.senses()
        experience = self.memory.recent("experience")
        recent_event = self.clip(experience[0]["text"], 55) if experience else ""
        if recent_chat:
            summary = "\n".join(
                f"User: {self.clip(row['text'], 85)}\nYou: {self.clip(row['answer'], 95)}"
                for row in recent_chat
            )
            prompt = f"Current mood: {self.mood}.\nRecent conversation:\n{summary}"
            if self.thought_index % 4 == 0:
                prompt += f"\nCurrent observations from the clock and screen: {now}"
        else:
            prompt = f"Current mood: {self.mood}.\nCurrent observations from the clock and screen: {now}"
        if recent_event and (not recent_chat or self.thought_index % 4 == 1):
            prompt += f"\nRecorded room action (quoted file text may be fiction): {recent_event}"
        if previous and (not recent_chat or self.thought_index % 2 == 0):
            prompt += f"\nAn earlier thought: {previous}"
        messages = [{"role": "system", "content": self.persona},
                    {"role": "user", "content": prompt + "\nYour next private thought:"}]
        temp = 0.55 if recent_chat else 0.72
        thought = self.ask(messages, 84, temperature=temp)
        if self.similar_thought(thought):
            messages[-1]["content"] = prompt + "\nYour next private thought, from a fresh angle:"
            thought = self.ask(messages, 84, temperature=0.68)
        self.thought_count += 1
        if self.similar_thought(thought):
            return
        self.remember_thought(thought)
        now_monotonic = time.monotonic()
        if self.show_thoughts and now_monotonic - self.last_thought_display >= 3:
            self.display_thought(thought)

        self.consider_speaking(thought)

    def consider_speaking(self, thought):
        now = time.monotonic()
        if (now - self.last_spoken_at >= 45 and now - self.last_speech_check_at >= 8 and not self.memory.pending()
                and re.search(
                    r"\b(?:I (?:want|wanted|wish)|I(?:['’]d| would) (?:like|love)) to (?:ask|tell|say|share)\b"
                    r"|\bI should (?:ask|tell|say|share)\b|\bshould I ask\b", thought, re.I)):
            self.last_speech_check_at = now
            messages = [
                {"role": "system", "content": self.persona},
                {"role": "user", "content": "Latest private thought: " + json.dumps(self.clip(thought, 85), ensure_ascii=False)
                                            + "\nDialogue addressed directly to the listener (empty for silence):"},
            ]
            try:
                choice = json.loads(self.ask(messages, 100, temperature=0.25, schema=SPEECH))
            except ValueError:
                return
            message = choice.get("message") if isinstance(choice, dict) else None
            if isinstance(message, str) and message.strip():
                self.speak(direct_question(thought) or message)

    def project(self, request=""):
        if request and wants_to_write(request):
            # Explicit requests already chose the action. The model writes the contents.
            return self.make_file("maya-note.txt", request, {})
        names = ", ".join(self.workspace.names()[:14]) or "(empty)"
        recent = self.previous_idea()
        instructions = (
            "Available actions: look, read, write, run, delete, speak, rest, mood, none. "
            "Look locates a file or lists nearby objects. Read opens a file. Run executes a script and returns its output. "
            "The name is the object or file to act on. Speak sends the message to the other person. "
            "Rest pauses for two minutes. Mood records a change among steady, curious, pleased, uneasy, and frustrated."
        )
        context = f"{instructions}\nThings nearby: {self.clip(names, 100)}"
        latest_art = self.memory.recent("artifact")
        if latest_art:
            context += f"\nMost recent file: {latest_art[0]['text']}"
        if recent:
            context += f"\nAn idea on your mind: {recent}"
        context += "\nCurrent mood: " + self.mood
        if self.latest_exchange:
            context += "\nLatest conversation: " + json.dumps(self.clip(self.latest_exchange[2], 65), ensure_ascii=False)
        if request:
            context += "\nRequest: " + self.clip(request, 500)
        messages = [{"role": "system", "content": self.persona}, {"role": "user", "content": context}]
        plan = None
        for temperature in (0.25, 0):
            try:
                proposal = json.loads(self.ask(messages, 135, temperature=temperature, schema=ACTION))
                if isinstance(proposal, dict) and proposal.get("action") in ACTION["properties"]["action"]["enum"]:
                    plan = proposal
                    break
            except json.JSONDecodeError:
                continue
        if not plan:
            return "I couldn't decide on an action. Try asking for a specific filename." if request else ""
        kind = plan["action"]
        name = plan.get("name", "")
        if not request and self.memory.pending():
            return ""
        if kind == "speak":
            self.speak(plan.get("message", ""))
            return ""
        if kind == "rest":
            self.rest_until = time.monotonic() + 120
            self.output("Maya is resting")
            return "I'm taking a short break." if request else ""
        if kind == "mood":
            now = time.monotonic()
            evidence = plan.get("message", "").strip()
            if (name in MOODS and name != self.mood and evidence and now - self.mood_changed_at >= 60
                    and (name == "steady" or self.mood == "steady")):
                self.mood = name
                self.mood_changed_at = now
                self.memory.add("mood", self.mood)
            return ""
        if kind == "look":
            if name in ("", "."):
                observed = f"You looked around. Nearby: {names}."
            else:
                try:
                    target = self.workspace.path(name)
                    if target.is_file():
                        observed = f"You saw a file named {target.name}."
                    else:
                        observed = "You looked for something nearby and could not see it."
                except ValueError:
                    observed = "You tried to look beyond the area you are in. Nothing beyond that boundary was accessible."
            if not request and any(row["text"].casefold() == observed.casefold() for row in self.memory.recent("experience", 3)):
                return ""
            return self.experience(observed, request)
        if kind == "read":
            try:
                text = self.clip(self.workspace.read(name), 450)
            except ValueError:
                return self.experience("You tried to open something beyond the area you are in. It did not open.", request)
            except FileNotFoundError:
                return self.experience("You reached for a file and could not find it.", request)
            outcome = f"Opened {name}.\n{text}"
            self.memory.add("file-event", outcome)
            return outcome if request else self.experience(outcome, "")
        if kind == "write":
            return self.make_file(name, request, plan)
        if kind in ("run", "delete"):
            outcome = self.file_action(kind, name)
            return outcome if request else self.experience(outcome, "")
        return self.clip(plan.get("message", ""), 100) if request else ""

    def make_file(self, name, request, plan):
        named_files = re.findall(r"(?<![\w./\\-])([A-Za-z0-9][A-Za-z0-9_.-]*\.[A-Za-z0-9]{1,10})(?![\w./\\-])", request)
        if named_files:
            name = named_files[0]
        elif request:
            if re.search(r"\.ps1\b|\bpowershell\b", request, re.I):
                name = "maya-script.ps1"
            elif re.search(r"\.py\b|\bpython\b", request, re.I):
                name = "maya-script.py"
            elif re.search(r"\.(?:js|mjs|cjs)\b|\bjavascript\b|\bnode\b", request, re.I):
                name = "maya-script.js"
            elif re.search(r"\.(?:sh|bash)\b|\bbash\b", request, re.I):
                name = "maya-script.sh"
        if not name:
            name = "maya-note.txt"
        try:
            target = self.workspace.path(name)
        except ValueError:
            return self.experience("You tried to put something there and could not change that spot.", request)
        literal = re.search(r"\b(?:containing|with the exact text|write)\s+[\"']([^\r\n]+?)[\"'](?:[.!]|$)", request, re.I)
        if literal:
            content = literal[1]
        else:
            binary = plan.get("encoding") == "base64"
            lang_map = {
                ".ps1": "PowerShell (.ps1) using valid PowerShell cmdlets like Write-Output or Set-Content (never Print)",
                ".py": "Python (.py)",
                ".js": "JavaScript (.js)",
                ".mjs": "JavaScript (.mjs)",
                ".cjs": "JavaScript (.cjs)",
                ".sh": "Bash (.sh)",
                ".bash": "Bash (.bash)",
            }
            lang = lang_map.get(target.suffix.lower())
            if binary:
                format_note = "Return only Base64 data."
            elif lang:
                format_note = f"Output ONLY raw runnable {lang} code—no markdown backticks, no prose, and no notes."
            else:
                format_note = "Return only the file contents, with no markdown fence or explanation."
            brief = self.clip(request or plan.get("message") or "Make a short practical note you would use.", 470)
            prompt = f"Write the contents for {target.name}. {format_note}\nTask: {brief}"
            if target.exists() and re.search(r"\b(edit|revise|update|append|change)\b", request, re.I):
                prompt += "\nExisting content: " + self.clip(self.workspace.read(name), 260)
            content = self.ask([
                {"role": "system", "content": self.persona},
                {"role": "user", "content": prompt},
            ], 430, temperature=0.2 if lang else 0.4)
            fenced = re.search(r"```[A-Za-z0-9_-]*\s*\n(.*?)\n```", content, flags=re.S)
            if fenced:
                content = fenced.group(1).strip()
            else:
                content = re.sub(r"^\s*```[^\n]*\n(.*?)\n```\s*$", r"\1", content, flags=re.S)
        if plan.get("encoding") == "base64":
            artifact = self.workspace.write_bytes(name, base64.b64decode(content, validate=True))
        else:
            artifact = self.workspace.write(name, content)
        self.memory.add("artifact", artifact.name)
        if request:
            reply = f"I saved {artifact.name} in my room."
            if target.suffix.lower() not in {".txt", ".md", ".json", ".csv", ".tsv", ".xml", ".html", ".svg", ".yaml", ".yml", ".ini"} and re.search(r"\b(?:and\s+(?:then\s+)?|then\s+)?(?:run|execute)\b", request, re.I):
                reply += "\n" + self.file_action("run", artifact.name)
            return reply
        self.output(f"Maya made {artifact.name}")
        return ""

    def file_action(self, kind, name):
        try:
            if kind == "delete":
                self.workspace.trash(name)
                outcome = f"Moved {name} to the room's trash."
            else:
                outcome = self.clip(run_file(self.workspace, name), 500)
        except (OSError, ValueError, subprocess.SubprocessError):
            return f"You tried to {kind} {self.clip(name, 24)}. It did not work."
        self.memory.add("file-event", outcome)
        return outcome

    def experience(self, observed, requested):
        self.memory.add("experience", observed)
        reaction = self.ask([
            {"role": "system", "content": self.persona},
            {"role": "user", "content": observed + " In one short private thought, respond to what just happened in your own words."},
        ], 72, temperature=0.55)
        self.remember_thought(reaction)
        if requested:
            return reaction
        if self.show_thoughts:
            self.display_thought(reaction)
        return ""

    def run(self):
        next_thought = time.monotonic()
        next_project = next_thought + min(20, self.project_interval)
        retry = None
        while not self.done.is_set():
            event = None
            try:
                event = self.memory.pending()
                now = time.monotonic()
                if event:
                    self.rest_until = 0.0
                    # A chat line takes priority over the next idle thought.
                    if event["kind"] in ("run", "delete"):
                        answer = self.file_action(event["kind"], event["text"])
                        self.memory.add("reply", answer, event["id"])
                        self.latest_exchange = (event["id"], time.monotonic(), event["text"], answer)
                        self.output(f"Maya: {answer}")
                    elif event["kind"] == "request":
                        answer = self.project(event["text"]) or "I left the workspace as it was."
                        self.memory.add("reply", answer, event["id"])
                        self.latest_exchange = (event["id"], time.monotonic(), event["text"], answer)
                        self.output(f"Maya: {answer}")
                    else:
                        self.reply(event)
                    retry = None
                elif now < self.rest_until:
                    self.wake.wait(min(1, self.rest_until - now))
                    self.wake.clear()
                elif self.latest_exchange and self.latest_exchange[0] != self.reflected_exchange:
                    self.think()
                elif now >= next_project:
                    next_project = now + self.project_interval
                    self.project()
                elif now >= next_thought:
                    self.think()
                    next_thought = time.monotonic() + self.thought_interval
                else:
                    self.wake.wait(0.3)
                    self.wake.clear()
            except sqlite3.Error as error:
                self.output(f"[Local memory] {self.clip(str(error), 95)}")
                self.done.wait(2)
            except (OSError, ValueError, KeyError, TypeError) as error:
                if event and isinstance(error, OSError) and retry != event["id"]:
                    retry = event["id"]
                    self.done.wait(1)
                    continue
                if event:
                    # Keep failed work distinguishable from things Maya actually said or knew.
                    self.memory.add("failure", self.clip(str(error), 95), event["id"])
                self.output(f"[Local runtime] {self.clip(str(error), 95)}")
                self.done.wait(3)
                next_thought = time.monotonic() + self.thought_interval

    def sense(self):
        previous = None
        while not self.done.is_set():
            if self.screen.is_set() and time.monotonic() >= self.rest_until:
                try:
                    image = foreground_frame()
                    if image is not None:
                        preview = image.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
                        if changed(previous, preview):
                            text, _ = caption(image, self.request)
                            if self.screen.is_set() and not self.done.is_set():
                                self.memory.add("observation", self.clip(text, 90))
                            previous = preview
                except (OSError, ValueError, sqlite3.Error) as error:
                    self.output(f"[Screen] {self.clip(str(error), 65)}")
            else:
                previous = None
            self.done.wait(15)


def main():
    parser = argparse.ArgumentParser(description="Maya, a continuous local Qwen experiment")
    parser.add_argument("--no-screen", action="store_true", help="Start with screen observations paused.")
    args = parser.parse_args()
    with (HERE / "maya.lock").open("a+b") as lock:
        try:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise SystemExit("Maya is already open in another terminal.") from error
        maya = Maya(
            Memory(HERE / "maya-memory.sqlite3"),
            Workspace(HERE / "maya-workspace"),
            screen=not args.no_screen,
            thought_interval=10,
        )
        from maya_tui import run_terminal
        run_terminal(maya)


if __name__ == "__main__":
    main()











