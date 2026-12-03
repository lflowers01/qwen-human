import queue
import subprocess
import threading


class Voice:
    def __init__(self):
        self.enabled = True
        self.messages = queue.Queue(maxsize=2)
        self.worker = None

    def say(self, message):
        if not self.enabled:
            return
        try:
            self.messages.put_nowait(message)
        except queue.Full:
            return
        if self.worker is None:
            self.worker = threading.Thread(target=self.run, daemon=True)
            self.worker.start()

    def run(self):
        command = (
            "Add-Type -AssemblyName System.Speech; "
            "[Console]::InputEncoding = New-Object System.Text.UTF8Encoding; "
            "$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$voice.Speak([Console]::In.ReadToEnd())"
        )
        while True:
            message = self.messages.get()
            if self.enabled:
                try:
                    subprocess.run(
                        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                        input=message, text=True, encoding="utf-8", timeout=30,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
