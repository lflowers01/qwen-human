import base64
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT_FORMATS = {".txt", ".md", ".json", ".csv", ".tsv", ".xml", ".html", ".svg", ".yaml", ".yml", ".ini"}
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def clean_output(text):
    return ANSI.sub("", text).strip()


def run_file(workspace, name):
    path = workspace.path(name)
    if path.suffix.lower() in TEXT_FORMATS:
        return "Opened as text:\n" + workspace.read(name)
    script = HERE / "guest-runner.py"
    guest = "/mnt/" + script.drive[0].lower() + script.as_posix()[2:]
    files = {
        entry: base64.b64encode(workspace.read_bytes(entry)).decode("ascii")
        for entry in workspace.names()
    }
    if name not in files:
        raise FileNotFoundError(name)
    requested = json.dumps({"name": name, "files": files}).encode("utf-8")
    process = subprocess.run(
        ["wsl.exe", "-d", "Ubuntu-22.04", "--exec", "unshare", "-Ur", "--mount", "--propagation", "private", "python3", "-I", guest],
        input=requested, capture_output=True, timeout=22, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        result = json.loads(process.stdout.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OSError("The isolated file runner didn't return a usable result.") from error
    if "error" in result:
        return f"Couldn't run {name}: {result['error']}"
    out = clean_output(result.get("output", ""))
    if result["code"]:
        return f"{name} finished with exit code {result['code']}. {out}".strip()
    decoded = {key: base64.b64decode(value, validate=True) for key, value in result["writes"].items()}
    for entry in [*decoded, *result["removed"]]:
        workspace.path(entry)
    for entry in result["removed"]:
        workspace.trash(entry)
    for entry, data in decoded.items():
        workspace.write_bytes(entry, data)
    updates = []
    if decoded:
        updates.append("Saved " + ", ".join(decoded) + ".")
    if result["removed"]:
        updates.append("Moved to trash: " + ", ".join(result["removed"]) + ".")
    return f"Ran {name}. " + " ".join([*updates, out]).strip()

