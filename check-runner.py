import tempfile
from pathlib import Path

from maya_run import run_file
from maya_store import Workspace


with tempfile.TemporaryDirectory(prefix="maya-run-test-") as temp:
    room = Workspace(Path(temp) / "room")
    room.write("sample.txt", "ordinary plain text")
    assert "ordinary plain text" in run_file(room, "sample.txt")
    room.write_bytes("payload.bin", b"\0\xff")
    assert room.read_bytes("payload.bin") == b"\0\xff"
    room.write("python.py", """import os, socket
from pathlib import Path
assert Path("sample.txt").read_text() == "ordinary plain text"
assert not os.path.exists("/mnt/c"), "host drive was visible"
assert not os.path.exists("/proc/1/root/mnt/c"), "host pid namespace was visible"
assert socket.if_nameindex() == [(1, "lo")], socket.if_nameindex()
Path("from-python.txt").write_text("made by Python")
print("python-pass")
""")
    result = run_file(room, "python.py")
    print(result, flush=True)
    assert "python-pass" in result and room.read("from-python.txt") == "made by Python"
    room.write("power.ps1", """$ErrorActionPreference = 'Stop'
if ((Get-Content -LiteralPath sample.txt) -ne 'ordinary plain text') { throw 'missing input' }
Set-Content -LiteralPath from-power.txt -Value 'made by PowerShell'
Write-Output power-pass
""")
    result = run_file(room, "power.ps1")
    print(result, flush=True)
    assert "power-pass" in result and "made by PowerShell" in room.read("from-power.txt")
    room.write("script.js", "const fs = require('fs'); fs.writeFileSync('from-js.txt', 'made by JavaScript'); console.log('js-pass');")
    result = run_file(room, "script.js")
    print(result, flush=True)
    assert "js-pass" in result and room.read("from-js.txt") == "made by JavaScript"
    room.write("shell.sh", 'printf shell-pass\n')
    assert "shell-pass" in run_file(room, "shell.sh")
    room.write("remove.py", "from pathlib import Path; Path('payload.bin').unlink()")
    assert "Moved to trash" in run_file(room, "remove.py")
    assert "payload.bin" not in room.names()
    assert any(path.name.endswith("-payload.bin") for path in (room.root / ".trash").iterdir())
    for denied in ("../escape.txt", "C:escape.txt"):
        for action in (room.read, room.trash, lambda x: run_file(room, x)):
            try:
                action(denied)
            except ValueError:
                pass
            else:
                raise AssertionError("The room allowed an outside path")
print("PASS mixed file types, real isolated scripts, persistent writes, recoverable deletion, and no host drive/network.")
