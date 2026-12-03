"""Executed in WSL. Only the staged room and guest runtime are visible to programs."""
import base64
import json
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

RUNTIME = Path.home() / ".local/share/maya-room-runtime"
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
MAX_FILE = 64_000
MAX_FILES = 64
COMMANDS = {
    ".py": ["/usr/bin/python3", "-I", "-S"],
    ".ps1": ["/tools/pwsh/pwsh", "-NoLogo", "-NoProfile", "-NonInteractive", "-File"],
    ".sh": ["/usr/bin/bash", "--noprofile", "--norc"],
    ".bash": ["/usr/bin/bash", "--noprofile", "--norc"],
    ".js": ["/tools/node/bin/node", "--max-old-space-size=96"],
    ".mjs": ["/tools/node/bin/node", "--max-old-space-size=96"],
    ".cjs": ["/tools/node/bin/node", "--max-old-space-size=96"],
}


def valid(name):
    return SAFE.fullmatch(name) and not name.endswith(".")


def limits(ext):
    resource.setrlimit(resource.RLIMIT_CPU, (4, 5))
    file_limit = resource.RLIM_INFINITY if ext == ".ps1" else 512_000
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
    open_files = 1024 if ext == ".ps1" else 128
    resource.setrlimit(resource.RLIMIT_NOFILE, (open_files, open_files))
    if ext in {".py", ".sh", ".bash"}:
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NPROC, (96, 96))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def execute(payload):
    name = payload["name"]
    initial = payload["files"]
    if not valid(name) or name not in initial or len(initial) > MAX_FILES:
        raise ValueError("Missing or invalid file.")
    ext = Path(name).suffix.casefold()
    interpreter = COMMANDS.get(ext)
    if not interpreter:
        raise ValueError(f"I can open {ext or 'that format'} as a file, but I have no runner for it.")
    path = RUNTIME / "tools/usr/bin/bwrap"
    if not path.is_file():
        raise RuntimeError("Isolated runner is unavailable.")
    with tempfile.TemporaryDirectory(prefix="maya-guest-") as temporary, ExitStack() as mounts:
        temp = Path(temporary)
        room = temp / "room"
        room.mkdir()
        scratch = temp / "scratch"
        scratch.mkdir()
        for target in (room, scratch):
            mount = subprocess.run(
                ["/usr/bin/mount", "-t", "tmpfs", "-o", "size=10m,mode=0700,nosuid,nodev", "tmpfs", str(target)],
                capture_output=True, text=True,
            )
            if mount.returncode:
                raise RuntimeError("The isolated write-volume could not be mounted.")
            mounts.callback(subprocess.run, ["/usr/bin/umount", str(target)], capture_output=True)
        for filename, content in initial.items():
            if not valid(filename):
                raise ValueError("Invalid room snapshot.")
            decoded = base64.b64decode(content, validate=True)
            if len(decoded) > MAX_FILE:
                raise ValueError("File is too large to run here.")
            (room / filename).write_bytes(decoded)
        uid, gid = os.getuid(), os.getgid()
        identity = temp / "passwd"
        identity.write_text(f"maya:x:{uid}:{gid}:Maya:/tmp:/usr/bin/bash\nroot:x:0:0:root:/tmp:/usr/bin/bash\n")
        command = [
            str(path), "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--cap-drop", "ALL",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--dir", "/etc", "--ro-bind", str(identity), "/etc/passwd",
            "--dir", "/tools", "--dev", "/dev", "--proc", "/proc", "--bind", str(scratch), "/tmp",
            "--bind", str(room), "/room", "--chdir", "/room",
            "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp",
            "--setenv", "LANG", "C.UTF-8", "--setenv", "DOTNET_CLI_TELEMETRY_OPTOUT", "1",
            "--setenv", "DOTNET_EnableDiagnostics", "0", "--setenv", "POWERSHELL_TELEMETRY_OPTOUT", "1",
            "--setenv", "DOTNET_GCHeapHardLimit", "10000000", "--setenv", "DOTNET_PROCESSOR_COUNT", "2",
        ]
        if ext == ".ps1":
            command += ["--ro-bind", str(RUNTIME / "pwsh74"), "/tools/pwsh"]
        if ext in {".js", ".mjs", ".cjs"}:
            command += ["--ro-bind", str(RUNTIME / "node"), "/tools/node"]
        command += ["--", *interpreter, f"/room/{name}"]
        transcript = scratch / "output.txt"
        with transcript.open("wb") as out:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                     preexec_fn=lambda: limits(ext), start_new_session=True)
            try:
                result = child.wait(timeout=9)
            except subprocess.TimeoutExpired as error:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                raise RuntimeError("The run exceeded its time limit.") from error
        with transcript.open("rb") as out:
            output = out.read(4800).decode("utf-8", errors="replace")
        writes = {}
        removed = []
        if result == 0:
            children = list(room.iterdir())
            if len(children) > MAX_FILES:
                raise ValueError("The script created too many files.")
            for entry in children:
                if not valid(entry.name) or entry.is_symlink() or not entry.is_file():
                    raise ValueError("The script created something that can't be saved as a room file.")
                if entry.stat().st_size > MAX_FILE:
                    raise ValueError("The script output is too large.")
                data = base64.b64encode(entry.read_bytes()).decode("ascii")
                if initial.get(entry.name) != data:
                    writes[entry.name] = data
            removed = [filename for filename in initial if not (room / filename).exists()]
        return {"code": result, "output": output, "writes": writes, "removed": removed}


if __name__ == "__main__":
    try:
        print(json.dumps(execute(json.load(sys.stdin))))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(json.dumps({"error": str(error)}))





