# Local sensory feeds for Maya

## Clock and computer status

### Takeaway

Start with local time and reliable computer signals. They work without a vision or audio model.

### Cited Findings

- A monotonic clock is unaffected by system clock updates. Windows GetSystemPowerStatus reports AC or battery power, charge state, battery level, and battery saver. GetLastInputInfo gives the last input time for the caller's session. [Python time](https://docs.python.org/3/library/time.html#time.monotonic) [Microsoft power status](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getsystempowerstatus) [Microsoft idle detection](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getlastinputinfo)
- Windows services cannot directly interact with a user session. Keep interactive capture under the logged-in user account. [Microsoft interactive services](https://learn.microsoft.com/en-us/windows/win32/services/interactive-services)

### Inferences

- Emit power changes and occasional time updates. Start with a configurable heartbeat measured in tens of seconds and dispatch actual changes or user input sooner. Timestamp observations and expire stale status.

### Gaps

- Exact event cadence and battery impact need local measurement.

## Screen and webcam

### Takeaway

Use a selected screen region plus OCR for screen text. Use a separate lightweight vision model for visual descriptions. Feed short, dated observations to the edited Qwen.

### Cited Findings

- Windows.Graphics.Capture provides a user picker for a display or app window and a capture indicator. Python MSS captures bounded regions and can return PNG bytes without a file. FFmpeg gdigrab also captures named windows or desktop regions. [Microsoft screen capture](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture) [Python MSS](https://python-mss.readthedocs.io/stable/) [FFmpeg gdigrab](https://ffmpeg.org/ffmpeg-devices.html#gdigrab)
- Tesseract OCR processes images with local language data. Windows.Media.Ocr has documented desktop package identity requirements. UI Automation offers event subscriptions and semantic data for participating apps. [Tesseract CLI](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html) [Windows OCR](https://github.com/MicrosoftDocs/winrt-api/blob/docs/windows.media.ocr/windows_media_ocr.md) [UI Automation events](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-eventsoverview)
- OpenCV VideoCapture obtains frames from a camera. Ollama vision models accept image data. Ollama lists its small vision model Moondream 1.8B at 1.7 GB on disk and warns that descriptions can contain inaccuracies. [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html) [Ollama vision](https://docs.ollama.com/capabilities/vision) [Ollama Moondream](https://ollama.com/library/moondream)
- Desktop camera permissions are controlled by Windows. [Microsoft camera permissions](https://support.microsoft.com/en-us/windows/privacy/manage-app-permissions-for-a-camera-in-windows)

### Inferences

- Local checks found FFmpeg on PATH with DirectShow and GDI grabber support, no Tesseract on PATH, and no vision model in the local Ollama list. Reuse FFmpeg where appropriate. Use a selected window or region and an obvious capture indicator. Give each source its own switch.
- Keep the latest frame in memory. Caption scene changes or requested details instead of running high-FPS inference. Serialize vision and text requests first and measure actual VRAM and timing. The published Moondream size describes download size.
- Treat screen OCR and image descriptions as untrusted observations. Give the text model no tools. Save raw frames nowhere by default and exclude ambient screen text from long-term memory unless expressly requested.

### Gaps

- Live capture, camera latency, and dual-model residency were not tested. A frame does not establish events outside its framing or between samples.

## Microphone

### Takeaway

If selected, stream the intended microphone into short in-memory buffers and transcribe completed speech on CPU. Label the result as a microphone observation.

### Cited Findings

- Python sounddevice supports Windows microphone input streams via PortAudio. FFmpeg DirectShow can target a named microphone. [python-sounddevice](https://python-sounddevice.readthedocs.io/en/0.5.3/) [FFmpeg DirectShow](https://ffmpeg.org/ffmpeg-devices.html#dshow) [Microsoft microphone permissions](https://support.microsoft.com/en-us/windows/privacy/turn-on-app-permissions-for-your-microphone-in-windows)
- OpenAI Whisper accepts a local checkpoint path and device in load_model. Local inventory confirmed the whisper module is discoverable and base.en.pt and base.pt are already in the user's Whisper cache. This avoids an additional model download if their existing package loads successfully. [OpenAI Whisper load_model](https://github.com/openai/whisper/blob/main/whisper/__init__.py)
- whisper.cpp supports live SDL2 microphone capture and voice activity detection. Its project reports about 388 MB of memory for unquantized base. faster-whisper also supports CPU INT8 and optional Silero voice activity filtering. [whisper.cpp stream](https://github.com/ggml-org/whisper.cpp/blob/master/examples/stream/README.md) [whisper.cpp memory](https://github.com/ggml-org/whisper.cpp#memory-usage) [faster-whisper validation and VAD](https://github.com/SYSTRAN/faster-whisper#usage)

### Inferences

- First transcribe a known WAV to validate the local backend. Then if selected, test the live endpoint with a known phrase and ensure silence gives no transcript. Bound the audio queue, discard raw audio after processing, and leave ambient transcripts out of persistent memory by default.
- Pin both inference requests to known local model tags and a loopback endpoint with no tools. The local Ollama API can address cloud models too. A dedicated server can use process-scoped OLLAMA_NO_CLOUD=1 where stronger isolation is needed, without modifying the existing instance. [Ollama Cloud](https://docs.ollama.com/cloud) [Ollama local-only mode](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features) [Ollama chat API](https://docs.ollama.com/api/chat)

### Gaps

- No camera, microphone, or screen input was opened. Latency and speech accuracy depend on the device, noise, CPU power profile, and actual model settings.
