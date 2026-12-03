# Maya runs locally with bounded context

A small Windows worker can keep Maya's activity going while a terminal stays available for conversation. It can use the existing Ollama text model, a SQLite journal, and a local vision model that describes occasional active-window frames. The worker gives a typed message priority over the next idle reflection and uses a separate request when Maya chooses to make a file. A hard 2,048-token budget keeps the persona, current question, and most relevant evidence in view. The experiment can verify recurring inference, grounded recall, and consistent self-description. Subjective experience remains unmeasured.

## A compact worker fits Maya's terminal

Keep terminal input and model generation on separate paths. A short recurring idle request gives Maya something to do between messages, and a durable message queue lets the user submit a message during a reflection. The worker answers queued messages before starting another reflection. SQLite stores queued input durably, and prompt_toolkit can print above the input line while the user edits it. Ollama's native Windows server provides loopback inference and exposes the model's context costs per request. [Python queue](https://docs.python.org/3.12/library/queue.html) · [prompt_toolkit example](https://github.com/prompt-toolkit/python-prompt-toolkit/blob/main/examples/prompts/patch-stdout.py) · [Ollama Windows](https://docs.ollama.com/windows) · [Ollama chat API](https://docs.ollama.com/api/chat)

Pi is an MIT-licensed terminal harness with Ollama support, prompt customization, context compaction, and steering while a run is active. Its documented extension surface could support this design, although Maya would still need a recurring scheduler, a Windows vision adapter, and a filesystem boundary. For this project, the compact worker can implement those pieces directly and omit the coding-agent tool catalog from ordinary chats. [Pi](https://pi.dev/) · [Pi source and license](https://github.com/earendil-works/pi)

## Memory retrieval keeps old events off the prompt

Count the formatted prompt with the Qwen tokenizer and reserve room for the reply. Include the current message, a short persona, a few recent exchanges, and only the relevant journal excerpts. Compare the local estimate with Ollama's reported prompt token count on live requests. SQLite FTS5 supplies ranked text retrieval in the existing Python environment. Keep user messages, sensor readings, model replies, and reflections labeled by source. That allows the worker to recall what a user actually said without promoting its own reflections into evidence. [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/tokenizer.json) · [Ollama chat API](https://docs.ollama.com/api/chat) · [SQLite FTS5](https://www.sqlite.org/fts5.html)

## Screen observations and file creation have narrow interfaces

Read time and recent input from Windows, then sample the active window on an independent cadence. Pillow can capture a window by handle. The locally installed Qwen3-VL 2B tag accepts images and can provide a short description for the text model. Attach the observation's timestamp and mark the caption as a model interpretation. Keep raw frames in memory, expire stale observations, and treat visible text as data. Measure vision and chat latency together because the vision model's 1.9 GB download size does not measure its running memory. [Windows recent input](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getlastinputinfo) · [Pillow ImageGrab](https://pillow.readthedocs.io/en/stable/reference/ImageGrab.html) · [Qwen3-VL 2B](https://ollama.com/library/qwen3-vl:2b-instruct-q4_K_M)

Give file creation its own small, structured Ollama request. The host can validate a requested relative filename, reject paths outside Maya's directory, enforce file size limits, and apply the write. The same directory can hold notes, stories, and code as artifacts. Each action returns an observed result to the journal so Maya can distinguish a proposed artifact from a saved file. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

## Verification

The checks need to exercise the running system. Observe more than one idle reflection with no chat input, submit a message while an inference is active, and confirm a distinctive fact survives a stop and reopen. Verify a fresh screen event with a known window, a successful artifact confined to Maya's directory, and the prompt count under a deliberately long conversation. These checks distinguish continuity in the runtime from a plausible one-off reply.

