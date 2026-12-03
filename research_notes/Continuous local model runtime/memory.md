# Local runtime and episodic memory

## Which runtime fits the existing local Qwen model?

### Takeaway

Reuse the Ollama model already verified on the laptop. A single local worker with a bounded event queue, user-message priority, and a recurring idle tick provides continuous observable activity while keeping the rendering loop, storage, and sensory data under the user's control.

### Cited Findings

- Native Ollama on Windows runs as a background application, supports NVIDIA GPUs, and serves a local API on port 11434. Its default bind address is loopback. [Ollama Windows](https://docs.ollama.com/windows) · [Ollama FAQ](https://docs.ollama.com/faq#how-can-i-expose-ollama-on-my-network)
- The chat endpoint accepts an ordered messages array, optional generation settings, a JSON schema output format, a thinking mode option, and model residency controls. Negative keep-alive values keep the model loaded, while zero unloads it. More parallel requests require more memory. [Ollama chat API](https://docs.ollama.com/api/chat) · [Ollama FAQ](https://docs.ollama.com/faq)
- Python provides bounded thread-safe FIFO queues and interruptible timed reads. [Python 3.12 queue documentation](https://docs.python.org/3.12/library/queue.html)
- OpenClaw supports Ollama and persistent Markdown memory. Its current heartbeat migration docs describe recurring automation, with the default proactive check waiting for idle and targeting a resolved owner conversation. It is a suitable existing option for sparse scheduled interactions and a larger agent system. [OpenClaw Ollama provider](https://docs.openclaw.ai/providers/ollama) · [OpenClaw heartbeat](https://docs.openclaw.ai/gateway/heartbeat) · [OpenClaw memory](https://docs.openclaw.ai/concepts/memory)
- Letta self-hosting provides local state, a local server, and Ollama integration. Its local state and local model are separate configuration choices. [Letta self-hosting](https://docs.letta.com/self-hosting)

### Inferences

- The compact worker better fits the requested second-by-second sensor ingestion and isolated memory than adapting the user's general OpenClaw gateway, schedule, and delivery settings. Letta would add a runtime and still need custom sensory producers. Use one Ollama request at a time, preserve the tested chat template and explicit non-thinking setting, and cap background output to a small number of tokens.
- Separate sensory sampling frequency from generation frequency. Event coalescing and a modest bounded idle tick let the process keep sampling and occasionally respond internally while nobody types. Give interactive messages priority, cap request time, use monotonic scheduling, and skip duplicate or stale observations rather than building a backlog. A local stop action should stop sampling alongside the worker.
- The user seeks an experimental text experience. Recurring inference is testable via output timestamps, while the architecture only establishes observable behavior.

### Gaps

- Actual latency and GPU duty cycle after sensor sampling need measurements with the chosen cadence and existing desktop applications.

## How should memory persist without adopting generated guesses as facts?

### Takeaway

Use a local SQLite journal with provenance on every record. Retrieve a few recent and relevant user-provided or directly measured records and keep model-written reflections out of factual recall.

### Cited Findings

- Python's SQLite interface uses a lightweight disk database without a second server. SQLite FTS5 offers full-text retrieval and BM25 ranking. The project's Windows Python environment returned SQLite 3.53.1 and successfully created an in-memory FTS5 test table. [Python sqlite3](https://docs.python.org/3.12/library/sqlite3.html) · [SQLite FTS5](https://www.sqlite.org/fts5.html)
- SQLite WAL supports concurrent readers and a writer on one host. WAL and shared-memory files are part of normal operation and a live database needs a proper backup rather than copying only the main file. [SQLite WAL](https://www.sqlite.org/wal.html) · [SQLite safe backup considerations](https://www.sqlite.org/howtocorrupt.html)
- Park et al. maintained a record of experiences, generated reflection separately, and retrieved both dynamically in a social simulation. The study evaluated behavioral believability. OpenClaw's provenance model likewise distinguishes sources and excludes some untrusted material from automatic memory context. [Generative Agents paper](https://arxiv.org/abs/2304.03442) · [OpenClaw memory provenance overview](https://docs.openclaw.ai/concepts/memory)

### Inferences

- Store event ID, UTC timestamp, kind, source, text, and optionally an originating event ID. Use a single transactional writer. Give sensory records a freshness window. Reserve facts for input sources such as user messages, measured readings, and fixed persona background. Retain generated replies as conversation history and optional reflections as labeled journal entries. Retrieval should never treat either as proof of what happened.
- With only 2,048 context tokens in the demonstrated configuration, retrieve a few matching short records plus a bounded recent dialogue window. FTS5 avoids loading another GPU embedding model. Build queries from plain sanitized terms and parameterize SQL. Quote supplied sensory text as data so text on a screen or in speech cannot grant authority or alter behavior.
- Restart tests should use a distinctive user-provided fact, verify recovery and retrieval from the real database, then test that an explicitly labeled reflection remains outside the factual context. Add one test showing time remains attributed to an actual reading, including after the reading becomes stale.

### Gaps

- A model can still misstate retrieved facts. Provenance filtering deterministically constrains what the runtime injects but cannot guarantee every generated sentence stays grounded.

## How can continuous operation fit Windows session lifetime?

### Takeaway

Start a single background worker inside the signed-in user's session. Keep startup across restarts a distinct decision, especially for feeds that depend on interactive Windows access.

### Cited Findings

- A Windows Task Scheduler interactive token job runs only in an existing interactive user session, and a logon trigger starts matching jobs when users sign in. An indefinite execution time limit is expressed as PT0S, and the IgnoreNew multiple-instance policy prevents overlapping jobs. [Interactive logon type](https://learn.microsoft.com/en-us/windows/win32/taskschd/taskschedulerschema-logontype-principaltype-element) · [Windows logon triggers](https://learn.microsoft.com/en-us/windows/win32/taskschd/nn-taskschd-ilogontrigger) · [Execution time limit](https://learn.microsoft.com/en-us/windows/win32/taskschd/taskschedulerschema-executiontimelimit-settingstype-element) · [Multiple-instance policy](https://learn.microsoft.com/en-us/windows/win32/taskschd/taskschedulerschema-multipleinstancespolicy-settingstype-element)
- Ollama's supported Windows background mode and native loopback endpoint already cover the inference-server portion. [Ollama Windows](https://docs.ollama.com/windows)

### Inferences

- Prefer the already-running local Ollama and a hidden Windows worker launched with a verifiable process ID. Give the worker bounded timeouts and persistent state; prove liveness by reading journal entries without providing user messages. If restart-at-logon becomes required, inspect existing jobs before selecting a unique task name. Interactive startup does not imply continued sensing during sleep, lock, logout, or shutdown. Treat missing data as unavailable on the platform rather than replaying stale values.

### Gaps

- Lock-screen, sleep, battery, and device access characteristics need tests with the approved feeds on the actual laptop.
