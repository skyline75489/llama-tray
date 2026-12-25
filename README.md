# Llama Tray

A lightweight, local LLM companion for **Windows 10 and 11**, inspired by [Llama for Windows](https://github.com/ggml-org/Llama-Windows) and built with [MyGo](https://github.com/egoist/mygo). The tray, model manager and settings use native Go UI; **WebView2 is not required**. Chat opens llama.cpp's built-in WebUI in your default browser.

## Features

- A system tray icon: click to open/hide, right-click for actions. `Alt+Space` toggles the flyout if available; if another app owns that shortcut, the tray still works.
- Recommended GGUF models (downloadable from Hugging Face or ModelScope), local GGUF import, and custom HTTPS URLs or `owner/repo:filename.gguf` IDs.
- Resumable model downloads with progress and cancellation; start/stop the managed llama.cpp server.
- One-click launch to llama.cpp's built-in browser WebUI when a model is running.
- OpenAI-compatible API (defaults to `127.0.0.1:8080`; configurable to `0.0.0.0` or another IP in Settings for LAN access), with a copyable `curl` request.
- Settings for the executable, model folder, listen address, port, context size, CPU threads, GPU layers, parallel slots, KV cache type, flash attention and Windows login startup.
- No telemetry, analytics, accounts or cloud inference. Model downloads and runtime installation need internet access; prompts are sent only to loopback.

## Run

A Windows build is a single `llama-tray.exe`. No installer or administrator rights are needed. Put it in a permanent folder if enabling startup at login. Launch it, then click the tray icon. The app automatically finds `llama-server.exe` on `PATH`, or downloads the CPU build for your architecture from the latest compatible GitHub release. To use a custom or GPU build, select your `llama-server.exe` under **Settings**. The default download is CPU for compatibility; for NVIDIA/AMD/Intel GPU acceleration, use a suitable [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases), keeping its DLLs beside the executable, and set GPU layers (`-1` means all layers, `0` means CPU only). The Microsoft Visual C++ runtime may be needed by third-party llama.cpp builds.

Download a model from **Models**, then click **Start** and click **Chat** (or **WebUI ↗**) to open llama.cpp's browser WebUI. A small model such as Gemma 3 1B or Qwen3.5 4B is a good starting point. Large models can need several GB of RAM and disk space. Hiding the window does not stop the model. Quit from the tray or window to stop the managed process. The app currently runs one model at a time; use **Stop** before switching.

When settings are left on automatic (`0` / `auto`), Llama Tray reads the model's GGUF architecture metadata and probes available GPU VRAM (`llama-server --list-devices`) to size the context length and KV cache dynamically (similar to Unsloth): targeting up to 131,072 tokens, stepping KV cache from `f16` to `q8_0` with Flash Attention when needed to fit VRAM, enabling unified KV for parallel slots, capping context checkpoints, and using `--fit off` when the model fits fully on the GPU. Every setting can be overridden in **Settings**; restart the model after changing settings.

Default storage: `%APPDATA%\Llama Tray` (settings, downloaded runtime and `llama-server.log`), with models in its `models` subfolder. Model paths and settings persist across launches. Deleting an imported model from the manager only removes it from the list; downloaded models in the managed folder are deleted from disk. The tray stays running when you hide the window; use **Quit** to exit.

## Build from source

Requires Go 1.27.3 or newer; no C compiler, Bun or Node is needed.

```sh
go mod tidy
go test ./...
go vet ./...
go build -trimpath -ldflags="-H=windowsgui -s -w" -o llama-tray.exe .
```

Cross-build from another platform with `GOOS=windows GOARCH=amd64` (or `arm64`) and `CGO_ENABLED=0`. The GitHub Actions workflow builds both architectures and verifies the project on Windows. The Windows 10 UI has no dependency on WebView2 or Windows 11-only effects; a real Windows 10 runtime test is still recommended before distributing.

## Project layout

- `main.go`: native UI, tray, model manager and settings.
- `internal/engine`: model catalog, downloads, settings, process management and llama.cpp HTTP integration.
- `main_test.go`, `internal/engine/engine_test.go`: UI and backend tests using fake data and local HTTP servers.

Inspired by Llama for Windows; this is an independent project, not a fork or an official ggml release. MyGo and llama.cpp retain their respective licenses; model licenses are set by their publishers.
