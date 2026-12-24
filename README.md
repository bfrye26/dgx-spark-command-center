# DGX Spark Command Center 5.3

Version 5 turns the V4 resource, workload and workflow foundations into a broader operations platform for DGX Spark clusters. V5 adds Automation Engine 2.0, durable events and external notifications, universal service templates with gateway routing, and a guided component-aware image model installer.


## V5.3 two-Spark models

Five current models can run split across a pair of DGX Sparks, each with a profile on the **Profiles** page:

| Profile | Model | One-time setup, in a terminal on the controller |
|---|---|---|
| `two-spark-qwen4-flare` | Qwen4-35B-A3B on NVIDIA Hyperflare | `flare-pair setup qwen4` |
| `two-spark-muse-flare` | Meta Muse Glimmer 1.5 on NVIDIA Hyperflare | `flare-pair setup muse` |
| `two-spark-flash-next` | Qwen3.8-Flash-Next on vLLM | `qwen-spark link` |
| `two-spark-glm` | GLM 5.3 Flash on TensorFold | `mia-pair setup` |
| `two-spark-deepseek` | DeepSeek V4.1 Flash 1214 on TensorFold | `mia-pair setup` |

The setup scripts are in `~/.local/share/dgx-spark-command-center/app/recipes/`; run them with `bash`, for example `bash ~/.local/share/dgx-spark-command-center/app/recipes/flare-pair setup qwen4`. See [recipes/README.md](recipes/README.md) for disk space, licenses and what each script changes.

Qwen4-35B-A3B on Hyperflare has been run on a real pair. The other new models have only been tested in simulation, so treat them as candidates.

`dgx-spark install sparkdash` adds [sparkDash](https://github.com/MiaAI-Lab/sparkDash) for live tokens per second, memory, temperature and link health. Its access token is `sparkdash_token` in `~/.config/dgx-spark-command-center/secrets.json`.


## V5.2 version-aware upgrades

> **V5.2.1 confirmation behaviour:** `./upgrade` prompts only when attached to an interactive terminal. For SSH automation, redirected stdin, CI, or Windows-driven unattended upgrades, use `./upgrade --yes`. Running a package whose version already matches the installed version is a no-op; use `./upgrade --repair` to intentionally reapply the current release.

V5.2 adds a single transactional upgrade engine shared by the Linux package script, Windows PowerShell helper, CLI/dashboard update path, migrations, worker rollout, and rollback logic.

For an existing installation, extract the new release on the controller and run:

```bash
unzip -o dgx-spark-command-center-v5.3.0.zip
cd dgx-spark-command-center-v5.3.0
./upgrade --check
./upgrade
```

`./upgrade --check` displays the currently installed version, target version, configured nodes/workers, ordered migrations and planned actions without changing the installation. A normal `./upgrade` creates a rollback snapshot, stages the target application, installs dependencies, applies only the required migrations, reconciles affected infrastructure, validates the controller, updates workers transactionally, verifies the cluster and then finalizes the rollout.

Useful modes:

```bash
./upgrade --yes                 # unattended confirmed upgrade
./upgrade --controller-only     # leave workers unchanged
./upgrade --repair              # reapply the current release and reconciliation migrations
./upgrade --rollback            # restore the newest retained pre-upgrade snapshot
```

Models, Hugging Face caches and running AI workload containers are not included in the rollback copy and are intentionally preserved across Command Center upgrades.

From Windows PowerShell, V5.2 can perform the same flow without manually copying/extracting/SSHing into the controller:

```powershell
.\windows\upgrade-command-center.ps1 `
  -Package .\dgx-spark-command-center-v5.3.0.zip `
  -Controller 192.168.1.100 `
  -UserName YOUR_USERNAME
```

Add `-Check` to preview only, `-ControllerOnly` to skip worker rollout, `-Repair` to reconcile the installed V5.2 release, or `-Rollback` to restore the latest retained snapshot. The dashboard **Updates** page uses the same upgrade engine and now previews the detected version path and migrations before the package is queued.

## V5 highlights

### Automation Engine 2.0

Workflows now support per-step retry policies with delay/backoff, persistent interval/cron/one-time schedules, starter workflow templates, and authenticated inbound webhook triggers. Runs remain restart-aware and preserve the underlying AI job ID so controller restarts reconnect to existing work instead of duplicating it.

### Events & notifications

Command Center now keeps a durable event stream and delivery queue. Administrators can add email/SMTP, Slack, Discord, or generic webhook channels, filter by severity/event type, test a channel, acknowledge events, and rely on bounded delivery retries when a destination is temporarily unavailable.

### Universal workload templates and API gateway expansion

Universal workloads now include starter templates for GPU containers, JupyterLab, generic HTTP services, embeddings, rerankers, speech-to-text, text-to-speech, and vision APIs. Workloads can register capabilities, model IDs, health paths, and gateway route mappings. The V5 gateway adds `/v1/embeddings`, `/v1/rerank`, `/v1/vision`, `/v1/audio/transcriptions`, and `/v1/audio/speech` alongside the existing chat, image and video routes.

### Guided Hugging Face model installation

The image installer no longer assumes that every `.safetensors` file is a complete checkpoint. Repository files are classified as checkpoints, diffusion models, text encoders, VAEs/autoencoders, LoRAs, ControlNet models, upscalers, embeddings, or vision encoders. Known model families expose a recommended bundle with required components and destination folders, while raw repository files remain available under Advanced.

**Flux 2 Dev is a verified component-based Image Studio profile.** The recommended DGX Spark install uses `flux2_dev_fp8mixed.safetensors` in `models/diffusion_models`, `mistral_3_small_flux2_fp8.safetensors` in `models/text_encoders`, and `flux2-vae.safetensors` in `models/vae`. `ae.safetensors` is recognized as an autoencoder support file and is never presented as a primary Image Maker engine. The runtime uses ComfyUI's split FLUX.2 graph (`UNETLoader`, `CLIPLoader`, `VAELoader`, `Flux2Scheduler`, `EmptyFlux2LatentImage`, and `SamplerCustomAdvanced`) rather than `CheckpointLoaderSimple`. Native `ReferenceLatent` editing is supported when the installed ComfyUI build exposes the required nodes.

**V5.1 adds complete-model packages for Flux 2 Klein 4B and Flux 2 Klein Base 4B.** A single install action queues the diffusion model, Qwen 3 4B text encoder, and FLUX.2 VAE with the correct ComfyUI destinations and verifies the assembled engine before exposing it in Image Studio. Unknown repositories now support multi-select batch installation so several model components can be selected once and queued together without repeatedly reopening Hugging Face search. The single-file installer remains available under Advanced for unusual layouts and explicit overrides.

### V4 foundation retained

V5 keeps the V4.8 resource manager, drain/undrain controls, GPU/memory/port reservations, universal container lifecycle, workflow output handoff, AI Workbench, model library, gateway/direct routing, monitoring, profiles, update system, and multi-Spark placement model.

---

## V4.8 foundation details

## Resource & Cluster Management

The scheduler now has durable cluster resource state in addition to live telemetry. Each Spark exposes schedulable memory and GPU capacity after reservations, published and reserved host ports, runtime readiness, and drain state. A drained node is excluded from new placement without destroying its existing workloads. Workloads that declare resource requirements can be rejected before deployment when capacity or ports conflict.

The **Resources** page exposes the same data used by placement, including reservation ownership, so operator decisions and scheduler decisions are visible in one place.

## Universal Workloads

The **Universal workloads** page extends Command Center beyond the curated AI catalog. Operators can deploy Docker-compatible tools and services with a name, image, optional command, GPU access, memory/GPU reservation, port mappings and volume mounts. Command Center plans placement first, reserves the requested capacity, launches the container on the selected Spark, records it in the normal registry, and releases its reservation when removed.

This is intended for cluster-adjacent services, developer tools, data processors, web applications and other containerized workloads that should share the same Spark fleet without requiring a new built-in manifest.

## Workflow Automation

Workflows are persistent definitions stored in `workflows.db`. A workflow can contain up to 100 ordered steps using these built-in step types: `job`, `workload_action`, `universal_deploy`, `universal_remove`, and `delay`. Later steps can consume earlier results using references such as `{{steps.generate.output_path}}`, `{{steps.deploy.endpoint}}`, or `{{steps.deploy.instance}}`.

Runs are persistent and restart-aware. If the controller restarts during an AI job step, Command Center checkpoints the underlying job ID and reconnects to that existing queue item when the workflow resumes. Run state includes current step, per-step outputs, errors, cancellation and `continue_on_error` behavior.

## V4.5 features retained

## V4.5.2 external integration guides

V4.5.2 adds a **Guides & API** area that explains how to use Command Center workloads from external desktops, IDEs, scripts, and other software. It exposes a stable OpenAI-compatible gateway address, model discovery, copy-ready examples, native/direct runtime endpoints, SSH tunnel commands, and upstream documentation links. Administrators can intentionally reveal/copy or rotate the gateway API key without the key appearing in normal status responses.

The recommended external-client pattern is: create the controller SSH tunnel, use `http://localhost:8788/v1` as the OpenAI-compatible base URL, authenticate with the Command Center gateway key, and select a model returned by `/v1/models`. Direct service endpoints remain available for ComfyUI and runtime-specific debugging.

## V4.5.1 model download hotfix

V4.5.2 fixes FLUX and other image-asset installs where `hf download` successfully downloaded the file but its human-readable ANSI output was captured as though it were the filesystem path. Command Center now uses Hugging Face CLI quiet mode and verifies the resolved cache file before copying it into ComfyUI.

## V4.5 Verified Model Bundles, Hugging Face Access, and Gallery Cleanup

V4.5 changes the Image Model Manager from a file downloader into a conservative model-family installer. A model is advertised as **Image Studio ready** only when Command Center knows the required model bundle and execution graph, can prepare the runtime, can verify access, and can confirm the installed model through the live ComfyUI API.

The first verified family integrations are **FLUX.1-dev** and **FLUX.1-schnell**. The recommended DGX Spark variants use ComfyUI-ready FP8 checkpoints. FLUX.1-dev performs a real gated-access preflight against the original Black Forest Labs repository before installation, so the dashboard stops before a large download if the current Hugging Face account has not accepted or received access. After installation, Command Center restarts ComfyUI, verifies the checkpoint is enumerated, checks that the FLUX execution nodes are available, and only then reports the model ready.

V4.5 also adds a private Hugging Face credential panel under **Settings**. Administrators can enter or replace an access token, Command Center validates it before saving, and the dashboard never returns the stored token. Image and generic model downloads use the stored credential. New image-asset download paths pass the token to remote Sparks over stdin instead of embedding it in the SSH/Docker command line.

Generated image/video history is now manageable from the dashboard. Completed, failed, and cancelled jobs can be deleted individually; generated local output files are removed with the job record. The Images and Video galleries also include **Clear failed** controls. Active jobs must be cancelled before deletion.

Advanced single-file asset installation remains available for LoRAs, VAEs, ControlNet models, upscalers, and unsupported architectures, but the UI now explicitly distinguishes it from a verified ready-model installation.

# DGX Spark Command Center 4.5 Workbench baseline

DGX Spark Command Center turns one or more NVIDIA DGX Spark systems into a managed AI appliance. Version 4.5 expands the **AI Workbench** with an Automatic1111-style Image Studio. The same dashboard used to deploy and monitor models can now chat with LLMs, generate or edit images, paint inpaint masks, outpaint, upscale, inspect PNG metadata, submit video jobs, compare models, inspect routes, and send raw API requests.

The controller remains responsible for scheduling, model placement, health, profiles, updates, and worker recovery. The Workbench uses those same registered services instead of creating a separate execution path.

## AI Workbench

The dashboard sidebar now separates cluster administration from day-to-day AI use.

### Chat

**Chat** is a streaming conversation interface for registered OpenAI-compatible LLM services.

- Select the model from the live Command Center registry.
- Use **Command Center Gateway** for automatic healthy-worker routing or **Direct** to pin a specific service instance.
- Choose a built-in system preset such as General, Writing Assistant, CP Style Editor, Interview Cleanup, Code Assistant, or Research Assistant.
- Adjust temperature, top-p, and maximum output tokens.
- Responses stream into the page as they are generated.
- Reasoning content, when a backend exposes it separately, is shown separately from the final answer.
- Conversations persist in `workbench.db` and can be reopened from Chat or History.
- **Compare Models** sends the same prompt and settings to two selected LLMs concurrently and shows both results with route and timing information.

The selected connection is always visible. Gateway mode shows the controller route; Direct mode shows the exact registered workload instance, backend, node, and endpoint.

### Images

**Images** is now a full queue-backed Image Studio for registered image services. Qwen-Image-2.1 ComfyUI workers expose the richest editor feature set.

- **Generate / txt2img** with prompt, negative prompt, width/height, aspect presets, steps, sampler, scheduler, CFG, seed, batch count, and batch size.
- **Edit / img2img** with Qwen-Image-2.1 instruction editing, up to 10 reference images, or classic denoise-based img2img.
- **Inpaint** with a browser mask painter, brush size, paint/erase/clear/fill controls, denoise, mask growth, and Qwen conditioning.
- **Outpaint** by extending any canvas edge with independent left/right/top/bottom padding and feathering.
- **Extras** with core Lanczos/bicubic/etc. scaling, dynamically discovered ComfyUI upscale models, and optional sharpening.
- **PNG Info** reads DGXCC generation metadata and compatible PNG text metadata. DGXCC outputs can restore their prompt, negative prompt, seed, sampler, scheduler, size, steps, and related settings back into Generate or Edit.
- Advanced controls include live sampler/scheduler discovery, installed LoRA selection and strength, tiled VAE decode, optional high-resolution second pass, sharpening, and saved browser-local prompt styles.
- Gallery actions include Download, Info, Reuse, Edit, Inpaint, Extras, and Cancel.
- Gateway mode uses Command Center placement; Direct mode pins a specific image service. The Runtime Capabilities panel reports what the selected live backend actually supports rather than advertising unavailable controls.
- Batch count creates independent scheduler jobs, allowing a two-Spark image farm to process separate images concurrently. Batch size keeps multiple images together on one worker.

Uploaded editor images are stored privately under the Command Center data directory and are access-controlled by Workbench owner. The controller forwards them to the chosen ComfyUI worker only when the corresponding job runs. PNG/JPEG/WebP uploads are accepted up to the configured Workbench limit.

Downloading a model under **Models** only creates a cache. It does not create an image endpoint. Deploy a managed image workload, such as **Qwen-Image-2.1 in ComfyUI**, before expecting it to appear in the Workbench model selector.

Instruction editing uses the native Qwen-Image-2.1 image-reference path. Inpaint and outpaint use ComfyUI's standard latent-mask/inpaint nodes with Qwen conditioning; they are included in 4.5 but should receive a real DGX Spark smoke test after installation.

### Video

**Video** submits text-to-video and image-to-video jobs through the persistent scheduler.

- Select a compatible registered model and Gateway or Direct routing.
- Choose T2V or I2V mode.
- Supply a prompt and, for I2V, a reference image URL.
- Use built-in general, cinematic, and product-motion presets.
- Watch queued/running/completed state from the page and play or download completed outputs.

Video parameters remain backend-specific. A compatible Wan service must already be deployed or be eligible for the existing conservative auto-prepare path.

### Playground

**Playground** is the technical API test surface.

It can target the Command Center Gateway, a registered Direct endpoint, or an administrator-supplied Custom endpoint. Select GET/POST/PUT/PATCH/DELETE, edit the path and raw JSON request, then inspect status, timing, final URL, and response body.

Custom endpoints require an **admin** account. Custom API keys are used only for that request and are not written to Command Center history or configuration.

### History

**History** combines persisted Workbench conversations and creative jobs. Chat transcripts live in `~/.local/share/dgx-spark-command-center/workbench.db`; image and video jobs remain in the existing `jobs.db` queue.

## Workbench routing model

The Workbench intentionally exposes how each request is being served:

- **Gateway**: dashboard -> controller gateway (`127.0.0.1:8788/v1`) -> healthy compatible registered service. This is the normal mode.
- **Direct**: dashboard -> one explicitly selected registered service. This is useful for testing one Spark or comparing workers.
- **Custom**: Playground/admin only. The request goes to an http(s) endpoint supplied for that request.

The model lists are registry-driven rather than hard-coded. A model appears when a managed workload has a registered endpoint and compatible capability. The catalog also health-checks those services so the UI can distinguish configured instances from currently ready instances.

## Cluster management in 4.5

Command Center retains the V4 control-plane features:

- persistent scheduling for LLM, image, text-to-video, and image-to-video jobs;
- explainable placement using reachability, model locality, memory headroom, GPU pressure, running services, and queue pressure;
- model download, replication, verified movement, and safe removal;
- restart-safe operations for deployments, profiles, repairs, backups, worker replacement, benchmarks, and updates;
- runtime-readiness checks and requeue/recovery when a worker becomes unavailable;
- topology validation for one Spark, a direct pair, ring/fabric layouts, and switched clusters;
- viewer/operator/admin accounts with CSRF-protected sessions and per-user active-job quotas;
- managed service endpoints and a Connections page with LAN IPs, ports, direct URLs, and SSH tunnel commands;
- an authenticated OpenAI-compatible gateway on port `8788`;
- staged controller-first updates with checksums, doctor validation, coordinated worker rollout, and rollback.

Guided playbooks are kept separate from managed services. Preparing a guided recipe checks out and validates its upstream files but does not claim that a service is running.

## Install or upgrade the controller

Requirements are DGX OS, Docker with NVIDIA GPU access, Python 3.10+, Git, SSH, curl, systemd user services, and at least 10 GB free in the home filesystem.

```bash
unzip -o dgx-spark-command-center-v5.3.0.zip
cd dgx-spark-command-center-v5.3.0
chmod +x install.sh
./install.sh
```

The installer performs preflight checks, creates or reuses an isolated virtual environment, installs pinned Python dependencies, runs `pip check`, stages the application, runs the V4 doctor against the staged tree, and atomically activates it. A failed activation restores the previous application.

Useful modes:

```bash
./install.sh --check-only
./install.sh --noninteractive --yes
./install.sh --skip-hardware-check   # packaging/CI only
```

After a controller upgrade, propagate the matching worker runtime from Spark 1:

```bash
dgx-spark nodes update
```

## Windows access

The secure default keeps both web services on controller localhost. From Windows PowerShell:

```powershell
ssh -N `
  -L 8787:127.0.0.1:8787 `
  -L 8788:127.0.0.1:8788 `
  YOUR_USERNAME@192.168.1.100
```

Keep that PowerShell window open, then browse to:

```text
http://localhost:8787
```

The dashboard **Connections** page provides the actual controller/node addresses and per-service tunnel commands from the live configuration.

The included PowerShell deployment helper can also upload/install a release:

```powershell
.\windows\send-to-sparks.ps1 `
  -ZipPath .\dgx-spark-command-center-v5.3.0.zip `
  -Controller 192.168.1.100 `
  -UserName YOUR_USERNAME
```

## First setup and service control

For a new controller:

```bash
dgx-spark setup
```

The wizard records controller/worker management addresses, ConnectX interfaces, topology, secrets, dashboard/gateway binding, and optional monitoring. Workers can then be managed from the controller.

Useful controller commands:

```bash
dgx-spark dashboard start
dgx-spark dashboard info
dgx-spark status
dgx-spark nodes status
dgx-spark doctor
```

Default controller-local endpoints:

```text
Dashboard: http://127.0.0.1:8787
Gateway:   http://127.0.0.1:8788/v1
```

## Accounts and permissions

The setup token and gateway key are stored with owner-only permissions in:

```text
~/.config/dgx-spark-command-center/secrets.json
```

Use the setup token for initial administration, then create local accounts in Settings.

- `viewer`: read-only status, inventory, jobs, health, operations, and history they are allowed to see.
- `operator`: submit Workbench/jobs, deploy managed workloads, transfer models, and run benchmarks.
- `admin`: profiles, destructive cleanup, repairs, users, worker replacement, backups, updates, and Custom Playground endpoints.

## Workloads, models, and connections

**Workloads** distinguishes managed services from guided recipes. A managed service can expose state, endpoint, logs, and Start/Stop/Restart/Remove controls. A guided recipe is preparation only.

For image generation that should immediately become available to the Workbench, deploy the managed **Qwen-Image-2.1 in ComfyUI** workload rather than a Creative Tier recipe.

**Models** tracks caches and cluster copies. A cache has no IP/port until a managed runtime serves it.

**Connections** shows controller management IP, paired-node LAN/ConnectX addresses, the dashboard/gateway, registered service URLs, and copy-ready SSH tunnel commands. When two Sparks expose the same remote port, suggested local tunnel ports are made unique automatically.

## Unified API gateway

The gateway is OpenAI-compatible for registered chat and image services and queue-backed for video. The gateway key is stored in `secrets.json` and is not printed by the dashboard.

Supported routes:

```text
GET    /v1/models
POST   /v1/chat/completions       stream:true or stream:false
POST   /v1/images/generations
POST   /v1/videos
GET    /v1/videos/{id}
GET    /v1/videos/{id}/content
DELETE /v1/videos/{id}
```

For chat, `stream:true` is transparently proxied from the selected backend. The gateway honors a requested model and the internal `X-DGXCC-Instance` pin used by Direct Workbench routing.

For Qwen-Image-2.1 ComfyUI workers, `/v1/images/generations` is adapted to ComfyUI's prompt/history/view APIs and returned in OpenAI-style `b64_json` form.

Example without permanently placing the key in shell history:

```bash
VLLM_API_KEY="$(python3 -c 'import json,pathlib; p=pathlib.Path.home()/".config/dgx-spark-command-center/secrets.json"; print(json.loads(p.read_text())["vllm_api_key"])')"

curl http://127.0.0.1:8788/v1/models \
  -H "Authorization: Bearer $VLLM_API_KEY"

curl http://127.0.0.1:8788/v1/chat/completions \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.8-27B","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

## State and data

```text
~/.config/dgx-spark-command-center/config.json
~/.config/dgx-spark-command-center/secrets.json
~/.local/share/dgx-spark-command-center/state.json
~/.local/share/dgx-spark-command-center/jobs.db
~/.local/share/dgx-spark-command-center/operations.db
~/.local/share/dgx-spark-command-center/users.db
~/.local/share/dgx-spark-command-center/workbench.db
~/.local/share/dgx-spark-command-center/benchmarks.json
~/.local/share/dgx-spark-command-center/runtime-pins.json
~/.local/share/dgx-spark-command-center/jobs/
```

Model weights remain in the normal Hugging Face cache on the Spark that owns the copy. Removing a managed workload keeps model files unless explicitly requested.

## Updates and rollback

Remote update packages require HTTPS and an expected SHA-256 digest:

```bash
dgx-spark update apply \
  https://releases.example/dgx-spark-command-center-v4.5.2.zip \
  --sha256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
```

The updater rejects archive traversal and symlink entries, compiles and doctors the staged release, updates workers in sequence, and rolls back already-updated nodes if the transaction fails.

## Release verification

```bash
python -m pip install -r requirements.txt httpx==0.28.1
python -m unittest discover -s tests -v
python -m command_center doctor
bash -n install.sh install-worker.sh uninstall.sh pair-node.sh dgx-spark upgrade
```

`RELEASE_CHECKS.txt` records the full release validation. Hardware-dependent workload launches, ConnectX throughput, and real two-DGX inference/generation still require smoke testing on the target Sparks.

## Important limits

- Independent image workers remain the supported scale-out path. Cross-Spark acceleration of one diffusion generation is experimental and backend-specific.
- The 4.2 dashboard generates new images and variations, but does not yet provide an automated image-edit/reference workflow. Open the direct ComfyUI service for that task.
- Video parameters and accepted reference-image formats can vary by deployed backend.
- A guided recipe is not a registered API service until a compatible runtime has actually been deployed and adopted.
- Entitlement-gated models/images still require the appropriate credentials and license acceptance.

Historical changes from 3.x and early 4.x are preserved in `CHANGELOG.md`.
