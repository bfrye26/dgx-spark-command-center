# 5.3.0

- Added Qwen4-35B-A3B FP8 and Meta Muse Glimmer 1.5 30B NVFP4 as one-Spark workloads, and Qwen3.8-Flash-Next split over two Sparks.
- Added Muse Glimmer 1.5 on TensorFold through the new `script_recipe` handler, which runs a pinned one-Spark recipe from its own repository.
- Added Qwen4-35B-A3B and Muse Glimmer 1.5 split over two Sparks on NVIDIA Hyperflare, and DeepSeek V4.1 Flash 1214 and GLM 5.3 Flash through MiaAI-Lab's two-Spark recipes, each with a profile.
- Added five more two-Spark profiles: Flagship Coder, Qwen 4 Agent Farm, Qwen 4 + Muse Glimmer, Muse Glimmer Farm, and vLLM against TensorFold.
- Added the `recipe_cluster` handler, which drives a bundled two-Spark recipe (`recipes/`) through install, start, stop, restart and remove.
- Profiles with `"automatic": true` deploy from their manifest alone, without a mapping in code.
- Added sparkDash 2.95.0 as a managed telemetry service. Command Center registers every Spark in it, and updates roles and LLM ports after each deployment.
- The gateway keeps each chat conversation on one worker, so replicated models reuse their prompt cache.
- Pair recipes that still need their one-time setup now say exactly which command to run.
- Model discovery searches for current families, and estimates size in bytes from the tensor types instead of reading a parameter count as bytes.

# 5.2.2

- Maintenance release: no runtime behavior changes; the V5.2.1 feature set and upgrade engine are unchanged.
- Removed verified-dead code, nine duplicate node-lookup helpers, the duplicate version parser, unused configuration defaults, unread manifest metadata, and the unused `psutil` dependency (net -290 lines).
- Release checks and the 97-test regression suite remain green.

# 5.2.1

- Fixed `./upgrade` crashing with `EOFError: EOF when reading a line` when confirmation was requested from a non-interactive SSH, automation, or redirected-stdin session. Non-interactive upgrades now exit cleanly with an instruction to use `--yes`, while the Windows updater continues to pass `--yes` automatically.
- Same-version package runs now stop as a clean no-op and report that Command Center is already current instead of prompting for a redundant controller/worker upgrade. Use `./upgrade --repair` when an intentional same-version reconciliation is required.
- Same-version upgrade previews now show a no-change plan instead of listing a full cluster rollout.
- Rollback confirmation now handles non-interactive/closed stdin without a Python traceback and instructs unattended callers to use `--yes`.
- Dashboard/local package application no longer reports a scheduled dashboard restart when the selected package is already installed and no changes were made.
- Added regression coverage for same-version planning and non-interactive confirmation behaviour.

# 5.2.0

- Added a first-class `./upgrade` command for existing installations. It detects the installed and package versions, calculates the required migration chain, previews changes, preserves models/workload containers, and upgrades the cluster from the controller.
- Added `./upgrade --check`, `--yes`, `--controller-only`, `--repair`, `--rollback`, and advanced `--allow-downgrade` modes.
- Added ordered, idempotent migration tracking in `migration-state.json`. V5.2 can apply required migrations when jumping across multiple releases instead of assuming only the previous patch release.
- Added pre-upgrade rollback snapshots covering the application, Command Center configuration/secrets, control-plane JSON state, SQLite databases, systemd units, and a Python package freeze. Recent successful snapshots are retained for explicit rollback.
- Added automatic rollback of the controller if target installation, migrations, health checks, or worker rollout fail.
- Added transactional worker rollout helpers. Updated workers retain their previous application until controller and cluster validation completes, then old worker copies are finalized.
- Added infrastructure reconciliation to the migration framework. The V5.1.1 monitoring repair migration is automatically applied when a cluster jumps from an affected earlier version with monitoring enabled.
- Added `windows/upgrade-command-center.ps1` so Windows users can upload a release ZIP and invoke the same controller upgrade engine with one PowerShell command.
- Added `/api/updates/plan` and an Upgrade Preview action in the dashboard. Dashboard package upgrades now use the same migration/snapshot/rollback engine as `./upgrade` and the Windows script.
- Added upgrade defaults to configuration schema 4, including snapshot retention and infrastructure/worker upgrade policy.
- Expanded regression coverage to 94 tests before final release validation.

# 5.1.1

- Fixed monitoring installation using a Grafana image tag that does not exist in the legacy `grafana/grafana-oss` repository. V5.1.1 uses the current `grafana/grafana:13.2.2` image.
- Monitoring now pulls controller images before replacing existing containers, so a stale/bad image reference cannot destroy a healthy Prometheus/Grafana deployment first.
- Prometheus and Grafana container creation is verified before Command Center marks the monitoring stack installed. Failed installs remain failed instead of recording containers that never existed.
- Start/Restart on the managed monitoring stack is now self-healing: missing exporters, Prometheus, or Grafana are reconciled/recreated instead of blindly calling `docker start` on absent containers.
- Stop/remove monitoring actions tolerate already-missing containers without surfacing Docker `No such container` errors.
- Health repair for a missing monitoring container now routes through the monitoring reconciler rather than trying to find a normal workload manifest.
- Grafana's provisioned Prometheus datasource now follows the configured Prometheus port instead of assuming 9090.
- Added monitoring lifecycle regressions; release suite now contains 87 tests.

# 5.1.0

- Added complete-model package installation for **Flux 2 Klein 4B** and **Flux 2 Klein Base 4B**. One action queues the diffusion model, Qwen 3 4B text encoder, and FLUX.2 VAE into their correct ComfyUI directories.
- Reworked Hugging Face repository installation so unknown/component repositories support multi-select batch queues. Operators can select several files once, preserve each detected role, and install the set on one or more Sparks without returning to search between files.
- Made the complete verified family package the primary action when a searched Hugging Face repository matches a known multi-part model. Raw repository files remain under Advanced.
- Added selected-component count and approximate download-size feedback to the batch installer.
- Added native FLUX.2 Klein runtime detection and Image Studio naming. Installed Klein parts are assembled into one **Flux 2 Klein 4B** engine rather than exposed as unrelated SafeTensor files.
- Added FLUX.2 Klein ComfyUI graph support using `UNETLoader`, `CLIPLoader` with Qwen 3 4B, `VAELoader`, `CFGGuider`, `Flux2Scheduler`, and `SamplerCustomAdvanced`; distilled and base variants receive family-appropriate step/CFG defaults.
- Kept `ae.safetensors`, VAE files, text-encoder shards, and other support components out of the primary image-engine list even when misplaced in a checkpoint directory.
- Corrected V5 Windows deployment helper labels/staging names and its post-install guidance for fresh installs versus existing-cluster upgrades.
- Expanded regression coverage to 84 tests before final release validation.

# 5.0.0

- Added Automation Engine 2.0 with per-step retry/backoff policies, persistent interval/cron/one-time schedules, starter workflows, and authenticated inbound webhook triggers.
- Added a durable Events & Alerts subsystem with event acknowledgement, delivery state, bounded retry, severity/event filtering, and email, Slack, Discord, and generic webhook channels.
- Added Universal Workload templates for GPU containers, JupyterLab, HTTP services, embeddings, reranking, speech-to-text, text-to-speech, and vision APIs.
- Expanded the stable API gateway with `/v1/embeddings`, `/v1/rerank`, `/v1/vision`, `/v1/audio/transcriptions`, and `/v1/audio/speech`, including per-workload route and health-path registration.
- Reworked Hugging Face image-model browsing so SafeTensor files are classified by actual component role rather than treated as checkpoints by extension.
- Added guided Required/Recommended/Optional/Advanced repository guidance and destination-folder information for model components.
- Added a verified **Flux 2 Dev** split-component bundle for DGX Spark using a diffusion model, Mistral text encoder, and VAE.
- Fixed the Image Maker failure where `ae.safetensors` could appear as a primary model and be sent to `CheckpointLoaderSimple`; autoencoders and other support components are now excluded from primary engine selection even when misplaced in the checkpoint directory.
- Added native FLUX.2 Image Studio execution with `UNETLoader`, `CLIPLoader`, `VAELoader`, `Flux2Scheduler`, `EmptyFlux2LatentImage`, `SamplerCustomAdvanced`, and optional `ReferenceLatent` image editing.
- Added dashboard pages/controls for workflow triggers, events/alerts, notification channels, universal templates, and richer universal service capability registration.
- Expanded regression coverage to 80 tests before final release validation.

# 4.8.0

- Combined the planned V4.6 Resource & Cluster Management, V4.7 Universal Workloads, and V4.8 Workflow Automation milestones into one release.
- Added durable cluster resource state with node drain/undrain controls and scheduler-visible memory, GPU, and host-port reservations.
- Placement now treats drained nodes, declared resource requirements, and port conflicts as hard eligibility constraints instead of advisory scoring only.
- Added a Resources dashboard with schedulable capacity, reservation ownership, published ports, and maintenance state across all Sparks.
- Added Universal Workloads for arbitrary Docker-compatible services and tools, including automatic placement, GPU enablement, memory/GPU reservations, port mappings, volume mounts, lifecycle management, and registry integration.
- Added preflight planning for universal containers so unschedulable workloads fail before image pull/container startup.
- Added persistent Workflow Automation backed by SQLite. Workflows can queue AI jobs, control managed workloads, deploy/remove universal workloads, insert delays, and pass step outputs to later steps with `{{steps.<id>.<field>}}` references.
- Workflow runs resume after controller restart. AI job steps checkpoint their underlying job ID so restart recovery reconnects to the existing queue item instead of creating a duplicate.
- Added workflow run history, current-step tracking, cancellation, continue-on-error semantics, and dashboard creation/edit/run controls.
- Added V4.8 APIs for resources, drain state, reservations, universal workload planning/deployment/removal, workflow definitions, and workflow runs.
- Added regression coverage for resource conflicts, drained-node placement, workflow output handoff, and the new API routes.

# 4.5.2

- Added a first-class **Guides & API** dashboard page for external desktop/software integration.
- Shows the stable Command Center gateway base URL, controller SSH tunnel, registered direct service endpoints, and service-specific tunnels.
- Added copy-ready curl, Python/OpenAI-client, and Windows PowerShell examples for model discovery, chat, image generation, and video jobs.
- Added official upstream documentation links for vLLM, vLLM-Omni, ComfyUI, and the OpenAI Python client.
- Added admin-only gateway API-key reveal/copy and key rotation controls. Secrets remain hidden during normal dashboard/API reads.
- Added endpoint reference for `/v1/models`, `/v1/chat/completions`, `/v1/images/generations`, and asynchronous video job routes.
- Clarified the difference between downloaded model files, managed serving workloads, the unified gateway, and raw/direct runtime APIs.
- Security guidance now explicitly recommends SSH/VPN/trusted-LAN access instead of exposing inference services directly to the public Internet.

# 4.5.1

- Fixed Hugging Face image asset downloads failing after a successful transfer when the newer `hf` CLI emitted human/ANSI status output on stdout.
- Image Model Manager now invokes `hf download ... --quiet` so command substitution receives only the resolved cache file path, which is the CLI mode Hugging Face documents for scripting.
- Added source-file existence verification before copying into the ComfyUI model directory.
- Disabled Hugging Face update/progress/color chatter inside the non-interactive download container to keep operation logs clean.
- Added a regression test for the exact FLUX install failure.

# 4.5.0

- Added verified image-model family bundles. Initial integrations: FLUX.1-dev and FLUX.1-schnell.
- Added gated-model preflight that probes real Hugging Face file access instead of trusting public repository metadata.
- Added a Settings → Hugging Face credential panel with validate/save/test/remove flows. Stored tokens are never returned to the browser.
- Image-model and generic model downloads now consume the configured Hugging Face credential; image-asset downloads pass the credential to the Spark over stdin rather than embedding it in the command line.
- FLUX.1 checkpoints are detected as a dedicated Image Studio engine and use a native ComfyUI FLUX graph with FluxGuidance, EmptySD3LatentImage, CFG 1, and family-appropriate step defaults.
- Verified family installation prepares/reuses ComfyUI, downloads every registered component, refreshes runtime model discovery, checks the required family execution nodes, and fails unless the model becomes Image Studio-ready.
- Unknown repositories remain available through Advanced asset installation, but no longer imply that a single downloaded file is a usable Image Studio model.
- Added DELETE job support for completed/failed/cancelled jobs, including generated output-file cleanup. Active jobs must be cancelled first.
- Added per-card Delete actions to Images, Video, History/Jobs and Clear failed controls to creative galleries.
- Added compatibility/error translation for common Hugging Face gated, token, rate-limit, and disk-space failures.

# 4.4.0

- Added a first-class Image Model Manager for Hugging Face/ComfyUI assets, including checkpoints, diffusion weights, text encoders, VAEs, LoRAs, embeddings, ControlNet models and upscalers.
- Added Hugging Face image-model search, repository file inspection, per-Spark installation, replication by installing on multiple Sparks, removal, and automatic Image Studio visibility for compatible single-file checkpoints.
- Added a Video Model Manager with one-click deployment for supported Wan 2.2 text-to-video and image-to-video services.
- Rebuilt Video into a full Video Studio with model/connection routing, T2V/I2V modes, source-image upload, negative prompts, resolution presets, frames, FPS, steps, dual Wan guidance, boundary ratio, flow shift, seed, frame interpolation and multi-job variations.
- Image-to-video now uploads the selected source image directly to the vLLM-Omni Videos API rather than requiring a public image URL.
- Video variations are independent scheduler jobs so multiple video workers can process them concurrently.
- Added Video runtime capability/default discovery and visible backend routing details.
- Video cancellation now makes a best-effort DELETE request for the remote asynchronous video job.
- Added reusable Video gallery settings and richer MP4 job metadata in the dashboard.

# 4.3.0

- Expanded Images into an Automatic1111-style Image Studio while keeping Command Center scheduling and Gateway/Direct routing.
- Added Qwen-Image-2.1 instruction editing with a source image and up to 10 reference images.
- Added classic img2img with denoising strength and resize/crop controls.
- Added browser-based inpaint masking with brush/erase/fill/clear controls and `VAEEncodeForInpaint`.
- Added outpainting with per-edge canvas expansion and feathering via `ImagePadForOutpaint`.
- Added Extras for core resize, installed ComfyUI AI upscale models, and optional sharpening.
- Added PNG Info and embedded DGXCC generation metadata so generated PNGs can restore supported prompts/settings.
- Added live runtime capability discovery for samplers, schedulers, LoRAs, upscalers, tiled VAE, inpaint, outpaint, and editor support.
- Added LoRA selection, tiled VAE, high-resolution second pass, batch size, prompt styles, expanded size presets, gallery send-to-editor actions, and image metadata inspection.
- Added private Workbench media storage with PNG/JPEG/WebP validation, owner checks, and a 32 MB per-upload limit.
- Image edit/inpaint/outpaint/upscale jobs remain persistent scheduler jobs and can be pinned to a Direct worker or routed through the normal image pool.

# 4.2.0

- Added the AI Workbench with dedicated Chat, Images, Video, Playground, and History views.
- Chat now streams OpenAI-compatible responses through the Command Center gateway or a directly pinned registered service.
- Added registry-driven model/service selectors that show backend, node, health, endpoint, and selected connection path rather than hard-coded model choices.
- Added persistent Chat conversations in `workbench.db`, with system presets, temperature/top-p/max-token controls, reasoning display, reopen/delete history, and two-model comparison.
- Added a full image prompt interface with presets, negative prompts, size/steps/guidance/seed controls, 1/2/4/8 variations, gallery/history, reuse/download/cancel actions, and two-model comparison.
- Image variations are submitted as independent jobs so a two-Spark image farm can process separate variations concurrently.
- Added a queue-backed Video workbench for T2V/I2V jobs with model/connection selection, presets, status, playback, and output download.
- Added an administrator API Playground for Gateway, Direct, and one-request Custom endpoints, with raw JSON, HTTP method/path control, status, timing, and response inspection. Custom endpoint keys are never persisted.
- Added Workbench History combining saved conversations and creative jobs.
- Added Gateway/Direct connection selection across Workbench pages and explicit route information for the selected model instance.
- Added model and explicit instance pinning to the gateway and scheduler.
- Added transparent `stream:true` chat proxying through `/v1/chat/completions`.
- Fixed a pre-existing `job_queue.run_one()` failure caused by referencing an undefined `cfg` variable.
- Added Workbench scheduler metadata cleanup so internal routing fields are never forwarded to model APIs.
- Added regression coverage for Workbench catalog/history/routing, custom endpoint validation, image variation fan-out, direct instance pinning, gateway model selection, and Chat compare routing.
- Release test suite now contains 35 passing unit/regression tests before hardware smoke testing.

# 4.1.3

- Fixed the Workloads page treating guided NVIDIA playbook recipes as if they were running deployable services.
- Playbook records now report `PREPARED` rather than remaining indefinitely at `RECORDED`.
- Guided recipes are separated from managed services in the dashboard and no longer expose invalid Start/Stop/Restart controls.
- Playbook catalog cards now say `Prepare recipe`, clearly explain that no service is started, and use the manifest summary instead of the generic fallback text.
- Deployable native services are sorted ahead of guided recipes, with recommended services first.
- Workload operations now distinguish recipe preparation from service installation and no longer claim a playbook workload has started or has a verified endpoint.
- Added regression coverage for guided recipe status/action semantics and retained the early-V4 container compatibility tests.

# 4.1.2

- Fixed the Workloads dashboard returning HTTP 500 when an early V4 monitoring record stores `containers` as strings instead of `{node,name}` objects.
- Added a shared compatibility adapter for current, early-V4, and legacy container record shapes.
- Workload status, control/remove, logs, health, replacement planning, rollback, and job placement now consume canonical container records.
- A malformed installation record can no longer take down the entire `/api/workloads` response; it is isolated to a degraded row.
- The Workloads UI now renders the catalog independently from running-service status, so one failing status request cannot leave the catalog stuck on its loading skeleton.
- Added regression coverage for the exact early-V4 monitoring record shape that triggered this failure.

# 4.1.1

- Fixed dashboard and API gateway restart loops after upgrading from an early V4 configuration that had persisted a LAN bind such as `0.0.0.0` without TLS.
- Stale unapproved insecure `web.host` and `gateway.host` values now migrate to `127.0.0.1`, matching the documented SSH/NVIDIA Sync tunnel workflow.
- Explicit HTTPS bindings and explicitly enabled isolated-LAN insecure bindings remain unchanged.
- The installer persists the normalized settings before systemd services are restarted, so the dashboard no longer enters an auto-restart loop during upgrade.
- Added regression coverage for stale LAN binding migration and preservation of explicit secure/override settings.

# 4.1.0

- Repaired the V4 dashboard package/version mismatch and standardized the release as 4.1.2.
- Fixed fresh-install API gateway authentication so a strong key is always generated, while preserving imported v1/v2 keys for existing OpenCode clients.
- Gateway authorization now fails closed if the key store is damaged or missing.
- Added a native ComfyUI adapter for Qwen-Image-2.1 so the V4 Image queue and `/v1/images/generations` gateway work with the supported ComfyUI image-farm backend.
- Added native ComfyUI health checks via `/object_info`, job polling via `/history/{prompt_id}`, and result retrieval via `/view`.
- Enabled conservative auto-prepare of Qwen-Image-2.1 ComfyUI workers for queued image jobs.
- Fixed profile availability reasons in the dashboard, model-transfer handling on single-node clusters, and non-admin user controls.
- Serialized background dashboard refreshes to prevent overlapping status/job fetches.
- Corrected the update panel wording to match the controller-first update implementation.
- New native registry records now identify themselves as V4 rather than v3.

# 4.0.0

- Reframed Command Center as a resource- and job-oriented multi-Spark control plane.
- Added persistent LLM, image, and video scheduling with explainable automatic placement.
- Added a restart-safe operations queue so long web actions no longer block request handling.
- Added worker reconciliation, runtime-readiness checks, failed-job requeue, and worker repair.
- Added topology validation for single, direct pair, ring, and switched clusters.
- Added model routing advice, automatic download placement, replication, verified movement, and safe removal.
- Added named viewer/operator/admin accounts, CSRF-protected sessions, and per-user active-job quotas.
- Added a unified authenticated API gateway on port 8788 for chat, image, and asynchronous video routes.
- Rebuilt the dashboard around cluster resources, AI queues, live operations, infrastructure, benchmarks, and administration.
- Added native presets for Qwen3.6, Qwen3.8, Nemotron Nano and Super, Llama 3.3, gpt-oss 20B, and Qwen3 8B.
- Added official guided catalogs for SGLang, llama.cpp, NVIDIA NIM, and three creative tiers.
- Hardened installation with preflight checks, exact Python dependencies, staged doctor validation, atomic activation, and rollback.
- Hardened updates with HTTPS/checksum requirements, safe ZIP extraction, staged validation, coordinated workers, and rollback.
- Added a Windows upload/install companion, regression tests, and GitHub Actions release checks.

# 3.4.5

- Fixed the Qwen-Image-2.1 ComfyUI repair loop on DGX Spark.
- Root cause: NVIDIA's current `nvidia/playbook-comfyui/assets/Dockerfile` pins ComfyUI to `v0.33.2`; rebuilding it cannot add the newer native `TextEncodeQwenImage21` node.
- Command Center now keeps NVIDIA's Spark/ARM64/NGC image as the hardware-specific base and overlays an exact verified current upstream ComfyUI Git SHA.
- The source SHA, built image, and running `/object_info` are all verified before model installation continues.
- If the source contains the node but runtime registration fails, recent ComfyUI startup logs are printed.
- Rollback now restores only workloads that were actually running before the transition, so stale registry records do not resurrect workloads on previously idle Sparks.

# 3.4.4

- Repairs registry records created by or carried forward from older v3 builds before workloads are committed or rolled back.
- Quarantines malformed legacy installation/model metadata instead of crashing on `.get()`.
- Preserves a one-time `state.pre-v3.4.4.json` backup before registry self-healing.
- Rollback can no longer hide the original deployment error; rollback failures are reported separately.
- Qwen-Image ComfyUI deployment now reports each required model asset as present/downloading/ready.
- Adds defensive handling for malformed workload/model records throughout profile rollback and model-library paths.

# 3.4.3

- Fixed official Qwen-Image-2.1 workflow showing `TextEncodeQwenImage21` as an unknown/missing node when an older cached ComfyUI image was reused.
- Qwen-Image ComfyUI deployment now verifies the native node through ComfyUI `/object_info` and automatically rebuilds the current ComfyUI image if necessary.
- Rebuild uses `--pull --no-cache` so the ComfyUI clone layer cannot remain stale.
- Qwen-Image install now downloads the exact model variants referenced by the current official templates: INT8 ConvRot diffusion model and text encoder, BF16 VAE.
- Added post-download file validation and post-restart native-node verification before a Qwen image worker can report ready.
- Added compatibility with both `nvidia/playbook-comfyui` and the newer `nvidia/station-comfyui` NVIDIA playbook directory layouts.

# 3.4.2

- Fixed Qwen-Image-2.1 profile failure when the installed vLLM-Omni nightly lacks `QwenImage21Pipeline`.
- Two-Spark Image Farm now deploys Qwen-Image-2.1 through ComfyUI on both Sparks.
- Added vLLM-Omni registry preflight so unsupported image runtimes fail immediately instead of waiting for the health timeout.
- Marked the Qwen-Image-2.1 vLLM-Omni API workload as candidate until the runtime capability test passes.
- Preserves downloaded model caches during the transition.

# Changelog

## 3.4.1

- Fixed image/video farm profiles starting nodes serially. Independent Spark workloads now begin in parallel.
- Added live startup diagnostics every 30 seconds for vLLM-Omni and vLLM, including Hugging Face cache size, useful model/container log state, and container resource use.
- Improved first-launch messaging so large Qwen-Image/Wan downloads no longer look frozen.
- Added thread-safe registry writes for concurrent independent-node profile deployment.
- Kept the 45-minute health timeout and rollback behavior, but timeout failures now include a larger final log excerpt.

## 3.4.0

- Removed active workload dependence on the v2.1 compatibility launcher.
- Added native distributed Ray/vLLM and two-Spark TensorRT-LLM orchestration.
- Added transactional profile deployment with rollback.
- Added resource/install planning before workload changes.
- Expanded the web dashboard into a workload/profile/model/job/health control surface.
- Added cluster Model Library with size, ownership, last-use metadata, copy and removal operations.
- Added model prefetch/download from the controller.
- Added health scans and repair actions.
- Added persistent concurrent image/video job scheduling with automatic idle-node placement.
- Stabilized the creative job queue API with both module-level and `JobQueue` facade interfaces, and added release regression coverage for submit/list/cancel/scheduler behavior.
- Added 3+ Spark balanced/fabric-aware profile behavior and TP=4 path for compatible four-node clusters.
- Added controller update staging, validation, rollback and worker propagation.
- Added improved upstream model discovery and compatibility estimates.
- Added configuration/registry/model-inventory backups and restore.
- Added paired-worker replacement and workload restoration.
- Migrated v1/v2 secrets to the v3 private secrets store so the old config can be retired.
