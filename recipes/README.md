# Two-Spark model launchers

Three scripts for a pair of DGX Sparks joined by one QSFP cable (same port on both).
Keep them in one folder on **one** Spark, the head, and run them there as your normal
user. Each sets up SSH and the link by itself, asks before it uses sudo, and serves an
API-key-protected, OpenAI-compatible API on port 8000. Only one runs at a time.

| Script | Models | First step |
|---|---|---|
| `qwen-spark` | Qwen3.8-Flash-Next | `./qwen-spark` |
| `flare-pair` | Qwen4-35B-A3B, Muse Glimmer 1.5 | `./flare-pair setup qwen4`, then `start qwen4` |
| `mia-pair` | DeepSeek V4.1 Flash 1214, GLM 5.3 Flash | `./mia-pair setup`, then `start glm` |

`SCRIPT help` lists the rest: `stop`, `status`, `logs`, `test`, and
`qwen-spark clients` for Claude Code, Codex, OpenCode and Aider settings.
Run first installs inside `tmux`; an interrupted one resumes when run again.

Free disk for a first start (head / worker): Qwen3.8 232 / 164 GB, Qwen 4 60 GB and
Muse 35 GB on the head, GLM 220 / 220 GB, DeepSeek 600 / 300 GB.

## Good to know

- `flare-pair` runs packages prepared and signed by third parties, with GPU code in
  them. Setup shows the publisher and key, and you accept by typing the name.
- GLM starts with its own drafter. `DRAFTER=dflash2 ./mia-pair start glm` is faster,
  and licensed for non-commercial use only.
- DeepSeek leaves about 8 to 11 GB of memory free per Spark. Run nothing beside it. Its
  authors also match the GPU clocks: `sudo nvidia-smi -lgc 0,2200` on both.
- Port 8000 listens on every interface. Keep it off untrusted networks.

## What they change

- `~/.config/{qwen-spark,flare-pair,mia-pair}`, with an SSH key authorized on the worker
- Where needed: the `docker` group (root-level access), the NVIDIA device list, link
  addresses and MTU, and a firewall rule for the link
- User services: a watchdog (`qwen-spark`), the server itself (`flare-pair`)
- `mia-pair` adds one `Include` line to `~/.ssh/config`

The scripts are Apache-2.0. Recipes, engines and models keep their own licenses.
