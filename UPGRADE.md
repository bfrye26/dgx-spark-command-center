# DGX Spark Command Center V5.2 Upgrade Guide

V5.2 separates **first installation** from **upgrades**.

- New controller: run `./install.sh`.
- Existing Command Center controller: run `./upgrade`.
- Windows-managed existing controller: use `windows/upgrade-command-center.ps1`.

## Linux/controller upgrade

Extract the release without replacing the installed application manually:

```bash
unzip -o dgx-spark-command-center-v5.3.0.zip
cd dgx-spark-command-center-v5.3.0
./upgrade --check
./upgrade
```

The check shows the installed version, target version, node count, worker count and migration chain. It does not change the installed application.

A normal upgrade performs these stages:

1. Validate the package and upgrade direction.
2. Check Python, Docker, NVIDIA driver access, SSH/systemd and available disk space.
3. Snapshot the current Command Center application, configuration, secrets, control-plane databases, state files and systemd units.
4. Stage and activate the target controller application.
5. Install/validate the release Python dependencies.
6. Run all required migrations in version order.
7. Reconcile infrastructure requested by those migrations.
8. Restart and validate the controller.
9. Upgrade paired worker Sparks while retaining their previous application.
10. Re-run controller health validation and verify target versions.
11. Finalize the worker rollout and retain the controller rollback snapshot according to snapshot-retention settings.

Model caches, model files and AI workload containers are preserved.

## Upgrade options

```bash
./upgrade --check
./upgrade --yes
./upgrade --controller-only
./upgrade --repair
./upgrade --rollback
```

`--repair` reapplies the current release and all applicable reconciliation migrations. It is useful when an infrastructure component such as monitoring is missing or damaged.

`--rollback` restores the most recent retained pre-upgrade snapshot. This includes the old application, configuration, secrets and control-plane databases. Models and workload containers are left untouched.

`--allow-downgrade` exists for advanced recovery only. A normal upgrade refuses to install an older package over a newer controller.

## Windows PowerShell upgrade

From the extracted V5.2 package on Windows:

```powershell
.\windows\upgrade-command-center.ps1 `
  -Package .\dgx-spark-command-center-v5.3.0.zip `
  -Controller 192.168.1.100 `
  -UserName YOUR_USERNAME
```

Preview without changing the cluster:

```powershell
.\windows\upgrade-command-center.ps1 `
  -Package .\dgx-spark-command-center-v5.3.0.zip `
  -Controller 192.168.1.100 `
  -UserName YOUR_USERNAME `
  -Check
```

Controller-only upgrade:

```powershell
.\windows\upgrade-command-center.ps1 `
  -Package .\dgx-spark-command-center-v5.3.0.zip `
  -Controller 192.168.1.100 `
  -UserName YOUR_USERNAME `
  -ControllerOnly
```

Rollback from Windows does not require a release ZIP:

```powershell
.\windows\upgrade-command-center.ps1 `
  -Controller 192.168.1.100 `
  -UserName YOUR_USERNAME `
  -Rollback
```

## Dashboard upgrades

The **Updates** page uses the same backend upgrade engine.

1. Enter an HTTPS release URL or a local ZIP path on the controller.
2. For an HTTPS release, enter its SHA-256 checksum.
3. Click **Preview upgrade**.
4. Review the detected version path and migration list.
5. Queue the upgrade.

The dashboard operation writes its completion state before scheduling the dashboard/gateway restart, avoiding a false failed operation caused by the web process restarting itself.

## Migration model

Migrations are idempotent and version ordered. V5.2 stores applied migration records in:

```text
~/.local/share/dgx-spark-command-center/migration-state.json
```

A direct jump, for example 4.8.0 to 5.2.0, runs every required migration between those versions. Upgrading from 5.1.1 to 5.2.0 runs only the V5.2 migration.

## Rollback snapshots

Snapshots live under:

```text
~/.local/share/dgx-spark-command-center/upgrade-snapshots/
```

V5.2 retains three by default. The value is controlled by `upgrades.keep_snapshots` in Command Center configuration.

> **V5.2.1 confirmation behaviour:** `./upgrade` prompts only when attached to an interactive terminal. For SSH automation, redirected stdin, CI, or Windows-driven unattended upgrades, use `./upgrade --yes`. Running a package whose version already matches the installed version is a no-op; use `./upgrade --repair` to intentionally reapply the current release.
