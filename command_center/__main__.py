from __future__ import annotations
import argparse
import json
import subprocess
import sys

from . import __version__
from .config import load_config, save_config, load_secrets
from .discovery import discover_models, discover_nvidia_playbooks
from .executor import Node
from .inventory import collect_cluster
from .manifests import Catalog
from .monitoring import install_exporters, install_controller, remove_monitoring
from .models import cached_models
from .paths import SECRETS_FILE
from .recommend import INTENTS, recommendations
from .registry import Registry
from .setup_wizard import setup_wizard
from .util import choose, human_bytes, yes_no
from .workloads import WorkloadManager
from .profiles import profile_plan
from .pairing import controller_flow, worker_flow, inspect_flow, verify_flow
from .workers import bootstrap_all, update_all, worker_status_table, uninstall_worker, worker_nodes
from .profile_deployer import is_automatic, deploy_profile, transition_plan
from .planner import plan_install
from .model_library import library as model_library, remove_model as library_remove_model, replicate_model
from .health import scan as health_scan, repair as health_repair
from .job_queue import submit as job_submit, list_jobs, cancel as job_cancel, run_one as job_run_one
from .backup import create_backup, inspect_backup, restore_backup
from .update_manager import dependency_updates, command_center_check, plan_package, apply_package
from .replacement import replacement_plan, replace_worker
from .legacy_migration import (
    scan_cluster as legacy_scan_cluster,
    adopt as legacy_adopt_scan,
    list_adopted as legacy_list_adopted,
    remove_asset as legacy_remove_asset,
    remove_all_safe as legacy_remove_all_safe,
    flattened as legacy_flattened,
)

def nodes(cfg):
    user = cfg["cluster"].get("ssh_user", "")
    return [Node.from_dict(n, user) for n in cfg["cluster"].get("nodes", [])]

def controller(cfg):
    nds = nodes(cfg)
    name = cfg["cluster"].get("controller")
    return next((n for n in nds if n.name == name), nds[0] if nds else None)

def print_status():
    cfg = load_config()
    nds = nodes(cfg)
    if not nds:
        print("No cluster configured. Run: dgx-spark setup")
        return
    reg = Registry()
    print(f"\n{cfg['cluster']['name']} | {len(nds)} Spark(s) | topology={cfg['cluster']['topology']} | profile={reg.state.get('active_profile') or 'none'}")
    print("-" * 100)
    for s in collect_cluster(nds):
        reach = "UP" if s.get("reachable") else "DOWN"
        gpu = s.get("gpu") or {}
        mem = s.get("memory") or {}
        disk = s.get("disk") or {}
        gpu_s = f"{gpu.get('utilization_pct','?')}% {gpu.get('temperature_c','?')}C" if gpu else "n/a"
        mem_s = f"{human_bytes(mem.get('used'))} / {human_bytes(mem.get('total'))}" if mem.get("total") else "n/a"
        disk_s = f"{human_bytes(disk.get('used'))} / {human_bytes(disk.get('total'))}" if disk.get("total") else "n/a"
        print(f"{s.get('name','?'):<20} {reach:<5} GPU {gpu_s:<16} RAM {mem_s:<24} Disk {disk_s}")
        running = [c["name"] for c in s.get("containers", [])]
        if running:
            print("   containers:", ", ".join(running))
    print()

def browse_workloads():
    cat = Catalog()
    cfg = load_config()
    items = cat.eligible_workloads(len(cfg["cluster"].get("nodes", [])) or 1)
    print("\nWorkload catalog")
    for i, w in enumerate(items, 1):
        print(f"{i:>2}) [{w.get('maturity','?'):<11}] {w['name']}")
        print(f"    {w.get('summary','')}")
    raw = input("Select number to install/open, or Enter to return: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(items):
        install_workload(items[int(raw)-1]["id"])

def managed_workloads_menu():
    cfg = load_config()
    wm = WorkloadManager(cfg, Registry())
    while True:
        items = wm.installed_status()
        print("\nManaged workloads")
        print("=" * 88)
        if not items:
            print("No V4-managed/adopted workloads are recorded.")
            input("Press Enter to return: ")
            return
        for i, item in enumerate(items, 1):
            rec = item["record"]
            wid = rec.get("workload_id") or item["id"]
            print(f"{i:>2}) {wid}  [{item['id']}]")
            if item["containers"]:
                for c in item["containers"]:
                    print(f"    {c['node']}: {c['name']} - {c['status']}")
            elif rec.get("type") == "legacy_adopted_workload":
                print("    adopted legacy workload")
            else:
                print("    no managed container status")
        print("B) Back")
        raw = input("Choose a workload: ").strip()
        if raw.lower() == "b" or raw == "":
            return
        if not raw.isdigit() or not (1 <= int(raw) <= len(items)):
            print("Invalid choice.")
            continue
        item = items[int(raw)-1]
        key = item["id"]
        print("\n1) Start")
        print("2) Stop")
        print("3) Restart")
        print("4) Remove workload container(s), keep models")
        print("5) Back")
        action = input("Choose: ").strip()
        try:
            if action == "1":
                for msg in wm.control(key, "start"): print(msg)
            elif action == "2":
                for msg in wm.control(key, "stop"): print(msg)
            elif action == "3":
                for msg in wm.control(key, "restart"): print(msg)
            elif action == "4":
                if yes_no("Remove this workload instance? Models will be kept.", False):
                    for msg in wm.remove_instance(key, False): print(msg)
            elif action == "5":
                continue
        except Exception as exc:
            print("Action failed:", exc)
        input("\nPress Enter to continue: ")


def workloads_menu():
    while True:
        print("\nWorkloads")
        print("1) Browse / install workload")
        print("2) Manage installed workloads")
        print("3) Back")
        c = input("Choose: ").strip()
        if c == "1":
            browse_workloads()
        elif c == "2":
            managed_workloads_menu()
        elif c == "3":
            return


def nodes_menu():
    while True:
        print("\nNodes / Worker Management")
        print("1) Worker status")
        print("2) Bootstrap/install Command Center on all workers")
        print("3) Update all workers to this controller version")
        print("4) Repair/reinstall all worker runtimes")
        print("5) Remove Command Center worker software from one worker")
        print("6) Back")
        c = input("Choose: ").strip()
        if c == "1":
            worker_status_table()
            input("Press Enter to continue: ")
        elif c == "2":
            bootstrap_all(force=False, verbose=True)
            input("Press Enter to continue: ")
        elif c == "3":
            update_all()
            input("Press Enter to continue: ")
        elif c == "4":
            bootstrap_all(force=True, verbose=True)
            input("Press Enter to continue: ")
        elif c == "5":
            cfg = load_config()
            ws = worker_nodes(cfg)
            if not ws:
                print("No workers configured.")
                continue
            for i, node in enumerate(ws, 1):
                print(f"{i}) {node.name} ({node.management_ip})")
            raw = input("Worker number, or Enter to cancel: ").strip()
            if raw.isdigit() and 1 <= int(raw) <= len(ws):
                node = ws[int(raw)-1]
                if yes_no(f"Remove Command Center worker software from {node.name}? AI models/workloads are kept.", False):
                    try:
                        uninstall_worker(node)
                        print(f"{node.name}: worker software removed.")
                    except Exception as exc:
                        print("Removal failed:", exc)
            input("Press Enter to continue: ")
        elif c == "6":
            return


def wizard():
    cfg = load_config()
    if not cfg["cluster"].get("nodes"):
        cfg = setup_wizard()
    cat = Catalog()
    print("\nWhat would you like to do?")
    for k, (_, label) in INTENTS.items():
        print(f"  {k}) {label}")
    print("  13) Browse everything")
    ans = input("Choose: ").strip()
    if ans == "13":
        browse_workloads()
        return
    if ans not in INTENTS:
        print("Invalid choice.")
        return

    intent, label = INTENTS[ans]
    interface = "both"
    if intent in {"chat","coding","image_generation","image_editing","video_t2v","video_i2v","vision"}:
        c = choose("Preferred interface?", [("1","API"),("2","GUI"),("3","Both")], "3")
        interface = {"1":"api","2":"gui","3":"both"}[c]

    recs = recommendations(cat, intent, len(cfg["cluster"]["nodes"]), interface)
    print(f"\nRecommended for: {label}")
    if not recs:
        print("No built-in recipe matches this exact setup yet.")
        return

    for i, w in enumerate(recs[:8], 1):
        print(f"\n  {i}) {w['name']}")
        print(f"     maturity: {w.get('maturity')} | backend: {', '.join(w.get('backends', []))}")
        print(f"     nodes: {w.get('min_sparks',1)}+ | interfaces: {', '.join(w.get('interfaces', []))}")
        print(f"     {w.get('summary','')}")

    raw = input("\nInstall/open one of these recipes? Number, or Enter to cancel: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= min(8, len(recs)):
        install_workload(recs[int(raw)-1]["id"])

def install_workload(ident):
    cfg = load_config()
    cat = Catalog()
    m = cat.workloads.get(ident)
    if not m:
        print(f"Unknown workload: {ident}")
        return

    print(json.dumps({
        "name": m["name"],
        "maturity": m.get("maturity"),
        "backends": m.get("backends"),
        "models": m.get("models"),
        "notes": m.get("notes", []),
    }, indent=2))

    if m.get("maturity") in {"candidate","experimental"} and not cfg["preferences"].get("allow_experimental"):
        if not yes_no("This is not a verified recipe. Continue experimentally?", False):
            return

    node_name = None
    if len(cfg["cluster"].get("nodes", [])) > 1 and int(m.get("min_sparks", 1)) == 1:
        options = [(str(i+1), n["name"]) for i, n in enumerate(cfg["cluster"]["nodes"])]
        sel = choose("Which Spark should host this workload?", options, "1")
        node_name = cfg["cluster"]["nodes"][int(sel)-1]["name"]

    # Show a concrete placement/resource plan before changing the node.
    if node_name:
        target_node = next(Node.from_dict(n, cfg["cluster"].get("ssh_user", "")) for n in cfg["cluster"]["nodes"] if n.get("name") == node_name)
        pinfo = plan_install(m, target_node, cluster_size=len(cfg["cluster"].get("nodes", [])))
        print("\nInstallation plan")
        print(json.dumps(pinfo.to_dict(), indent=2))
        if not pinfo.ok and not yes_no("Planner found blockers/warnings. Continue anyway?", False):
            return
    else:
        print("\nDistributed workload will use the required compatible nodes in this cluster.")
    if not yes_no("Proceed?", True):
        return
    try:
        result = WorkloadManager(cfg, Registry()).install(m, node_name, replace=False)
        if isinstance(result, list):
            for x in result:
                if x:
                    print(x)
    except Exception as e:
        print(f"Install failed: {e}")

def remove_workload(ident):
    cfg = load_config()
    cat = Catalog()
    m = cat.workloads.get(ident)
    if not m:
        print("Unknown workload.")
        return
    remove_models = yes_no("Also remove unshared model files owned by this workload?", False)
    for x in WorkloadManager(cfg, Registry()).remove(m, remove_models):
        print(x)

def monitoring_install():
    cfg = load_config()
    nds = nodes(cfg)
    ctrl = controller(cfg)
    if not nds or not ctrl:
        print("Run setup first.")
        return
    print("Installing GPU/system exporters on each reachable Spark...")
    for m in install_exporters(nds, cfg):
        print(" ", m)
    print("Installing Prometheus + Grafana on controller...")
    sec = load_secrets()
    try:
        controller_messages = install_controller(nds, cfg, sec, ctrl)
    except Exception as exc:
        cfg["monitoring"]["enabled"] = False
        save_config(cfg)
        print(f"  Monitoring install failed: {exc}")
        print("  The stack was not marked healthy. Fix the reported issue and run: dgx-spark monitoring install")
        return
    for m in controller_messages:
        print(" ", m)
    cfg["monitoring"]["enabled"] = True
    save_config(cfg)
    containers = [
        {"node": n.name, "name": name}
        for n in nds
        for name in ("dgx-dcgm-exporter", "dgx-node-exporter")
    ]
    containers.extend([
        {"node": ctrl.name, "name": "dgx-prometheus"},
        {"node": ctrl.name, "name": "dgx-grafana"},
    ])
    Registry().install("monitoring-stack", {
        "type": "monitoring",
        "node": ctrl.name,
        "nodes": [n.name for n in nds],
        "containers": containers,
    })
    print("\nGrafana is localhost-only by default.")
    print(f"Windows tunnel: ssh -L {cfg['monitoring']['grafana_port']}:localhost:{cfg['monitoring']['grafana_port']} {cfg['cluster']['ssh_user']}@{ctrl.management_ip}")
    print(f"Then open http://localhost:{cfg['monitoring']['grafana_port']}")
    print("Grafana username: admin")
    print("Grafana password is stored in:", SECRETS_FILE)

def monitoring_remove():
    cfg = load_config()
    nds = nodes(cfg)
    ctrl = controller(cfg)
    if not ctrl:
        return
    for m in remove_monitoring(nds, ctrl):
        print(m)
    cfg["monitoring"]["enabled"] = False
    save_config(cfg)
    Registry().remove("monitoring-stack")

def model_check():
    cat = Catalog()
    known = set()
    for w in cat.workloads.values():
        known.update(w.get("models", []))
    cfg = load_config()
    cluster_count = len(cfg["cluster"].get("nodes", [])) or 1
    print(f"Checking Hugging Face for recent model candidates against this {cluster_count}-Spark setup...\n")
    for m in discover_models()[:40]:
        classification = "known" if m["id"] in known else "candidate"
        size = human_bytes(m.get("size_bytes")) if m.get("size_bytes") else "unknown size"
        sparks = m.get("estimated_sparks") or "?"
        fit = "unknown" if sparks == "?" else ("possible by size estimate" if int(sparks) <= cluster_count else "larger than current cluster estimate")
        print(f"[{classification:<9}] {m['id']}")
        print(f"    updated={m.get('lastModified')} pipeline={m.get('pipeline_tag')} size={size} estimated_sparks={sparks} ({fit})")
        print(f"    backend hints: {', '.join(m.get('backend_hints') or [])}")
        if m.get("quantization"):
            print(f"    quantization: {', '.join(m['quantization'])}")
    print("\nCandidate means discovered upstream and evaluated heuristically, not validated on your Spark topology.")


def model_library_menu():
    while True:
        rows = model_library()
        print("\nModel Library")
        print("=" * 100)
        if not rows:
            print("No Hugging Face model caches found on reachable Sparks.")
        for i, row in enumerate(rows, 1):
            print(
                f"{i:>2}) {row['id']:<46} {row['node']:<18} "
                f"{human_bytes(row.get('size_bytes')):<12} "
                f"{'RUNNING' if row.get('running') else 'cached':<8} "
                f"owners={len(row.get('owners') or [])}"
            )
        print("\n1) Copy/replicate a model to another Spark")
        print("2) Remove a model cache")
        print("3) Refresh")
        print("4) Back")
        action = input("Choose: ").strip()
        if action == "4":
            return
        if action == "3":
            continue
        if not rows:
            continue
        if action == "1":
            raw = input("Model number to copy: ").strip()
            if not raw.isdigit() or not (1 <= int(raw) <= len(rows)):
                continue
            row = rows[int(raw)-1]
            cfg = load_config()
            targets = [n.get("name") for n in cfg["cluster"].get("nodes", []) if n.get("name") != row["node"]]
            if not targets:
                print("No other Spark is configured.")
                continue
            for i, name in enumerate(targets, 1):
                print(f"{i}) {name}")
            t = input("Target number: ").strip()
            if t.isdigit() and 1 <= int(t) <= len(targets):
                try:
                    print(replicate_model(row["node"], targets[int(t)-1], row["id"]))
                except Exception as exc:
                    print("Copy failed:", exc)
        elif action == "2":
            raw = input("Model number to remove: ").strip()
            if not raw.isdigit() or not (1 <= int(raw) <= len(rows)):
                continue
            row = rows[int(raw)-1]
            force = False
            if row.get("running") or row.get("owners"):
                phrase = input("Model appears in use. Type REMOVE MODEL to force deletion: ").strip()
                force = phrase == "REMOVE MODEL"
                if not force:
                    print("Cancelled.")
                    continue
            elif not yes_no(f"Remove {row['id']} from {row['node']}?", False):
                continue
            try:
                print(library_remove_model(row["node"], row["id"], force=force))
            except Exception as exc:
                print("Removal failed:", exc)


def health_menu():
    while True:
        findings = health_scan()
        print("\nCluster Health")
        print("=" * 100)
        for i, f in enumerate(findings, 1):
            print(f"{i:>2}) [{f['severity'].upper():<8}] {f['scope']:<24} {f['code']:<20} {f['message']}")
        print("\n1) Repair a finding")
        print("2) Refresh")
        print("3) Back")
        action = input("Choose: ").strip()
        if action == "3":
            return
        if action == "2":
            continue
        if action == "1":
            raw = input("Finding number: ").strip()
            if not raw.isdigit() or not (1 <= int(raw) <= len(findings)):
                continue
            f = findings[int(raw)-1]
            if f.get("severity") == "ok" or not f.get("repair"):
                print("No automated repair is needed/available for this finding.")
                continue
            if yes_no(f"Run repair '{f['repair']}' for {f['scope']}?", True):
                try:
                    for msg in health_repair(f["repair"], f["scope"]):
                        print(msg)
                except Exception as exc:
                    print("Repair failed:", exc)
            input("Press Enter to continue: ")


def jobs_menu():
    while True:
        jobs = list_jobs(50)
        print("\nCreative Job Queue")
        print("=" * 100)
        if not jobs:
            print("No queued jobs.")
        for i, job in enumerate(jobs, 1):
            print(f"{i:>2}) {job['id']:<22} {job['kind']:<10} {job['status']:<12} node={job.get('node') or '-'}")
            if job.get("output_path"):
                print(f"    output: {job['output_path']}")
            if job.get("error"):
                print(f"    error: {job['error']}")
        print("\n1) Submit image job")
        print("2) Submit text-to-video job")
        print("3) Submit image-to-video job")
        print("4) Run scheduler once now")
        print("5) Cancel a job")
        print("6) Back")
        action = input("Choose: ").strip()
        if action == "6":
            return
        if action in {"1", "2", "3"}:
            kind = {"1":"image","2":"video_t2v","3":"video_i2v"}[action]
            prompt = input("Prompt: ").strip()
            if not prompt:
                continue
            params = {}
            if kind == "image":
                params["size"] = input("Size [1024x1024]: ").strip() or "1024x1024"
            else:
                params["size"] = input("Size [1280x720]: ").strip() or "1280x720"
                seconds = input("Seconds [5]: ").strip() or "5"
                params["seconds"] = seconds
            auto = yes_no("If no compatible worker is running, let Command Center prepare an idle Spark?", True)
            job = job_submit(kind, prompt, params, auto_prepare=auto)
            print("Submitted", job["id"])
        elif action == "4":
            print("Processed a job." if job_run_one() else "No runnable queued job right now.")
        elif action == "5":
            raw = input("Job number: ").strip()
            if raw.isdigit() and 1 <= int(raw) <= len(jobs):
                try:
                    print(job_cancel(jobs[int(raw)-1]["id"]))
                except Exception as exc:
                    print("Cancel failed:", exc)


def backup_menu():
    while True:
        print("\nBackup / Restore")
        print("1) Create configuration backup")
        print("2) Inspect a backup")
        print("3) Restore a backup")
        print("4) Back")
        action = input("Choose: ").strip()
        if action == "4":
            return
        if action == "1":
            print("Created:", create_backup())
        elif action == "2":
            path = input("Backup path: ").strip()
            try:
                print(json.dumps(inspect_backup(path), indent=2))
            except Exception as exc:
                print("Inspect failed:", exc)
        elif action == "3":
            path = input("Backup path: ").strip()
            if yes_no("Restore cluster configuration and registry? Secret values are not in the backup.", False):
                try:
                    print(restore_backup(path))
                except Exception as exc:
                    print("Restore failed:", exc)


def update_menu():
    while True:
        print("\nUpdates")
        print("1) Check Command Center release feed")
        print("2) Check upstream backend/project releases")
        print("3) Apply Command Center ZIP/URL and update workers")
        print("4) Update workers only")
        print("5) Back")
        action = input("Choose: ").strip()
        if action == "5":
            return
        if action == "1":
            print(json.dumps(command_center_check(), indent=2))
        elif action == "2":
            for item in dependency_updates():
                print(json.dumps(item, indent=2))
        elif action == "3":
            source = input("Local ZIP path or HTTPS URL: ").strip()
            if source and yes_no("Apply package with rollback and then update all workers?", True):
                try:
                    print(json.dumps(apply_package(source, update_workers=True), indent=2))
                except Exception as exc:
                    print("Update failed and previous controller app was restored:", exc)
        elif action == "4":
            update_all()


def replacement_menu():
    cfg = load_config()
    names = [n.get("name") for n in cfg["cluster"].get("nodes", []) if n.get("name")]
    if len(names) < 2:
        print("Pair the replacement Spark first, then return here.")
        return
    print("\nWorker replacement")
    print("The replacement Spark must already be paired into the cluster.")
    for i, name in enumerate(names, 1):
        print(f"{i}) {name}")
    old = input("Old worker number: ").strip()
    new = input("Replacement worker number: ").strip()
    if not (old.isdigit() and new.isdigit() and 1 <= int(old) <= len(names) and 1 <= int(new) <= len(names)):
        return
    old_name, new_name = names[int(old)-1], names[int(new)-1]
    try:
        plan = replacement_plan(old_name, new_name)
        print(json.dumps(plan, indent=2, default=str))
        if yes_no("Proceed with worker replacement and restore its recorded workloads?", False):
            for msg in replace_worker(old_name, new_name):
                print(msg)
    except Exception as exc:
        print("Replacement failed:", exc)


def maintenance_menu():
    while True:
        print("\nMaintenance / Appliance Management")
        print("1) Cluster health & repair")
        print("2) Backups / restore")
        print("3) Updates")
        print("4) Worker replacement")
        print("5) Legacy migration / cleanup")
        print("6) Back")
        action = input("Choose: ").strip()
        if action == "1": health_menu()
        elif action == "2": backup_menu()
        elif action == "3": update_menu()
        elif action == "4": replacement_menu()
        elif action == "5": legacy_menu()
        elif action == "6": return

def models_menu():
    while True:
        print("\nModels")
        print("1) Model Library")
        print("2) Check for new model candidates")
        print("3) Back")
        action = input("Choose: ").strip()
        if action == "1": model_library_menu()
        elif action == "2": model_check()
        elif action == "3": return

def playbook_check():
    items = discover_nvidia_playbooks()
    if not items:
        print("Could not reach GitHub API.")
        return
    print("\nCurrent NVIDIA DGX Spark playbook directories:")
    for x in items:
        print(" ", x["name"])

def profiles_menu():
    while True:
        cat = Catalog()
        cfg = load_config()
        count = len(cfg["cluster"].get("nodes", []))

        if not cat.profiles:
            print("\nNo profiles were loaded.")
            diag = cat.diagnostics()
            print(f"Application root: {diag['root']}")
            print(f"Expected profiles: {diag['profile_dir']}")
            print("This normally means the launcher is pointing at the wrong application root.")
            print("Run: dgx-spark doctor")
            return

        items = []
        print(f"\nProfiles for this {count}-Spark configuration")
        print("=" * 76)
        for profile in cat.profiles.values():
            plan = profile_plan(profile, cfg)
            if plan.get("ok"):
                mode = "AUTO DEPLOY + ROLLBACK" if is_automatic(profile["id"]) else "GUIDED"
                status = f"AVAILABLE - {mode}"
            else:
                status = plan.get("reason", "unavailable")
            items.append((profile, plan, status))

        for i, (profile, plan, status) in enumerate(items, 1):
            marker = "✓" if plan.get("ok") else "-"
            print(f"{i:>2}) {marker} {profile['name']}")
            print(f"    ID: {profile['id']}")
            print(f"    {status}")
            notes = profile.get("notes") or []
            if notes:
                print(f"    {notes[0]}")
            print()

        print("R) Refresh")
        print("B) Back")
        raw = input("Choose a profile number: ").strip()
        if raw.lower() == "b" or raw == "":
            return
        if raw.lower() == "r":
            continue
        if not raw.isdigit() or not (1 <= int(raw) <= len(items)):
            print("Invalid selection.")
            continue

        profile, plan, status = items[int(raw)-1]
        print("\nProfile preview")
        if plan.get("ok") and is_automatic(profile["id"]):
            try:
                print(json.dumps(transition_plan(profile["id"]), indent=2))
            except Exception as exc:
                print(json.dumps({**plan, "transition_error": str(exc)}, indent=2))
        else:
            print(json.dumps(plan, indent=2))
        if not plan.get("ok"):
            input("\nPress Enter to return to profiles: ")
            continue

        print("\n1) Apply this profile")
        print("2) Return to profiles")
        action = input("Choose [2]: ").strip() or "2"
        if action == "1":
            profile_apply(profile["id"])
            input("\nPress Enter to return to profiles: ")

def profile_list():
    cat = Catalog()
    cfg = load_config()
    for p in cat.profiles.values():
        plan = profile_plan(p, cfg)
        state = "available" if plan.get("ok") else plan.get("reason")
        print(f"{p['id']:<26} {p['name']:<34} {state}")

def profile_preview(pid):
    cat = Catalog()
    p = cat.profiles.get(pid)
    if not p:
        print("Unknown profile.")
        return
    base = profile_plan(p, load_config())
    if is_automatic(pid) and base.get("ok"):
        try:
            print(json.dumps(transition_plan(pid), indent=2))
            return
        except Exception as exc:
            base["transition_plan_error"] = str(exc)
    print(json.dumps(base, indent=2))

def profile_apply(pid):
    cat = Catalog()
    cfg = load_config()
    profile = cat.profiles.get(pid)
    if not profile:
        print("Unknown profile.")
        return
    plan = profile_plan(profile, cfg)
    print(json.dumps(plan, indent=2))
    if not plan.get("ok"):
        return

    if is_automatic(pid):
        print("\nThis profile supports V4 controller-managed transactional deployment, including rollback on failure.")
        try:
            endpoints = deploy_profile(pid)
            if endpoints:
                print("\nProfile is ready:")
                for endpoint in endpoints:
                    print("  ", endpoint)
        except Exception as exc:
            print("Profile deployment failed:", exc)
        return

    print("\nThis distributed profile still uses a guided NVIDIA/compatibility recipe.")
    if len(cfg["cluster"].get("nodes", [])) > 1:
        print("First making sure every paired worker has the same Command Center runtime...")
        results = bootstrap_all(force=False, verbose=True)
        if any(err for _, _, err in results):
            print("A worker is not ready; fix worker bootstrap before continuing.")
            return
    if not yes_no("Record this profile and continue with its guided recipe?", True):
        return
    Registry().set_profile(pid)
    for assignment in plan.get("assignments", []):
        print(f"{assignment['node']}: {assignment['workload']} {assignment.get('notes','')}")
    for wid in profile.get("guided_workloads", []):
        if yes_no(f"Open/install guided recipe '{wid}' now?", True):
            install_workload(wid)


def legacy_scan(show=True):
    cfg = load_config()
    nds = nodes(cfg)
    if not nds:
        print("Run setup first.")
        return None
    scan = legacy_scan_cluster(nds)
    assets = legacy_flattened(scan)
    if show:
        print(f"\nLegacy scan: {len(assets)} resource(s)")
        for i, asset in enumerate(assets, 1):
            if asset.get("size_bytes") is not None:
                size = human_bytes(asset.get("size_bytes"))
            else:
                size = asset.get("size", "")
            running = " RUNNING" if asset.get("running") else ""
            print(
                f"{i:>3}) [{asset.get('safety',''):<15}] "
                f"{asset['node']:<18} {asset['kind']:<14} "
                f"{asset['label']}{running} {size}"
            )
    return scan

def legacy_adopt():
    scan = legacy_scan(show=True)
    if not scan:
        return
    assets = legacy_flattened(scan)
    if not assets:
        print("No legacy resources found.")
        return
    if not yes_no("Adopt all detected legacy resources into V4?", True):
        return
    result = legacy_adopt_scan(scan, Registry())
    print(f"Adopted {result['assets']} resource(s).")
    if result["workloads"]:
        print("Mapped workloads:")
        for wid in result["workloads"]:
            print(" ", wid)

def legacy_list():
    assets = legacy_list_adopted(Registry())
    if not assets:
        print("No adopted legacy assets.")
        return
    print("\nAdopted legacy resources:")
    for i, asset in enumerate(assets, 1):
        if asset.get("size_bytes") is not None:
            size = human_bytes(asset.get("size_bytes"))
        else:
            size = asset.get("size", "")
        running = " RUNNING" if asset.get("running") else ""
        print(f"{i:>3}) {asset['id']}")
        print(
            f"     [{asset.get('safety','')}] {asset['kind']} | "
            f"{asset['label']} | {asset['node']}{running} {size}"
        )

def legacy_cleanup():
    cfg = load_config()
    nds = nodes(cfg)
    reg = Registry()
    assets = legacy_list_adopted(reg)

    if not assets:
        print("No adopted legacy assets. Run Legacy Migration -> Scan/Adopt first.")
        return

    print("\nLegacy cleanup")
    print("1) Remove only old installer/config folders marked safe")
    print("2) Remove one adopted resource")
    print("3) Remove safe items, then review one remaining resource")
    print("4) Back")
    choice = input("Choose: ").strip()

    if choice in {"1", "3"}:
        for msg in legacy_remove_all_safe(nds, reg):
            print(msg)
        if choice == "1":
            return

    if choice in {"2", "3"}:
        assets = legacy_list_adopted(reg)
        if not assets:
            print("No legacy assets remain.")
            return

        for i, asset in enumerate(assets, 1):
            running = " RUNNING" if asset.get("running") else ""
            print(
                f"{i:>3}) [{asset.get('safety',''):<15}] "
                f"{asset['node']:<18} {asset['kind']:<14} "
                f"{asset['label']}{running}"
            )

        raw = input("Resource number to remove, or Enter to cancel: ").strip()
        if not raw.isdigit() or not (1 <= int(raw) <= len(assets)):
            return

        asset = assets[int(raw) - 1]
        allow_shared = False
        allow_compatibility = False
        stop_running = False

        if asset.get("safety") == "active_workload":
            print("This resource is/was part of a running AI workload.")
            stop_running = yes_no("Stop and remove it?", False)
            if not stop_running:
                return

        if asset.get("safety") == "compatibility_required":
            print("This configuration is still used by the bundled v2.1 compatibility backend.")
            phrase = input("Type REMOVE COMPAT to delete it anyway: ").strip()
            allow_compatibility = phrase == "REMOVE COMPAT"
            if not allow_compatibility:
                print("Cancelled.")
                return

        if asset.get("safety") in {"shared_data", "shared_runtime"}:
            print("This is shared model/runtime data and may be used by another workload.")
            phrase = input("Type REMOVE SHARED to delete it: ").strip()
            allow_shared = phrase == "REMOVE SHARED"
            if not allow_shared:
                print("Cancelled.")
                return

        try:
            print(
                legacy_remove_asset(
                    asset["id"],
                    nds,
                    reg,
                    allow_shared=allow_shared,
                    allow_compatibility=allow_compatibility,
                    stop_running=stop_running,
                )
            )
        except Exception as e:
            print("Removal failed:", e)

def legacy_menu():
    while True:
        print("\nLegacy Migration / Cleanup")
        print("1) Scan v1/v2 resources")
        print("2) Scan and adopt into V4")
        print("3) List adopted resources")
        print("4) Clean up/remove adopted resources")
        print("5) Back")
        choice = input("Choose: ").strip()
        if choice == "1":
            legacy_scan()
        elif choice == "2":
            legacy_adopt()
        elif choice == "3":
            legacy_list()
        elif choice == "4":
            legacy_cleanup()
        elif choice == "5":
            return

def doctor():
    from .paths import ROOT
    cfg = load_config()
    cat = Catalog()
    reg = Registry()
    print("\nDGX Spark Command Center Doctor")
    print("=" * 72)
    print(f"Version:          {__version__}")
    print(f"Application root: {ROOT}")
    print(f"Profiles path:    {cat.profile_dir}")
    print(f"Workloads path:   {cat.workload_dir}")
    print(f"Profiles loaded:  {len(cat.profiles)}")
    print(f"Workloads loaded: {len(cat.workloads)}")
    print(f"Configured Sparks:{len(cfg['cluster'].get('nodes', []))}")
    print(f"Registry schema:   {reg.state.get('schema')}")
    quarantine = reg.state.get("registry_quarantine") or {}
    quarantine_count = sum(len(v) if isinstance(v, dict) else 1 for v in quarantine.values()) if isinstance(quarantine, dict) else 0
    print(f"Quarantined legacy records: {quarantine_count}")
    print()
    ok = True
    if not cat.profile_dir.is_dir():
        print("FAIL: profiles directory does not exist")
        ok = False
    elif not cat.profiles:
        print("FAIL: profiles directory exists but no profile manifests loaded")
        ok = False
    else:
        print("PASS: profile catalog")
    if not cat.workload_dir.is_dir():
        print("FAIL: workloads directory does not exist")
        ok = False
    elif not cat.workloads:
        print("FAIL: workloads directory exists but no workload manifests loaded")
        ok = False
    else:
        print("PASS: workload catalog")
    if cat.errors:
        ok = False
        print("FAIL: manifest validation")
        for error in cat.errors:
            print("  ", error)
    else:
        print("PASS: manifest validation")
    try:
        from .backend_versions import versions, mutable_images
        configured = versions()
        print(f"PASS: backend version catalog ({len(configured) - 1} entries)")
        if mutable_images():
            print("WARN: mutable backend tags require digest capture after pull: " + ", ".join(mutable_images()))
    except Exception as exc:
        print("FAIL: backend version catalog:", exc)
        ok = False
    print("PASS: configuration file" if cfg else "FAIL: configuration")
    try:
        secrets = load_secrets()
        if secrets.get("vllm_api_key"):
            print("PASS: authenticated API gateway key")
        else:
            print("FAIL: API gateway key is missing")
            ok = False
    except Exception as exc:
        print("FAIL: secrets store:", exc)
        ok = False
    print("\nOverall:", "HEALTHY" if ok else "NEEDS ATTENTION")
    return ok

def dashboard_info():
    cfg = load_config()
    ctrl = controller(cfg)
    print(f"Command Center: http://localhost:{cfg['web']['port']}")
    gateway = cfg.get("gateway", {})
    print(f"Unified API:   http://localhost:{gateway.get('port', 8788)}/v1")
    if ctrl:
        print(f"Windows tunnel: ssh -L {cfg['web']['port']}:localhost:{cfg['web']['port']} {cfg['cluster']['ssh_user']}@{ctrl.management_ip}")
    print("Initial dashboard token: ~/.config/dgx-spark-command-center/secrets.json")

def service(action):
    gateway_enabled = bool(load_config().get("gateway", {}).get("enabled", True))
    units = ["dgx-spark-command-center.service"]
    if gateway_enabled or action == "stop":
        units.append("dgx-spark-gateway.service")
    completed = subprocess.run(["systemctl", "--user", action, *units], text=True)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)

def uninstall():
    cfg = load_config()
    reg = Registry()
    print("\nDGX Spark Command Center uninstall")
    legacy_count = len(reg.state.get("legacy_assets") or {})
    print(f"Adopted legacy resources currently tracked: {legacy_count}")
    print("Shared model caches and Docker images are never removed automatically.")
    if legacy_count and yes_no("Open legacy cleanup before uninstalling the command center?", True):
        legacy_cleanup()
    if reg.state["installations"]:
        print("Recorded managed installations:")
        for k in reg.state["installations"]:
            print(" ", k)
        if yes_no("Remove V4-managed workload containers/configuration first?", True):
            cat = Catalog()
            wm = WorkloadManager(cfg, reg)
            for ident, rec in list(reg.state["installations"].items()):
                if ident == "monitoring-stack":
                    monitoring_remove()
                    continue
                wid = rec.get("workload_id") or ident.split("@", 1)[0]
                m = cat.workloads.get(wid)
                if m:
                    try:
                        # Remove the exact recorded instance when possible.
                        if ident in reg.state.get("installations", {}):
                            for x in wm.remove_instance(ident, False):
                                print(x)
                    except Exception as e:
                        print(f"{ident}: {e}")
    ws = worker_nodes(cfg)
    if ws and yes_no("Remove Command Center worker software from paired workers too? AI workloads/models will be kept.", True):
        for node in ws:
            try:
                uninstall_worker(node)
                print(f"{node.name}: worker software removed")
            except Exception as exc:
                print(f"{node.name}: could not remove worker software: {exc}")
    if yes_no("Disable the web dashboard service?", True):
        subprocess.run(["systemctl","--user","disable","--now","dgx-spark-command-center.service"], text=True)
    print("\nProgram/config removal commands are shown by the included uninstall.sh.")

def pairing_menu():
    while True:
        print("\nNode Pairing / Network")
        print("1) This Spark is the controller: generate code and pair workers")
        print("2) This Spark is a worker: paste controller code")
        print("3) Inspect this Spark's network interfaces")
        print("4) Verify saved cluster paths")
        print("5) Bootstrap/install worker software on paired Sparks")
        print("6) Back")
        c = input("Choose: ").strip()
        if c == "1":
            raw = input("How many worker Sparks are you pairing? [1]: ").strip()
            workers = int(raw) if raw.isdigit() and int(raw) > 0 else 1
            topology = "direct-2" if workers == 1 else "switch"
            controller_flow(workers, topology)
        elif c == "2":
            worker_flow()
        elif c == "3":
            inspect_flow()
        elif c == "4":
            verify_flow()
        elif c == "5":
            bootstrap_all(force=False, verbose=True)
            input("Press Enter to continue: ")
        elif c == "6":
            return

def interactive():
    while True:
        cfg = load_config()
        reg = Registry()
        print("\n" + "="*74)
        print(f" DGX Spark Command Center v{__version__}")
        print(f" {cfg['cluster']['name']} | Sparks: {len(cfg['cluster'].get('nodes', [])) or 'not configured'} | Profile: {reg.state.get('active_profile') or 'none'}")
        print("="*74)
        print("1) Guided workflow")
        print("2) Cluster status")
        print("3) Workloads")
        print("4) Profiles")
        print("5) Model Library / new models")
        print("6) Creative job queue")
        print("7) Dashboard & monitoring")
        print("8) Nodes / worker management")
        print("9) Maintenance / health / backups / updates")
        print("10) Node pairing / network")
        print("11) Setup / cluster configuration")
        print("12) NVIDIA playbooks")
        print("13) Uninstall")
        print("14) Exit")
        c = input("Choose: ").strip()
        if c == "1": wizard()
        elif c == "2": print_status()
        elif c == "3": workloads_menu()
        elif c == "4": profiles_menu()
        elif c == "5": models_menu()
        elif c == "6": jobs_menu()
        elif c == "7":
            print("1) Dashboard info  2) Install monitoring  3) Remove monitoring  4) Back")
            x = input("Choose: ").strip()
            if x == "1": dashboard_info()
            elif x == "2": monitoring_install()
            elif x == "3": monitoring_remove()
        elif c == "8": nodes_menu()
        elif c == "9": maintenance_menu()
        elif c == "10": pairing_menu()
        elif c == "11": setup_wizard()
        elif c == "12": playbook_check()
        elif c == "13": uninstall()
        elif c == "14": break

def main():
    ap = argparse.ArgumentParser(prog="dgx-spark", description="DGX Spark Command Center")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("setup")
    sub.add_parser("status")
    sub.add_parser("doctor")
    sub.add_parser("wizard")
    sub.add_parser("workloads")
    ins = sub.add_parser("install"); ins.add_argument("id")
    rem = sub.add_parser("remove"); rem.add_argument("id")
    sub.add_parser("models")
    sub.add_parser("check-new")
    sub.add_parser("library")
    sub.add_parser("playbooks")
    healthcmd = sub.add_parser("health")
    healthcmd.add_argument("action", choices=["scan","repair"], nargs="?", default="scan")
    healthcmd.add_argument("code", nargs="?")
    healthcmd.add_argument("scope", nargs="?", default="")
    jobcmd = sub.add_parser("jobs")
    jobcmd.add_argument("action", choices=["list","submit","cancel","run"], nargs="?", default="list")
    jobcmd.add_argument("--kind", choices=["llm","image","video_t2v","video_i2v"])
    jobcmd.add_argument("--prompt")
    jobcmd.add_argument("--id")
    jobcmd.add_argument("--auto-prepare", action="store_true")
    backupcmd = sub.add_parser("backup")
    backupcmd.add_argument("action", choices=["create","inspect","restore"])
    backupcmd.add_argument("path", nargs="?")
    updatecmd = sub.add_parser("update")
    updatecmd.add_argument("action", choices=["check","dependencies","plan","apply"])
    updatecmd.add_argument("source", nargs="?")
    updatecmd.add_argument("--sha256")
    updatecmd.add_argument("--no-workers", action="store_true")
    replacecmd = sub.add_parser("replace-worker")
    replacecmd.add_argument("old")
    replacecmd.add_argument("new")
    mon = sub.add_parser("monitoring"); mon.add_argument("action", choices=["install","remove"])
    prof = sub.add_parser("profile"); prof.add_argument("action", choices=["list","preview","apply"]); prof.add_argument("id", nargs="?")
    dash = sub.add_parser("dashboard"); dash.add_argument("action", choices=["info","start","stop","restart"])
    nodecmd = sub.add_parser("nodes")
    nodecmd.add_argument("action", choices=["status","bootstrap","update","repair"])
    pair = sub.add_parser("pair")
    pair.add_argument("action", choices=["controller","worker","inspect","verify"])
    pair.add_argument("--workers", type=int, default=1)
    pair.add_argument("--topology", choices=["direct-2","switch","ring","other"])
    legacy = sub.add_parser("legacy")
    legacy.add_argument("action", choices=["scan","adopt","list","cleanup"])
    sub.add_parser("uninstall")
    web = sub.add_parser("web"); web.add_argument("--host"); web.add_argument("--port", type=int)
    gateway = sub.add_parser("gateway"); gateway.add_argument("--host"); gateway.add_argument("--port", type=int)
    args = ap.parse_args()

    if args.cmd is None: interactive()
    elif args.cmd == "setup": setup_wizard()
    elif args.cmd == "status": print_status()
    elif args.cmd == "doctor":
        if not doctor():
            raise SystemExit(1)
    elif args.cmd == "wizard": wizard()
    elif args.cmd == "workloads": browse_workloads()
    elif args.cmd == "install": install_workload(args.id)
    elif args.cmd == "remove": remove_workload(args.id)
    elif args.cmd in {"models","check-new"}: model_check()
    elif args.cmd == "library":
        for row in model_library(): print(json.dumps(row, default=str))
    elif args.cmd == "playbooks": playbook_check()
    elif args.cmd == "health":
        if args.action == "scan":
            print(json.dumps(health_scan(), indent=2))
        else:
            if not args.code: print("Repair code required.")
            else:
                for msg in health_repair(args.code, args.scope): print(msg)
    elif args.cmd == "jobs":
        if args.action == "list": print(json.dumps(list_jobs(), indent=2))
        elif args.action == "run": print("processed" if job_run_one() else "no-runnable-job")
        elif args.action == "cancel":
            if not args.id: print("--id is required")
            else: print(json.dumps(job_cancel(args.id), indent=2))
        else:
            if not args.kind or not args.prompt: print("--kind and --prompt are required")
            else: print(json.dumps(job_submit(args.kind, args.prompt, {}, auto_prepare=args.auto_prepare), indent=2))
    elif args.cmd == "backup":
        if args.action == "create": print(create_backup(args.path))
        elif not args.path: print("Backup path required.")
        elif args.action == "inspect": print(json.dumps(inspect_backup(args.path), indent=2))
        else: print(restore_backup(args.path))
    elif args.cmd == "update":
        if args.action == "check": print(json.dumps(command_center_check(), indent=2))
        elif args.action == "dependencies": print(json.dumps(dependency_updates(), indent=2))
        elif not args.source: print("Package path or URL required.")
        elif args.action == "plan": print(json.dumps(plan_package(args.source, expected_sha256=args.sha256, update_workers=not args.no_workers), indent=2))
        else: print(json.dumps(apply_package(args.source, update_workers=not args.no_workers, expected_sha256=args.sha256), indent=2))
    elif args.cmd == "replace-worker":
        print(json.dumps(replacement_plan(args.old, args.new), indent=2, default=str))
        for msg in replace_worker(args.old, args.new): print(msg)
    elif args.cmd == "monitoring": monitoring_install() if args.action == "install" else monitoring_remove()
    elif args.cmd == "profile":
        if args.action == "list": profile_list()
        elif not args.id: print("Profile ID required.")
        elif args.action == "preview": profile_preview(args.id)
        else: profile_apply(args.id)
    elif args.cmd == "dashboard":
        if args.action == "info": dashboard_info()
        else: service(args.action)
    elif args.cmd == "nodes":
        if args.action == "status": worker_status_table()
        elif args.action == "bootstrap": bootstrap_all(force=False, verbose=True)
        elif args.action == "update": update_all()
        else: bootstrap_all(force=True, verbose=True)
    elif args.cmd == "pair":
        if args.action == "controller":
            controller_flow(max(1, args.workers), args.topology)
        elif args.action == "worker":
            worker_flow()
        elif args.action == "inspect":
            inspect_flow()
        else:
            verify_flow()
    elif args.cmd == "legacy":
        if args.action == "scan": legacy_scan()
        elif args.action == "adopt": legacy_adopt()
        elif args.action == "list": legacy_list()
        else: legacy_cleanup()
    elif args.cmd == "uninstall": uninstall()
    elif args.cmd == "web":
        import uvicorn
        cfg = load_config()
        host = args.host or cfg["web"]["host"]
        cert = cfg["web"].get("tls_cert") or None
        key = cfg["web"].get("tls_key") or None
        if host not in {"127.0.0.1", "localhost", "::1"} and not (cert and key) and not cfg["web"].get("allow_insecure_lan"):
            raise RuntimeError(f"Refusing insecure LAN dashboard binding on {host}. Configure web.tls_cert/web.tls_key, explicitly allow an isolated LAN, or use the localhost SSH/NVIDIA Sync tunnel.")
        uvicorn.run(
            "command_center.webapp:app",
            host=host,
            port=args.port or int(cfg["web"]["port"]),
            reload=False,
            ssl_certfile=cert,
            ssl_keyfile=key,
        )
    elif args.cmd == "gateway":
        import uvicorn
        cfg = load_config()
        gateway_cfg = cfg.get("gateway", {})
        host = args.host or gateway_cfg.get("host", "127.0.0.1")
        cert = gateway_cfg.get("tls_cert") or None
        key = gateway_cfg.get("tls_key") or None
        if host not in {"127.0.0.1", "localhost", "::1"} and not (cert and key) and not gateway_cfg.get("allow_insecure_lan"):
            raise RuntimeError(f"Refusing insecure LAN API gateway binding on {host}. Configure gateway TLS, explicitly allow an isolated LAN, or use the localhost SSH/NVIDIA Sync tunnel.")
        uvicorn.run(
            "command_center.gateway:app",
            host=host,
            port=args.port or int(gateway_cfg.get("port", 8788)),
            reload=False,
            ssl_certfile=cert,
            ssl_keyfile=key,
        )

if __name__ == "__main__":
    main()
