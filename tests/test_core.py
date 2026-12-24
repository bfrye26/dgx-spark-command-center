import base64
import json
import sqlite3
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from command_center import __version__
from command_center.health import scan as health_scan
from command_center import job_queue
from command_center.job_queue import _endpoint_bases
from command_center.manifests import Catalog
from command_center.paths import ROOT
from command_center.placement import score_nodes
from command_center.topology import analyze
from command_center.update_manager import _safe_extract
from command_center.comfy_api import (
    build_qwen21_prompt, build_qwen21_edit_prompt, build_qwen21_inpaint_prompt,
    build_qwen21_outpaint_prompt, build_upscale_prompt, parse_size,
    build_checkpoint_prompt, build_checkpoint_img2img_prompt, build_flux_checkpoint_prompt, build_flux2_prompt,
    is_comfyui_record, health as comfy_health, generate_qwen21,
)
from command_center.config import normalize_network_bindings
from command_center.record_utils import canonical_container_records, record_node
from command_center.workloads import WorkloadManager
from command_center.connections import build_connection_info


class ReleaseTests(unittest.TestCase):
    def test_version_is_consistent(self):
        self.assertEqual("5.3.0", __version__)
        self.assertEqual(__version__, (ROOT / "VERSION").read_text(encoding="utf-8").strip())

    def test_catalog_is_valid_and_references_resolve(self):
        catalog = Catalog()
        self.assertFalse(catalog.errors, catalog.errors)
        self.assertGreaterEqual(len(catalog.workloads), 10)
        self.assertGreaterEqual(len(catalog.profiles), 1)

    def test_backend_catalog_is_loadable(self):
        data = json.loads((ROOT / "BACKEND_VERSIONS.json").read_text(encoding="utf-8"))
        self.assertIn("vllm_image", data)
        self.assertIn("mutable_tags", data)

    def test_requirement_files_match(self):
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        lock = (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()
        self.assertEqual(requirements, lock)


class PlacementTests(unittest.TestCase):
    def test_cached_idle_node_wins_and_decision_is_explainable(self):
        manifest = {"id": "demo", "models": ["org/model"]}
        snapshots = [
            {"name": "busy", "reachable": True, "memory": {"available": 100 * 1024**3}, "gpu": {"utilization_pct": 90}, "services": {"vllm_single": True}},
            {"name": "cached", "reachable": True, "memory": {"available": 60 * 1024**3}, "gpu": {"utilization_pct": 4}, "services": {}},
            {"name": "offline", "reachable": False, "memory": {}, "gpu": {}, "services": {}},
        ]
        rows = score_nodes(manifest, snapshots, [{"node": "cached", "id": "org/model"}])
        self.assertEqual("cached", rows[0]["node"])
        self.assertTrue(any("cached" in reason for reason in rows[0]["reasons"]))
        self.assertFalse(rows[-1]["eligible"])

    def test_topology_requires_cluster_network_metadata(self):
        invalid = analyze({"cluster": {"topology": "direct-2", "nodes": [{"name": "a"}, {"name": "b"}]}})
        self.assertFalse(invalid["valid"])
        valid = analyze({"cluster": {"topology": "direct-2", "nodes": [
            {"name": "a", "cluster_ip": "10.0.0.1", "connectx_interface": "enp1s0"},
            {"name": "b", "cluster_ip": "10.0.0.2", "connectx_interface": "enp1s0"},
        ]}})
        self.assertTrue(valid["valid"])
        self.assertIn("experimental-diffusion", valid["supported_modes"])


class SafetyTests(unittest.TestCase):
    def test_update_archive_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bad.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("../escape.txt", "unsafe")
            with self.assertRaises(RuntimeError):
                _safe_extract(archive, Path(tmp) / "out")

    def test_endpoint_normalization_avoids_double_v1(self):
        self.assertEqual(("http://spark:8000", "http://spark:8000/v1"), _endpoint_bases("http://spark:8000/v1"))
        self.assertEqual(("http://spark:8000", "http://spark:8000/v1"), _endpoint_bases("http://spark:8000"))


    def test_stale_insecure_lan_bindings_migrate_to_loopback(self):
        cfg = {
            "web": {"host": "0.0.0.0", "tls_cert": "", "tls_key": "", "allow_insecure_lan": False},
            "gateway": {"host": "192.168.1.10", "tls_cert": "", "tls_key": "", "allow_insecure_lan": False},
        }
        normalized, changed = normalize_network_bindings(cfg)
        self.assertEqual("127.0.0.1", normalized["web"]["host"])
        self.assertEqual("127.0.0.1", normalized["gateway"]["host"])
        self.assertEqual({"web", "gateway"}, set(changed))

    def test_explicit_secure_or_insecure_lan_binding_is_preserved(self):
        cfg = {
            "web": {"host": "0.0.0.0", "tls_cert": "/tmp/cert", "tls_key": "/tmp/key", "allow_insecure_lan": False},
            "gateway": {"host": "0.0.0.0", "tls_cert": "", "tls_key": "", "allow_insecure_lan": True},
        }
        normalized, changed = normalize_network_bindings(cfg)
        self.assertEqual("0.0.0.0", normalized["web"]["host"])
        self.assertEqual("0.0.0.0", normalized["gateway"]["host"])
        self.assertEqual([], changed)

    def test_health_scan_accepts_early_v4_monitoring_container_names(self):
        cfg = {"cluster": {"controller": "spark", "ssh_user": "", "nodes": []}}
        record = {
            "type": "monitoring",
            "nodes": ["spark"],
            "containers": ["dgx-dcgm-exporter", "dgx-prometheus"],
        }
        self.assertEqual(
            [
                {"name": "dgx-dcgm-exporter", "node": "spark"},
                {"name": "dgx-prometheus", "node": "spark"},
            ],
            canonical_container_records(record, cfg),
        )

        registry = mock.Mock()
        registry.state = {"installations": {"monitoring-stack": record}}
        findings = health_scan(cfg, registry)
        self.assertTrue(findings)


class QueueTests(unittest.TestCase):
    def test_llm_jobs_are_persistent_and_attempt_versioned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(job_queue, "DATA_DIR", root), \
                 mock.patch.object(job_queue, "DB", root / "jobs.db"), \
                 mock.patch.object(job_queue, "OUTPUT", root / "outputs"):
                created = job_queue.submit("llm", "hello", owner="tester")
                self.assertEqual("queued", created["status"])
                self.assertEqual("tester", created["owner"])
                self.assertEqual(0, created["attempt"])
                job_queue._update(created["id"], status="running", attempt=1)
                self.assertEqual(1, job_queue.get(created["id"])["attempt"])


    def test_image_job_reports_all_batch_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(job_queue, "DATA_DIR", root), \
                 mock.patch.object(job_queue, "DB", root / "jobs.db"), \
                 mock.patch.object(job_queue, "OUTPUT", root / "outputs"):
                created = job_queue.submit("image", "hello", {"batch_size": 2}, owner="tester")
                root.joinpath("outputs").mkdir(parents=True, exist_ok=True)
                primary = root / "outputs" / f"{created['id']}.png"
                primary.write_bytes(b"one")
                primary.with_name(f"{primary.stem}-2.png").write_bytes(b"two")
                job_queue._update(created["id"], status="completed", output_path=str(primary))
                self.assertEqual(2, job_queue.get(created["id"])["output_count"])

    def test_job_delete_removes_generated_outputs_and_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(job_queue, "DATA_DIR", root), \
                 mock.patch.object(job_queue, "DB", root / "jobs.db"), \
                 mock.patch.object(job_queue, "OUTPUT", root / "outputs"):
                created = job_queue.submit("image", "hello", {"batch_size": 2}, owner="tester")
                out = root / "outputs"; out.mkdir(parents=True, exist_ok=True)
                primary = out / f"{created['id']}.png"; primary.write_bytes(b"one")
                second = primary.with_name(f"{primary.stem}-2.png"); second.write_bytes(b"two")
                job_queue._update(created["id"], status="completed", output_path=str(primary))
                result = job_queue.delete(created["id"] )
                self.assertTrue(result["deleted"])
                self.assertFalse(primary.exists())
                self.assertFalse(second.exists())
                self.assertIsNone(job_queue.get(created["id"]))

    def test_active_job_cannot_be_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(job_queue, "DATA_DIR", root), \
                 mock.patch.object(job_queue, "DB", root / "jobs.db"), \
                 mock.patch.object(job_queue, "OUTPUT", root / "outputs"):
                created = job_queue.submit("image", "hello", owner="tester")
                with self.assertRaisesRegex(RuntimeError, "Cancel"):
                    job_queue.delete(created["id"])


class ComfyAdapterTests(unittest.TestCase):
    def test_qwen21_prompt_uses_official_core_nodes_and_models(self):
        graph = build_qwen21_prompt("A product photo", size="1024x1024", seed=123)
        self.assertEqual("UNETLoader", graph["1"]["class_type"])
        self.assertEqual("qwen_image_2.1_int8_convrot.safetensors", graph["1"]["inputs"]["unet_name"])
        self.assertEqual("TextEncodeQwenImage21", graph["4"]["class_type"])
        self.assertEqual("KSampler", graph["6"]["class_type"])
        self.assertEqual("SaveImage", graph["8"]["class_type"])
        self.assertEqual(123, graph["6"]["inputs"]["seed"])

    def test_qwen21_size_validation(self):
        self.assertEqual((1024, 1024), parse_size("1024x1024"))
        with self.assertRaises(ValueError):
            parse_size("1000x1000")
        with self.assertRaises(ValueError):
            parse_size("4096x4096")

    def test_comfy_record_detection(self):
        self.assertTrue(is_comfyui_record({"workload_id": "qwen-image21-comfyui", "endpoint": "http://spark:8188"}))
        self.assertFalse(is_comfyui_record({"workload_id": "qwen38-vllm-single", "endpoint": "http://spark:8000/v1"}))

    def test_comfy_health_uses_specific_node_endpoints(self):
        qwen = mock.Mock(status_code=200, content=b"{}")
        qwen.json.return_value = {"TextEncodeQwenImage21": {}}
        save = mock.Mock(status_code=200, content=b"{}")
        save.json.return_value = {"SaveImage": {}}
        with mock.patch("command_center.comfy_api.requests.get", side_effect=[qwen, save]) as get:
            ok, detail = comfy_health("http://spark:8188")
        self.assertTrue(ok, detail)
        self.assertEqual("http://spark:8188/object_info/TextEncodeQwenImage21", get.call_args_list[0].args[0])
        self.assertEqual("http://spark:8188/object_info/SaveImage", get.call_args_list[1].args[0])

    def test_comfy_generation_queues_polls_and_downloads(self):
        queued = mock.Mock(status_code=200)
        queued.raise_for_status.return_value = None
        queued.json.return_value = {"prompt_id": "prompt-1"}
        history = mock.Mock(status_code=200)
        history.raise_for_status.return_value = None
        history.json.return_value = {
            "prompt-1": {
                "status": {"status_str": "success"},
                "outputs": {"8": {"images": [{"filename": "x.png", "subfolder": "", "type": "output"}]}},
            }
        }
        image = mock.Mock(status_code=200, content=b"PNGDATA")
        image.raise_for_status.return_value = None
        with mock.patch("command_center.comfy_api.requests.post", return_value=queued) as post, \
             mock.patch("command_center.comfy_api.requests.get", side_effect=[history, image]):
            images, prompt_id = generate_qwen21("http://spark:8188", "test", {"size": "1024x1024", "seed": 1})
        self.assertEqual("prompt-1", prompt_id)
        self.assertEqual([b"PNGDATA"], images)
        self.assertEqual("http://spark:8188/prompt", post.call_args.args[0])
        body = post.call_args.kwargs["json"]
        self.assertEqual("TextEncodeQwenImage21", body["prompt"]["4"]["class_type"])

    def test_qwen21_instruction_edit_uses_source_and_references(self):
        graph = build_qwen21_edit_prompt(
            "Turn the jacket blue", "source.png",
            reference_images=["ref-a.png", "ref-b.png"], seed=9,
        )
        self.assertEqual("LoadImage", graph["4"]["class_type"])
        self.assertEqual("TextEncodeQwenImage21", graph["5"]["class_type"])
        self.assertEqual(["4", 0], graph["5"]["inputs"]["images.image_1"])
        self.assertIn("images.image_2", graph["5"]["inputs"])
        self.assertEqual(1.0, graph["6"]["inputs"]["denoise"])

    def test_qwen21_classic_img2img_uses_vae_encode_and_denoise(self):
        graph = build_qwen21_edit_prompt(
            "Stylize", "source.png", edit_mode="classic", denoise=0.42,
        )
        self.assertEqual("VAEEncode", graph["11"]["class_type"])
        self.assertEqual(["11", 0], graph["6"]["inputs"]["latent_image"])
        self.assertAlmostEqual(0.42, graph["6"]["inputs"]["denoise"])

    def test_inpaint_uses_mask_and_inpaint_encoder(self):
        graph = build_qwen21_inpaint_prompt("Replace the sign", "source.png", "mask.png")
        self.assertEqual("LoadImageMask", graph["5"]["class_type"])
        self.assertEqual("red", graph["5"]["inputs"]["channel"])
        self.assertEqual("VAEEncodeForInpaint", graph["7"]["class_type"])

    def test_outpaint_uses_canvas_padding_and_inpaint_encoder(self):
        graph = build_qwen21_outpaint_prompt("Extend the city", "source.png", right=512)
        self.assertEqual("ImagePadForOutpaint", graph["5"]["class_type"])
        self.assertEqual(512, graph["5"]["inputs"]["right"])
        self.assertEqual("VAEEncodeForInpaint", graph["7"]["class_type"])

    def test_upscale_supports_core_and_model_paths(self):
        core = build_upscale_prompt("source.png", scale_by=2.0, method="lanczos")
        self.assertEqual("ImageScaleBy", core["2"]["class_type"])
        model = build_upscale_prompt("source.png", upscale_model="4x-UltraSharp.pth")
        self.assertEqual("UpscaleModelLoader", model["2"]["class_type"])
        self.assertEqual("ImageUpscaleWithModel", model["3"]["class_type"])

    def test_flux_checkpoint_graph_uses_flux_guidance_and_sd3_latent(self):
        graph = build_flux_checkpoint_prompt(
            "A magazine product photo", "flux1-dev-fp8.safetensors",
            size="1024x1024", steps=20, seed=7,
        )
        self.assertEqual("CheckpointLoaderSimple", graph["1"]["class_type"])
        self.assertEqual("FluxGuidance", graph["5"]["class_type"])
        self.assertEqual("EmptySD3LatentImage", graph["7"]["class_type"])
        self.assertEqual(1.0, graph["8"]["inputs"]["cfg"])
        self.assertEqual(7, graph["8"]["inputs"]["seed"])


class ImageFamilyTests(unittest.TestCase):
    def test_flux_family_detection_is_exact_not_fuzzy_finetune(self):
        from command_center.image_families import detect_family
        self.assertEqual("flux1-dev", detect_family("black-forest-labs/FLUX.1-dev")["id"])
        self.assertEqual("flux1-schnell", detect_family("Comfy-Org/flux1-schnell")["id"])
        self.assertIsNone(detect_family("someone/flux1-dev-custom-finetune"))

    def test_flux_plan_blocks_until_gated_access_is_verified(self):
        from command_center import image_families
        with mock.patch.object(image_families, "repo_access", return_value={"accessible": False, "reason": "accept terms"}):
            plan = image_families.plan("flux1-dev")
        self.assertFalse(plan["access"]["accessible"])
        self.assertEqual("checkpoint:flux1-dev-fp8.safetensors", plan["ready_model_id"])


class HuggingFaceAuthTests(unittest.TestCase):
    def test_token_status_never_returns_token(self):
        import command_center.hf_auth as hf
        response = mock.Mock(status_code=200, content=b"{}")
        response.json.return_value = {"name": "tester", "auth": {"accessToken": {"role": "read"}}}
        with mock.patch.object(hf, "_token", return_value="hf_super_secret"), mock.patch.object(hf.requests, "get", return_value=response):
            status = hf.token_status()
        self.assertTrue(status["valid"])
        self.assertEqual("tester", status["username"])
        self.assertNotIn("token", status)
        self.assertNotIn("hf_super_secret", json.dumps(status))

    def test_gated_access_probe_reports_terms_requirement(self):
        import command_center.hf_auth as hf
        meta = mock.Mock(status_code=200, content=b"{}")
        meta.json.return_value = {"gated": True, "private": False, "siblings": [{"rfilename": "model.safetensors"}]}
        probe = mock.Mock(status_code=403); probe.close.return_value = None
        with mock.patch.object(hf.requests, "get", side_effect=[meta, probe]):
            result = hf.repo_access("owner/model", "model.safetensors", token="hf_x")
        self.assertFalse(result["accessible"])
        self.assertIn("accept", result["reason"].lower())


class ImageMediaTests(unittest.TestCase):
    PNG_1X1 = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lbG9WQAAAABJRU5ErkJggg=="
    )

    def test_png_metadata_round_trip(self):
        from command_center.image_media import inject_png_text, png_info
        payload = {"prompt": "product photo", "seed": 123, "settings": {"steps": 25}}
        encoded = inject_png_text(self.PNG_1X1, {"dgxcc": payload, "parameters": payload})
        info = png_info(encoded)
        self.assertEqual("product photo", info["dgxcc"]["prompt"])
        self.assertEqual(123, info["parameters"]["seed"])

    def test_media_store_rejects_non_images_and_tracks_owner(self):
        import command_center.image_media as media
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with mock.patch.object(media, "DATA_DIR", base), \
                 mock.patch.object(media, "MEDIA_DIR", base / "workbench-media"), \
                 mock.patch.object(media, "DB", base / "workbench-media.db"):
                with self.assertRaises(ValueError):
                    media.save_upload("tester", "bad.txt", b"not an image")
                item = media.save_upload("tester", "one.png", self.PNG_1X1)
                self.assertEqual("tester", item["owner"])
                self.assertEqual("image/png", item["mime_type"])
                stored, data = media.read_media(item["id"])
                self.assertEqual(item["id"], stored["id"])
                self.assertEqual(self.PNG_1X1, data)


class SecretTests(unittest.TestCase):
    def test_fresh_secret_store_gets_gateway_api_key(self):
        import command_center.config as config
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with mock.patch.object(config, "SECRETS_FILE", base / "secrets.json"), \
                 mock.patch.object(config, "LEGACY_CONFIG", base / "missing.env"), \
                 mock.patch.object(config, "ensure_dirs", lambda: base.mkdir(parents=True, exist_ok=True)):
                secrets = config.load_secrets()
                self.assertTrue(secrets.get("dashboard_token"))
                self.assertTrue(secrets.get("vllm_api_key"))
                self.assertNotEqual(secrets["dashboard_token"], secrets["vllm_api_key"])

    def test_legacy_api_key_wins_over_new_generation(self):
        import command_center.config as config
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy = base / "legacy.env"
            legacy.write_text("VLLM_API_KEY=keep-this-key\n", encoding="utf-8")
            with mock.patch.object(config, "SECRETS_FILE", base / "secrets.json"), \
                 mock.patch.object(config, "LEGACY_CONFIG", legacy), \
                 mock.patch.object(config, "ensure_dirs", lambda: base.mkdir(parents=True, exist_ok=True)):
                secrets = config.load_secrets()
                self.assertEqual("keep-this-key", secrets["vllm_api_key"])

    def test_removed_hf_token_is_not_reimported_from_legacy_config(self):
        import command_center.config as config
        import command_center.hf_auth as hf
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy = base / "legacy.env"
            legacy.write_text("HF_TOKEN=hf_legacy_should_not_return\n", encoding="utf-8")
            with mock.patch.object(config, "SECRETS_FILE", base / "secrets.json"), \
                 mock.patch.object(config, "LEGACY_CONFIG", legacy), \
                 mock.patch.object(config, "ensure_dirs", lambda: base.mkdir(parents=True, exist_ok=True)), \
                 mock.patch.object(hf, "load_secrets", side_effect=config.load_secrets), \
                 mock.patch.object(hf, "save_secrets", side_effect=config.save_secrets):
                first = config.load_secrets()
                self.assertEqual("hf_legacy_should_not_return", first.get("hf_token"))
                hf.remove_token()
                again = config.load_secrets()
                self.assertNotIn("hf_token", again)
                self.assertTrue(again.get("hf_token_legacy_migrated"))



class LegacyRuntimeRecordTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "cluster": {
                "controller": "spark-a",
                "ssh_user": "tester",
                "nodes": [
                    {"name": "spark-a", "management_ip": "127.0.0.1", "local": True},
                    {"name": "spark-b", "management_ip": "192.0.2.2", "local": False},
                ],
            }
        }

    def test_early_v4_monitoring_strings_expand_safely(self):
        rec = {
            "type": "monitoring",
            "nodes": ["spark-a", "spark-b"],
            "containers": ["dgx-dcgm-exporter", "dgx-node-exporter", "dgx-prometheus"],
        }
        rows = canonical_container_records(rec, self.cfg)
        self.assertIn({"name": "dgx-dcgm-exporter", "node": "spark-a"}, rows)
        self.assertIn({"name": "dgx-dcgm-exporter", "node": "spark-b"}, rows)
        self.assertIn({"name": "dgx-prometheus", "node": "spark-a"}, rows)
        self.assertEqual("spark-a", record_node(rec, self.cfg))

    def test_workload_status_does_not_crash_on_string_containers(self):
        registry = mock.Mock()
        registry.state = {"installations": {
            "monitoring-stack": {
                "type": "monitoring",
                "nodes": ["spark-a", "spark-b"],
                "containers": ["dgx-dcgm-exporter", "dgx-prometheus"],
            }
        }}
        manager = WorkloadManager(self.cfg, registry)
        proc = mock.Mock(returncode=0, stdout="Up 3 hours\n", stderr="")
        with mock.patch("command_center.workloads.Executor.command", return_value=proc):
            rows = manager.installed_status()
        self.assertEqual(1, len(rows))
        self.assertEqual("running", rows[0]["status"])
        self.assertGreaterEqual(len(rows[0]["containers"]), 3)

    def test_playbook_record_is_prepared_recipe_not_running_service(self):
        registry = mock.Mock()
        registry.state = {"installations": {
            "creative-tier2": {
                "type": "playbook",
                "workload_id": "creative-tier2",
                "node": "spark-b",
                "path": "~/dgx-spark-playbooks/nvidia/playbook-comfyui",
                "models": ["Qwen/Qwen-Image-2.1"],
            }
        }}
        manager = WorkloadManager(self.cfg, registry)
        rows = manager.installed_status()
        self.assertEqual(1, len(rows))
        self.assertEqual("recipe", rows[0]["kind"])
        self.assertEqual("prepared", rows[0]["status"])
        self.assertEqual(["remove"], rows[0]["actions"])
        self.assertIn("playbook-comfyui", rows[0]["path"])

    def test_playbook_record_refuses_start_stop_restart(self):
        registry = mock.Mock()
        registry.state = {"installations": {
            "creative-tier2": {"type": "playbook", "workload_id": "creative-tier2", "node": "spark-b"}
        }}
        manager = WorkloadManager(self.cfg, registry)
        with self.assertRaisesRegex(RuntimeError, "prepared guided recipe"):
            manager.control("creative-tier2", "start")

    def test_bad_nested_container_isolated_to_row(self):
        registry = mock.Mock()
        registry.state = {"installations": {
            "broken": {"containers": [42], "workload_id": "demo"}
        }}
        manager = WorkloadManager(self.cfg, registry)
        rows = manager.installed_status()
        self.assertEqual(1, len(rows))
        self.assertIn(rows[0]["status"], {"recorded", "degraded"})


ROOT_DIR = Path(__file__).resolve().parents[1]


class ModernModelTests(unittest.TestCase):
    def _nodes(self):
        from command_center.executor import Node
        return [Node.from_dict({"name": f"spark-{i}", "management_ip": f"192.0.2.{i}", "role": r, "local": i == 1}, "u")
                for i, r in ((1, "controller"), (2, "worker"))]

    def test_catalog_has_no_errors(self):
        from command_center.manifests import Catalog
        self.assertEqual(Catalog().errors, [])

    def test_new_profiles_deploy_from_their_manifest(self):
        from command_center import profile_deployer as pd
        nodes = self._nodes()
        self.assertTrue(pd.is_automatic("two-spark-qwen4-muse"))
        self.assertEqual(pd._desired("two-spark-flash-next", nodes),
                         [{"node": "cluster", "workload": "qwen38-flash-next-vllm-cluster"}])
        self.assertEqual([x["workload"] for x in pd._desired("two-spark-qwen4-muse", nodes)],
                         ["qwen4-35b-vllm", "muse-glimmer-15-vllm"])

    def _vllm_command(self, workload):
        from types import SimpleNamespace
        from unittest import mock
        from command_center import native_workloads as nw
        from command_center.manifests import Catalog
        m = Catalog().workloads[workload]
        sent = []
        ok = SimpleNamespace(returncode=0, stdout="", stderr="")
        with mock.patch.object(nw, "Executor") as ex, mock.patch.object(nw, "ensure_docker"), \
                mock.patch.object(nw, "known_gpu_workloads", return_value=[]), \
                mock.patch.object(nw, "_api_key", return_value="k"), mock.patch.object(nw, "_hf_env", return_value=""), \
                mock.patch.object(nw, "capture_digest"), mock.patch.object(nw, "_wait_http", return_value=True):
            ex.return_value.command.side_effect = lambda c, **k: sent.append(c) or ok
            nw.install_vllm(self._nodes()[0], m["models"][0], workload_id=workload, runtime=m["runtime"])
        import shlex
        return shlex.split(next(c for c in sent if "docker run" in c))

    def test_openai_images_get_one_entrypoint_and_valid_json(self):
        import json
        args = self._vllm_command("muse-glimmer-15-vllm")
        i = args.index("vllm/vllm-openai:muse-glimmer-15", args.index("run"))
        self.assertEqual(args[i - 2:i + 3], ["--entrypoint", "vllm", "vllm/vllm-openai:muse-glimmer-15", "serve",
                                             "meta-models/Muse-Glimmer-1.5-30B-NVFP4"])
        self.assertEqual(args[args.index("--max-model-len") + 1], "auto")
        self.assertEqual(json.loads(args[args.index("--speculative-config") + 1])["method"], "dflash")

    def test_nvidia_image_command_is_unchanged(self):
        args = self._vllm_command("qwen36-agent-vllm")
        i = args.index("serve")
        self.assertEqual(args[i - 1:i + 2], ["vllm", "serve", "nvidia/Qwen3.6-35B-A3B-NVFP4"])
        self.assertNotIn("--entrypoint", args)

    def test_recipe_lifecycle_and_secret_handling(self):
        from types import SimpleNamespace
        from unittest import mock
        from command_center import cluster_engine as ce
        from command_center.manifests import Catalog
        calls = []
        def fake(cmd, **kw):
            calls.append((cmd, kw["env"]))
            return SimpleNamespace(returncode=0)
        with mock.patch.object(ce, "_nodes", return_value=self._nodes()), mock.patch.object(ce, "stop_known_gpu_workloads"), \
                mock.patch.object(ce, "_api_key", return_value="topsecret"), mock.patch.object(ce, "_hf_token", return_value=""), \
                mock.patch.object(ce, "Registry"), mock.patch.object(ce.subprocess, "run", side_effect=fake):
            rec = ce.install_recipe_cluster(Catalog().workloads["qwen38-flash-next-vllm-cluster"])
            ce.stop_distributed(rec, [], remove=True)
        self.assertEqual(rec["models"], ["qwen3.8-flash-next"])
        self.assertEqual(rec["distributed"]["start"], ["start", "--yes"])
        self.assertEqual(calls[0][0][2:], ["install", "--yes", "--worker", "u@192.0.2.2"])
        self.assertEqual(calls[1][0][2:], ["remove"])
        self.assertTrue(Path(calls[0][0][1]).is_file())
        self.assertNotIn("topsecret", " ".join(calls[0][0]))
        self.assertEqual(calls[0][1]["QWEN_SPARK_API_KEY"], "topsecret")

    def test_gateway_keeps_a_conversation_on_one_worker(self):
        from types import SimpleNamespace
        from unittest import mock
        from command_center import gateway as gw
        rows = [(f"w@{i}", {"endpoint": f"http://h{i}/v1", "models": ["m"]}) for i in (1, 2)]
        def turn(first, n):
            return {"model": "m", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": first}]
                    + [{"role": "assistant", "content": "x"}] * n}
        with mock.patch.object(gw, "_services", return_value=rows), mock.patch.object(gw, "load_secrets", return_value={}), \
                mock.patch.object(gw.requests, "get", return_value=SimpleNamespace(status_code=200)):
            def pick(first, n): return gw._choose("chat", model="m", affinity=gw._conversation_key(turn(first, n)))[0]
            a, b = pick("one", 0), pick("two", 0)
            self.assertNotEqual(a, b)
            self.assertEqual({pick("one", n) for n in range(1, 6)}, {a})
            with mock.patch.object(gw, "_services", return_value=[r for r in rows if r[0] != a]):
                self.assertEqual(pick("one", 7), b)

    def test_every_pair_recipe_is_complete(self):
        from command_center.manifests import Catalog
        from command_center.native_workloads import KNOWN_CONTAINERS, KNOWN_UNITS
        recipes = [w["recipe"] for w in Catalog().workloads.values() if w["handler"] == "recipe_cluster"]
        self.assertEqual(len(recipes), 5)
        for r in recipes:
            self.assertTrue(Path(ROOT_DIR, "recipes", r["script"]).is_file())
            # Whatever a recipe starts has to be found again when another model needs the GPUs.
            self.assertTrue(set(r.get("containers", [])) <= set(KNOWN_CONTAINERS))
            self.assertTrue(r.get("containers") or r.get("unit") in KNOWN_UNITS)

    def test_sparkdash_units_follow_the_deployment(self):
        from command_center.sparkdash import desired_units
        nodes = self._nodes()
        pair = {"c@cluster": {"node": "spark-1", "nodes": ["spark-1", "spark-2"], "distributed": {"tp": 2},
                              "models": ["m"], "capabilities": ["chat"], "endpoint": "http://192.0.2.1:8000/v1"}}
        head, worker = desired_units(nodes, pair)
        self.assertEqual((head["role"], head["llmPorts"], worker["role"], worker["workerHeadId"]),
                         ("head", [8000], "worker", "spark-1"))
        farm = {f"w@{n.name}": {"node": n.name, "capabilities": ["chat"], "endpoint": f"http://{n.management_ip}:8000/v1"} for n in nodes}
        self.assertEqual([(u["role"], u["llmPorts"]) for u in desired_units(nodes, farm)], [("standalone", [8000])] * 2)

    def test_script_recipe_runs_the_pinned_commit(self):
        import os, subprocess, tempfile
        from types import SimpleNamespace
        from unittest import mock
        from command_center import native_workloads as nw
        with tempfile.TemporaryDirectory() as tmp:
            home, repo = Path(tmp, "home"), Path(tmp, "demo.git")
            home.mkdir(); repo.mkdir()
            git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()
            git("init", "-q")
            Path(repo, "start.sh").write_text('#!/bin/sh\necho "$1 $PORT $(cat $HOME/k/api.key)" >"$HOME/ran"\n'.replace("\\n", "\n")); Path(repo, "start.sh").chmod(0o755)
            git("add", "."); git("commit", "-qm", "one"); commit = git("rev-parse", "HEAD")
            Path(repo, "start.sh").write_text("exit 9"); git("commit", "-qam", "two")
            bindir = Path(tmp, "bin"); bindir.mkdir(); Path(bindir, "docker").write_text("#!/bin/sh\n"); Path(bindir, "docker").chmod(0o755)
            seen = []
            def command(cmd, timeout=0, input_text=None):
                seen.append(cmd)
                return subprocess.run(["bash", "-c", cmd], input=input_text, text=True, capture_output=True,
                                      env={"HOME": str(home), "PATH": f"{bindir}:{os.environ['PATH']}"})
            m = {"id": "x", "name": "Demo", "recipe": {"repo": str(repo), "commit": commit, "start": ["./start.sh", "restart"],
                 "api_key_file": "k/api.key", "env": {"PORT": "8000"}, "container": "demo", "port": 8000, "served_model": "D"}}
            with mock.patch.object(nw, "Executor", return_value=SimpleNamespace(command=command)), mock.patch.object(nw, "ensure_docker"), \
                    mock.patch.object(nw, "known_gpu_workloads", return_value=[]), mock.patch.object(nw, "_api_key", return_value="sekret"), \
                    mock.patch.object(nw, "_hf_env", return_value=""):
                r = nw.install_script_recipe(self._nodes()[0], m)
            self.assertEqual(Path(home, "ran").read_text().strip(), "restart 8000 sekret")
            self.assertEqual((r.models, r.endpoint), (["D"], "http://192.0.2.1:8000/v1"))
            self.assertNotIn("sekret", seen[0])

    def test_discovery_size_uses_tensor_types(self):
        from command_center.discovery import _safetensors_bytes
        self.assertEqual(_safetensors_bytes({"parameters": {"BF16": 10, "F8_E4M3": 5}, "total": 15}), 25)
        self.assertIsNone(_safetensors_bytes({"total": 15}))

if __name__ == "__main__":
    unittest.main()


class ConnectionInfoTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "cluster": {
                "controller": "spark-a",
                "ssh_user": "sparkuser",
                "nodes": [
                    {"name": "spark-a", "management_ip": "192.168.1.10", "cluster_ip": "10.77.0.1"},
                    {"name": "spark-b", "management_ip": "192.168.1.11", "cluster_ip": "10.77.0.2"},
                ],
            },
            "web": {"port": 8787},
            "gateway": {"port": 8788},
        }

    def test_connections_expose_direct_urls_and_unique_tunnels(self):
        services = [
            {"instance": "qwen@spark-a", "name": "Qwen Image", "node": "spark-a", "endpoint": "http://192.168.1.10:8188", "status": "running", "capabilities": ["image_generation"]},
            {"instance": "qwen@spark-b", "name": "Qwen Image", "node": "spark-b", "endpoint": "http://192.168.1.11:8188", "status": "running", "capabilities": ["image_generation"]},
        ]
        info = build_connection_info(self.cfg, services)
        self.assertEqual("http://localhost:8787", info["controller"]["dashboard_local_url"])
        self.assertIn("sparkuser@192.168.1.10", info["controller"]["tunnel_command"])
        self.assertEqual("http://192.168.1.10:8188", info["services"][0]["direct_url"])
        self.assertEqual(8188, info["services"][0]["local_port"])
        self.assertEqual(8189, info["services"][1]["local_port"])
        self.assertIn("-L 8189:192.168.1.11:8188", info["services"][1]["tunnel_command"])

    def test_connection_info_preserves_v1_path(self):
        services = [{"instance": "llm", "name": "LLM", "node": "spark-a", "endpoint": "http://192.168.1.10:8000/v1", "status": "running"}]
        info = build_connection_info(self.cfg, services)
        self.assertEqual("http://localhost:8000/v1", info["services"][0]["local_url"])


class WorkbenchCatalogTests(unittest.TestCase):
    def test_catalog_exposes_models_backends_and_gateway_without_secrets(self):
        from command_center.workbench import service_catalog
        cfg = {
            "cluster": {"controller": "spark-a", "ssh_user": "tester", "nodes": [
                {"name": "spark-a", "management_ip": "192.0.2.10", "local": True},
                {"name": "spark-b", "management_ip": "192.0.2.11", "local": False},
            ]},
            "gateway": {"enabled": True, "port": 8788},
        }
        registry = mock.Mock()
        registry.state = {"installations": {
            "llm@spark-a": {
                "workload_id": "qwen38-vllm-single", "node": "spark-a",
                "endpoint": "http://192.0.2.10:8000/v1",
                "models": ["Qwen/Qwen3.8-27B"], "capabilities": ["chat"],
            },
            "image@spark-b": {
                "workload_id": "qwen-image21-comfyui", "node": "spark-b",
                "endpoint": "http://192.0.2.11:8188",
                "models": ["Qwen/Qwen-Image-2.1"], "capabilities": ["image_generation"],
            },
        }}
        with mock.patch("command_center.workbench._service_health", return_value=("ready", "ok")):
            data = service_catalog(cfg, registry)
        self.assertEqual("http://localhost:8788/v1", data["gateway"]["browser_url"])
        self.assertEqual({"vllm", "comfyui"}, {x["backend"] for x in data["services"]})
        self.assertTrue(any(x["id"] == "Qwen/Qwen3.8-27B" and x["kind"] == "chat" for x in data["models"]))
        self.assertTrue(any(x["id"] == "Qwen/Qwen-Image-2.1" and x["kind"] == "image" for x in data["models"]))
        self.assertNotIn("api_key", json.dumps(data).lower())

    def test_custom_endpoint_validation_rejects_embedded_credentials(self):
        from command_center.workbench import validate_custom_endpoint
        self.assertEqual("http://127.0.0.1:8000/v1", validate_custom_endpoint("http://127.0.0.1:8000/v1/"))
        with self.assertRaises(ValueError):
            validate_custom_endpoint("ftp://example.com")
        with self.assertRaises(ValueError):
            validate_custom_endpoint("http://user:pass@example.com")


class WorkbenchHistoryTests(unittest.TestCase):
    def test_chat_history_persists_messages_and_settings(self):
        import command_center.workbench_history as wh
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with mock.patch.object(wh, "DATA_DIR", base), mock.patch.object(wh, "DB", base / "workbench.db"):
                conv = wh.create_conversation(
                    "tester", title="Hello", model="Qwen/demo", connection="gateway",
                    system_prompt="Be concise", settings={"temperature": 0.3},
                )
                wh.append_message(conv["id"], "user", "Hello")
                wh.append_message(conv["id"], "assistant", "Hi", {"instance": "llm@spark-a"})
                loaded = wh.get_conversation(conv["id"])
                self.assertEqual(2, len(loaded["messages"]))
                self.assertEqual(0.3, loaded["settings"]["temperature"])
                self.assertEqual("llm@spark-a", loaded["messages"][1]["metadata"]["instance"])
                self.assertEqual(1, len(wh.list_conversations("tester")))
                self.assertTrue(wh.delete_conversation(conv["id"]))


class WorkbenchRoutingTests(unittest.TestCase):
    def test_job_queue_can_pin_a_requested_instance(self):
        cfg = {"cluster": {"ssh_user": "tester", "nodes": [
            {"name": "spark-a", "management_ip": "192.0.2.10", "local": True},
            {"name": "spark-b", "management_ip": "192.0.2.11", "local": False},
        ]}}
        rec_a = {"workload_id": "qwen38-vllm-single", "node": "spark-a", "endpoint": "http://a:8000/v1", "models": ["model-a"], "capabilities": ["chat"]}
        rec_b = {"workload_id": "qwen38-vllm-single", "node": "spark-b", "endpoint": "http://b:8000/v1", "models": ["model-b"], "capabilities": ["chat"]}
        ok = mock.Mock(status_code=200)
        with mock.patch("command_center.job_queue._instances_for", return_value=[("a", rec_a), ("b", rec_b)]), \
             mock.patch("command_center.job_queue._busy_nodes", return_value=set()), \
             mock.patch("command_center.config.load_config", return_value=cfg), \
             mock.patch("command_center.inventory.collect_cluster", return_value=[
                 {"name":"spark-a","reachable":True,"memory":{"available":100},"gpu":{"utilization_pct":0},"services":{}},
                 {"name":"spark-b","reachable":True,"memory":{"available":100},"gpu":{"utilization_pct":0},"services":{}},
             ]), \
             mock.patch("command_center.model_library.library", return_value=[]), \
             mock.patch("command_center.job_queue.requests.get", return_value=ok):
            ident, rec, decision = job_queue._choose_instance("llm", "b", "model-b")
        self.assertEqual("b", ident)
        self.assertEqual("spark-b", rec["node"])
        self.assertIn("Pinned", decision["reason"])

    def test_gateway_model_selection_targets_matching_service(self):
        import command_center.gateway as gateway
        registry = mock.Mock()
        registry.state = {"installations": {
            "a": {"workload_id":"qwen38-vllm-single","endpoint":"http://a:8000/v1","models":["model-a"],"capabilities":["chat"]},
            "b": {"workload_id":"qwen38-vllm-single","endpoint":"http://b:8000/v1","models":["model-b"],"capabilities":["chat"]},
        }}
        ok = mock.Mock(status_code=200)
        with mock.patch("command_center.gateway.Registry", return_value=registry), \
             mock.patch("command_center.gateway.requests.get", return_value=ok):
            ident, rec = gateway._choose("chat", model="model-b")
        self.assertEqual("b", ident)
        self.assertEqual(["model-b"], rec["models"])


class WorkbenchApiTests(unittest.TestCase):
    def test_image_workbench_splits_variations_into_independent_jobs(self):
        from fastapi.testclient import TestClient
        import command_center.webapp as webapp
        import command_center.reconciler as reconciler

        cfg = {
            "web": {"require_auth": False},
            "cluster": {"name": "test", "controller": "spark-a", "ssh_user": "tester", "nodes": []},
            "gateway": {"enabled": True, "port": 8788},
            "monitoring": {},
        }
        submitted = []
        def fake_submit(kind, prompt, params, **kwargs):
            submitted.append((kind, prompt, params, kwargs))
            return {"id": f"job-{len(submitted)}", "status": "queued", "kind": kind, "prompt": prompt, "params": params}

        with mock.patch.object(webapp, "load_config", return_value=cfg), \
             mock.patch.object(webapp, "start_scheduler"), \
             mock.patch.object(webapp, "stop_scheduler"), \
             mock.patch.object(webapp, "start_operation_worker"), \
             mock.patch.object(webapp, "stop_operation_worker"), \
             mock.patch.object(reconciler, "start"), \
             mock.patch.object(reconciler, "stop"), \
             mock.patch.object(webapp, "job_submit", side_effect=fake_submit):
            with TestClient(webapp.app) as client:
                response = client.post("/api/workbench/images", json={
                    "prompt": "test image", "model": "Qwen/Qwen-Image-2.1",
                    "connection": "gateway", "count": 4,
                    "settings": {"size": "1024x1024", "seed": -1},
                })
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(4, len(submitted))
        self.assertTrue(all(item[0] == "image" for item in submitted))
        self.assertTrue(all(item[2]["n"] == 1 for item in submitted))
        self.assertTrue(all(item[2]["_dgxcc_model"] == "Qwen/Qwen-Image-2.1" for item in submitted))

    def test_direct_workbench_image_job_pins_service(self):
        from fastapi.testclient import TestClient
        import command_center.webapp as webapp
        import command_center.reconciler as reconciler
        cfg = {"web": {"require_auth": False}, "cluster": {"nodes": []}, "gateway": {"port": 8788}, "monitoring": {}}
        captured = {}
        def fake_submit(kind, prompt, params, **kwargs):
            captured.update(params)
            return {"id": "job-1", "status": "queued"}
        with mock.patch.object(webapp, "load_config", return_value=cfg), \
             mock.patch.object(webapp, "start_scheduler"), mock.patch.object(webapp, "stop_scheduler"), \
             mock.patch.object(webapp, "start_operation_worker"), mock.patch.object(webapp, "stop_operation_worker"), \
             mock.patch.object(reconciler, "start"), mock.patch.object(reconciler, "stop"), \
             mock.patch.object(webapp, "job_submit", side_effect=fake_submit):
            with TestClient(webapp.app) as client:
                response = client.post("/api/workbench/images", json={
                    "prompt":"x", "model":"m", "connection":"direct", "instance":"img@spark-b", "count":1,
                })
        self.assertEqual(200, response.status_code)
        self.assertEqual("img@spark-b", captured["_dgxcc_instance"])
        self.assertEqual("m", captured["_dgxcc_model"])

    def test_inpaint_requires_source_and_mask_and_preserves_media_ids(self):
        from fastapi.testclient import TestClient
        import command_center.webapp as webapp
        import command_center.reconciler as reconciler
        cfg = {"web": {"require_auth": False}, "cluster": {"nodes": []}, "gateway": {"port": 8788}, "monitoring": {}}
        captured = {}
        def fake_submit(kind, prompt, params, **kwargs):
            captured.update(params)
            return {"id": "job-1", "status": "queued"}
        media = lambda ident: {"id": ident, "owner": "local-admin", "path": "/tmp/x.png"}
        with mock.patch.object(webapp, "load_config", return_value=cfg), \
             mock.patch.object(webapp, "start_scheduler"), mock.patch.object(webapp, "stop_scheduler"), \
             mock.patch.object(webapp, "start_operation_worker"), mock.patch.object(webapp, "stop_operation_worker"), \
             mock.patch.object(reconciler, "start"), mock.patch.object(reconciler, "stop"), \
             mock.patch.object(webapp, "image_get_media", side_effect=lambda ident: media(ident)), \
             mock.patch.object(webapp, "job_submit", side_effect=fake_submit):
            with TestClient(webapp.app) as client:
                response = client.post("/api/workbench/images", json={
                    "mode":"inpaint", "prompt":"replace it", "model":"m", "connection":"gateway",
                    "source_upload":"img-source", "mask_upload":"img-mask", "settings":{"denoise":0.8},
                })
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("inpaint", captured["_dgxcc_mode"])
        self.assertEqual("img-source", captured["_dgxcc_source_upload"])
        self.assertEqual("img-mask", captured["_dgxcc_mask_upload"])

    def test_video_workbench_splits_variations_and_keeps_source_upload(self):
        from fastapi.testclient import TestClient
        import command_center.webapp as webapp
        import command_center.reconciler as reconciler
        cfg = {"web": {"require_auth": False}, "cluster": {"nodes": []}, "gateway": {"port": 8788}, "monitoring": {}}
        submitted = []
        def fake_submit(kind, prompt, params, **kwargs):
            submitted.append((kind, prompt, params, kwargs))
            return {"id": f"job-{len(submitted)}", "status": "queued"}
        with mock.patch.object(webapp, "load_config", return_value=cfg), \
             mock.patch.object(webapp, "start_scheduler"), mock.patch.object(webapp, "stop_scheduler"), \
             mock.patch.object(webapp, "start_operation_worker"), mock.patch.object(webapp, "stop_operation_worker"), \
             mock.patch.object(reconciler, "start"), mock.patch.object(reconciler, "stop"), \
             mock.patch.object(webapp, "image_get_media", return_value={"id":"img-source","owner":"local-admin"}), \
             mock.patch.object(webapp, "job_submit", side_effect=fake_submit):
            with TestClient(webapp.app) as client:
                response = client.post("/api/workbench/video", json={
                    "prompt":"animate this", "model":"Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                    "connection":"direct", "instance":"wan@spark-a", "mode":"video_i2v",
                    "source_upload":"img-source", "count":2,
                    "settings":{"width":832,"height":480,"num_frames":33,"fps":16,"seed":-1},
                })
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(2, len(submitted))
        self.assertTrue(all(x[0] == "video_i2v" for x in submitted))
        self.assertTrue(all(x[2]["_dgxcc_source_upload"] == "img-source" for x in submitted))
        self.assertTrue(all(x[2]["_dgxcc_instance"] == "wan@spark-a" for x in submitted))

    def test_editor_routes_and_media_routes_are_registered(self):
        import command_center.webapp as webapp
        paths = {route.path for route in webapp.app.routes}
        for path in {
            "/api/workbench/image/options", "/api/workbench/media",
            "/api/workbench/media/{media_id}", "/api/workbench/media/{media_id}/info",
            "/api/jobs/{job_id}/image-info", "/api/jobs/{job_id}/output/{index}",
        }:
            self.assertIn(path, paths)


class WorkbenchChatTests(unittest.TestCase):
    def test_stream_chat_reports_actual_gateway_instance(self):
        import command_center.workbench as wb
        import command_center.workbench_history as wh
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            response = mock.MagicMock()
            response.status_code = 200
            response.headers = {"X-DGXCC-Instance": "llm@spark-b"}
            response.iter_lines.return_value = [
                'data: {"choices":[{"delta":{"content":"Hi"}}]}',
                'data: [DONE]',
            ]
            response.__enter__.return_value = response
            response.__exit__.return_value = False
            with mock.patch.object(wh, "DATA_DIR", base), mock.patch.object(wh, "DB", base / "workbench.db"), \
                 mock.patch("command_center.workbench.chat_target", return_value=("http://gateway/v1/chat/completions", {"Authorization":"Bearer x"}, "", "gateway")), \
                 mock.patch("command_center.workbench.requests.post", return_value=response):
                events = [json.loads(x.decode("utf-8")) for x in wb.stream_chat({"prompt":"Hello", "model":"model-a"}, "tester")]
                conv_id = next(x["conversation_id"] for x in events if x["type"] == "meta")
                saved = wh.get_conversation(conv_id)
        metas = [x for x in events if x["type"] == "meta"]
        self.assertEqual("llm@spark-b", metas[-1]["instance"])
        self.assertEqual("Hi", saved["messages"][-1]["content"])
        self.assertEqual("llm@spark-b", saved["messages"][-1]["metadata"]["instance"])

    def test_nonstream_compare_completion_reports_gateway_route(self):
        from command_center.workbench import complete_chat
        response = mock.Mock(status_code=200)
        response.json.return_value = {
            "model": "model-a",
            "choices": [{"message": {"content": "hello"}}],
            "dgxcc": {"instance": "llm@spark-a", "node": "spark-a"},
            "usage": {"completion_tokens": 1},
        }
        with mock.patch("command_center.workbench.chat_target", return_value=("http://gateway/v1/chat/completions", {"Authorization":"Bearer x"}, "", "gateway")), \
             mock.patch("command_center.workbench.requests.post", return_value=response) as post:
            result = complete_chat({"prompt":"Hi", "model":"model-a", "settings":{"temperature":0.2}})
        self.assertEqual("hello", result["content"])
        self.assertEqual("llm@spark-a", result["instance"])
        sent = post.call_args.kwargs["json"]
        self.assertFalse(sent["stream"])
        self.assertEqual("model-a", sent["model"])
        self.assertEqual("user", sent["messages"][-1]["role"])


class ImageModelManagerTests(unittest.TestCase):
    def test_image_asset_category_inference(self):
        from command_center.image_models import infer_category
        self.assertEqual("checkpoint", infer_category("dream-model.safetensors"))
        self.assertEqual("vae", infer_category("vae/model.safetensors"))
        self.assertEqual("lora", infer_category("loras/editorial_lora.safetensors"))
        self.assertEqual("upscaler", infer_category("4x-UltraSharp.pth"))
        self.assertEqual("text_encoder", infer_category("text_encoder/t5xxl_fp16.safetensors"))
        self.assertEqual("vae", infer_category("ae.safetensors"))
        self.assertEqual("text_encoder", infer_category("split_files/text_encoders/mistral_3_small_flux2_fp8.safetensors"))
        self.assertEqual("diffusion_model", infer_category("split_files/diffusion_models/flux2_dev_fp8mixed.safetensors"))
        self.assertEqual("diffusion_model", infer_category("flux-2-klein-4b-fp8.safetensors"))

    def test_image_component_package_installs_selected_roles_in_one_operation(self):
        from command_center import image_models
        components = [
            {"repo":"owner/model", "source_file":"weights/model.safetensors", "category":"diffusion_model"},
            {"repo":"owner/model", "source_file":"text/qwen.safetensors", "category":"text_encoder"},
            {"repo":"owner/model", "source_file":"vae/vae.safetensors", "category":"vae"},
        ]
        installed = [
            {"filename":"model.safetensors"}, {"filename":"qwen.safetensors"}, {"filename":"vae.safetensors"},
        ]
        with mock.patch.object(image_models, "install_asset", side_effect=installed) as install:
            result = image_models.install_package("spark-a", components, package_name="Demo package")
        self.assertEqual(3, install.call_count)
        self.assertEqual(3, result["component_count"])
        self.assertEqual("Demo package", result["package_name"])
        self.assertTrue(result["ready"])

    def test_image_asset_validation_blocks_path_traversal(self):
        from command_center.image_models import _safe_repo, _safe_remote_file
        self.assertEqual("owner/model", _safe_repo("owner/model"))
        with self.assertRaises(ValueError):
            _safe_repo("https://huggingface.co/owner/model")
        with self.assertRaises(ValueError):
            _safe_remote_file("../secret.safetensors")
        with self.assertRaises(ValueError):
            _safe_remote_file("README.md")

    def test_image_asset_download_uses_quiet_hf_path_output(self):
        import inspect
        from command_center import image_models
        source = inspect.getsource(image_models.install_asset)
        self.assertIn('hf download "$DGXCC_REPO" "$DGXCC_FILE" --quiet', source)
        self.assertIn('test -s "$src"', source)
        self.assertIn('HF_HUB_DISABLE_UPDATE_CHECK=1', source)

    def test_checkpoint_graph_is_automatic1111_style_core_pipeline(self):
        graph = build_checkpoint_prompt(
            "product photo", "sdxl.safetensors", size="1024x1024",
            negative_prompt="blurry", seed=42, cfg=7.0,
        )
        self.assertEqual("CheckpointLoaderSimple", graph["1"]["class_type"])
        self.assertEqual("sdxl.safetensors", graph["1"]["inputs"]["ckpt_name"])
        self.assertTrue(any(v.get("class_type") == "CLIPTextEncode" for v in graph.values()))
        self.assertTrue(any(v.get("class_type") == "KSampler" for v in graph.values()))
        self.assertTrue(any(v.get("class_type") == "SaveImage" for v in graph.values()))

    def test_checkpoint_img2img_uses_checkpoint_vae_and_denoise(self):
        graph = build_checkpoint_img2img_prompt(
            "make it cinematic", "sd15.safetensors", "input.png", denoise=0.55,
        )
        self.assertTrue(any(v.get("class_type") == "VAEEncode" for v in graph.values()))
        sampler = next(v for v in graph.values() if v.get("class_type") == "KSampler")
        self.assertEqual(0.55, sampler["inputs"]["denoise"])

    def test_image_model_api_routes_exist(self):
        from command_center.webapp import app
        routes = {route.path for route in app.routes}
        required = {
            "/api/models/image/assets", "/api/models/image/categories",
            "/api/models/image/search", "/api/models/image/repo",
            "/api/models/image/install", "/api/models/image/remove",
            "/api/models/image/families", "/api/models/image/family/plan",
            "/api/models/image/family/install", "/api/settings/huggingface",
            "/api/settings/huggingface/access", "/api/jobs/{job_id}", "/api/jobs/cleanup",
        }
        self.assertTrue(required.issubset(routes))


class VideoWorkbenchTests(unittest.TestCase):
    def test_video_model_catalog_contains_wan_modes(self):
        from command_center.video_models import SUPPORTED_VIDEO_MODELS
        modes = {x["mode"] for x in SUPPORTED_VIDEO_MODELS}
        self.assertIn("video_t2v", modes)
        self.assertIn("video_i2v", modes)
        self.assertTrue(all(x.get("workload_id") for x in SUPPORTED_VIDEO_MODELS))

    def test_video_runtime_defaults_follow_wan_modes(self):
        from command_center import workbench
        from unittest.mock import patch
        t2v = {"workload_id":"wan22-t2v-omni","endpoint":"http://x:8091","models":["Wan-AI/Wan2.2-T2V-A14B-Diffusers"],"capabilities":["video_t2v"],"node":"spark-a"}
        i2v = {"workload_id":"wan22-i2v-omni","endpoint":"http://x:8091","models":["Wan-AI/Wan2.2-I2V-A14B-Diffusers"],"capabilities":["video_i2v"],"node":"spark-a"}
        with patch.object(workbench, "resolve_service", return_value=("t2v@spark-a", t2v)):
            row = workbench.video_runtime_options(model=t2v["models"][0])
            self.assertTrue(row["features"]["text_to_video"])
            self.assertEqual(row["defaults"]["flow_shift"], 5.0)
        with patch.object(workbench, "resolve_service", return_value=("i2v@spark-a", i2v)):
            row = workbench.video_runtime_options(model=i2v["models"][0])
            self.assertTrue(row["features"]["image_to_video"])
            self.assertEqual(row["defaults"]["flow_shift"], 12.0)

    def test_video_routes_exist(self):
        from command_center.webapp import app
        paths = {r.path for r in app.routes}
        self.assertIn("/api/workbench/video/runtime", paths)
        self.assertIn("/api/models/video/catalog", paths)
        self.assertIn("/api/models/video/deploy", paths)

class IntegrationGuideTests(unittest.TestCase):
    def test_guides_expose_stable_gateway_and_examples(self):
        from command_center.integration_guides import build_guides
        cfg = {"cluster":{"controller":"spark-a","ssh_user":"user","nodes":[{"name":"spark-a","management_ip":"192.168.1.10"}]},"web":{"port":8787},"gateway":{"port":8788}}
        workbench = {"gateway":{"browser_url":"http://localhost:8788/v1"},"models":[{"kind":"chat","id":"model-a"},{"kind":"image","id":"image-a"},{"kind":"video","id":"video-a"}]}
        data = build_guides(cfg, [], workbench)
        self.assertEqual("http://localhost:8788/v1", data["gateway"]["base_url"])
        self.assertTrue(any(x["path"] == "/v1/chat/completions" for x in data["gateway"]["endpoints"]))
        self.assertTrue(any("model-a" in x.get("code", "") for x in data["examples"]))

    def test_guides_include_direct_service_tunnel(self):
        from command_center.integration_guides import build_guides
        cfg = {"cluster":{"controller":"spark-a","ssh_user":"user","nodes":[{"name":"spark-a","management_ip":"192.168.1.10"}]},"web":{"port":8787},"gateway":{"port":8788}}
        services = [{"instance":"comfy@spark-a","name":"ComfyUI","workload_id":"qwen-image21-comfyui","node":"spark-a","endpoint":"http://192.168.1.10:8188","status":"ready","capabilities":["image"]}]
        data = build_guides(cfg, services, {"gateway":{"browser_url":"http://localhost:8788/v1"},"models":[]})
        self.assertEqual("http://192.168.1.10:8188", data["direct_services"][0]["direct_url"])
        self.assertIn("ssh -N -L", data["direct_services"][0]["tunnel_command"])

    def test_api_key_and_guide_routes_exist(self):
        from command_center.webapp import app
        paths = {r.path for r in app.routes}
        self.assertTrue({"/api/guides","/api/settings/gateway-key","/api/settings/gateway-key/reveal","/api/settings/gateway-key/rotate"}.issubset(paths))

    def test_guide_payload_never_contains_gateway_secret(self):
        from command_center.integration_guides import build_guides
        cfg = {"cluster":{"controller":"spark-a","ssh_user":"user","nodes":[{"name":"spark-a","management_ip":"192.168.1.10"}]},"web":{"port":8787},"gateway":{"port":8788}}
        payload = str(build_guides(cfg, [], {"gateway":{"browser_url":"http://localhost:8788/v1"},"models":[]}))
        self.assertIn("YOUR_COMMAND_CENTER_API_KEY", payload)
        self.assertNotIn("vllm_api_key", payload)


class ResourceManagementTests(unittest.TestCase):
    def test_resource_reservations_and_drain_are_persistent(self):
        from command_center import resources
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resources.json"
            with mock.patch.object(resources, "RESOURCE_STATE_FILE", path):
                resources.set_drain("spark-a", True, "maintenance")
                self.assertTrue(resources.node_policy("spark-a")["drained"])
                resources.set_drain("spark-a", False, "")
                rec = resources.reserve("demo", "spark-a", memory_gb=16, gpu_fraction=.5, ports=[8000])
                self.assertEqual(16, rec["memory_gb"])
                with self.assertRaisesRegex(RuntimeError, "Port reservation conflict"):
                    resources.reserve("other", "spark-a", ports=[8000])
                self.assertEqual(1, resources.release("demo"))

    def test_placement_rejects_drained_or_overcommitted_node(self):
        manifest = {"id": "demo", "resources": {"memory_gb": 32, "gpu_fraction": .5}}
        snapshots = [{"name":"a","reachable":True,"memory":{"available":64*1024**3},"gpu":{"utilization_pct":1},"services":{}}]
        resource_rows = [{"name":"a","drained":True,"memory_schedulable_gb":64,"gpu_schedulable_fraction":1,"reserved_ports":[],"published_ports":[]}]
        rows = score_nodes(manifest, snapshots, [], resource_rows=resource_rows)
        self.assertFalse(rows[0]["eligible"])
        self.assertTrue(any("drained" in p for p in rows[0]["penalties"]))


class WorkflowTests(unittest.TestCase):
    def test_workflow_definition_supports_output_handoff_steps(self):
        from command_center import workflows
        definition = workflows.validate_definition({"steps":[
            {"id":"generate","type":"job","with":{"kind":"image","prompt":"cat"}},
            {"id":"wait","type":"delay","with":{"seconds":0}},
        ]})
        self.assertEqual(["generate","wait"], [x["id"] for x in definition["steps"]])
        resolved = workflows._resolve("{{steps.generate.output_path}}", {"steps":{"generate":{"output_path":"/tmp/a.png"}}})
        self.assertEqual("/tmp/a.png", resolved)

    def test_v48_api_routes_exist(self):
        from command_center.webapp import app
        paths = {r.path for r in app.routes}
        for path in {"/api/resources","/api/universal-workloads","/api/workflows","/api/workflow-runs"}:
            self.assertIn(path, paths)


class V5Flux2Tests(unittest.TestCase):
    def test_flux2_graph_uses_split_loaders_not_checkpoint_loader(self):
        graph = build_flux2_prompt("editorial product photo", seed=42)
        types = {row.get("class_type") for row in graph.values()}
        self.assertIn("UNETLoader", types)
        self.assertIn("CLIPLoader", types)
        self.assertIn("VAELoader", types)
        self.assertIn("Flux2Scheduler", types)
        self.assertIn("EmptyFlux2LatentImage", types)
        self.assertIn("SamplerCustomAdvanced", types)
        self.assertNotIn("CheckpointLoaderSimple", types)
        unet = next(row for row in graph.values() if row.get("class_type") == "UNETLoader")
        self.assertEqual("flux2_dev_fp8mixed.safetensors", unet["inputs"]["unet_name"])

    def test_flux2_reference_graph_uses_native_reference_latent(self):
        graph = build_flux2_prompt("keep the product, change the studio", reference_images=["a.png", "b.png"])
        self.assertEqual(2, sum(1 for row in graph.values() if row.get("class_type") == "ReferenceLatent"))
        self.assertEqual(2, sum(1 for row in graph.values() if row.get("class_type") == "VAEEncode"))

    def test_flux2_family_is_recognized_and_componentized(self):
        from command_center import image_families
        family = image_families.detect_family("black-forest-labs/FLUX.2-dev")
        self.assertEqual("flux2-dev", family["id"])
        with mock.patch.object(image_families, "repo_access", return_value={"accessible": True, "reason": "public"}):
            data = image_families.plan("flux2-dev")
        self.assertEqual("flux2:flux2_dev_fp8mixed.safetensors", data["ready_model_id"])
        self.assertEqual(["diffusion_model", "text_encoder", "vae"], [x["category"] for x in data["requirements"]])

    def test_flux2_klein_family_is_recognized_and_packages_all_parts(self):
        from command_center import image_families
        family = image_families.detect_family("black-forest-labs/FLUX.2-klein-4B")
        self.assertEqual("flux2-klein-4b", family["id"])
        with mock.patch.object(image_families, "repo_access", return_value={"accessible": True, "reason": "public"}):
            data = image_families.plan("flux2-klein-4b")
        self.assertEqual("flux2:flux-2-klein-4b-fp8.safetensors", data["ready_model_id"])
        self.assertEqual(3, len(data["requirements"]))
        self.assertEqual(["diffusion_model", "text_encoder", "vae"], [x["category"] for x in data["requirements"]])
        self.assertEqual("qwen_3_4b.safetensors", data["requirements"][1]["destination"])
        self.assertTrue(all(x["approx_bytes"] > 0 for x in data["requirements"]))

    def test_flux2_klein_graph_uses_cfg_guider_and_qwen_encoder(self):
        graph = build_flux2_prompt(
            "editorial product photo",
            diffusion_model="flux-2-klein-4b-fp8.safetensors",
            text_encoder="qwen_3_4b.safetensors",
            vae_name="flux2-vae.safetensors",
            steps=4,
            cfg=1.0,
            seed=42,
        )
        types = {row.get("class_type") for row in graph.values()}
        self.assertIn("CFGGuider", types)
        self.assertNotIn("BasicGuider", types)
        self.assertNotIn("FluxGuidance", types)
        self.assertNotIn("CheckpointLoaderSimple", types)
        self.assertEqual("qwen_3_4b.safetensors", graph["2"]["inputs"]["clip_name"])
        self.assertEqual(4, graph["9"]["inputs"]["steps"])
        self.assertEqual(1.0, graph["5"]["inputs"]["cfg"])

    def test_runtime_flux2_klein_is_assembled_as_one_image_engine(self):
        from command_center import comfy_api
        def info(_endpoint, node, timeout=4):
            combos = {
                "UNETLoader": ("unet_name", ["flux-2-klein-4b-fp8.safetensors"]),
                "CLIPLoader": ("clip_name", ["qwen_3_4b.safetensors"]),
                "VAELoader": ("vae_name", ["flux2-vae.safetensors"]),
                "KSampler": ("sampler_name", ["euler"]),
                "CheckpointLoaderSimple": ("ckpt_name", ["ae.safetensors"]),
            }
            if node in combos:
                field, values = combos[node]
                return {"input": {"required": {field: [values]}}}
            if node in {"CLIPTextEncode","CFGGuider","EmptyFlux2LatentImage","Flux2Scheduler","RandomNoise","KSamplerSelect","SamplerCustomAdvanced","VAEDecode","SaveImage","ReferenceLatent","VAEEncode","LoadImage"}:
                return {"input": {"required": {}}}
            return {}
        comfy_api._OPTIONS_CACHE.clear()
        with mock.patch.object(comfy_api, "_specific_object_info", side_effect=info):
            options = comfy_api.runtime_options("http://spark:8188", force=True)
        names = {x["id"]: x for x in options["image_models"]}
        row = names["flux2:flux-2-klein-4b-fp8.safetensors"]
        self.assertEqual("Flux 2 Klein 4B", row["name"])
        self.assertEqual("flux2-klein", row["family"])
        self.assertEqual("qwen_3_4b.safetensors", row["components"]["text_encoder"])
        self.assertEqual(4, row["defaults"]["steps"])
        self.assertEqual(1.0, row["defaults"]["cfg"])
        self.assertNotIn("checkpoint:ae.safetensors", names)

    def test_runtime_flux2_is_named_model_not_safetensor_format(self):
        from command_center import comfy_api
        def info(_endpoint, node, timeout=4):
            combos = {
                "UNETLoader": ("unet_name", ["flux2_dev_fp8mixed.safetensors"]),
                "CLIPLoader": ("clip_name", ["mistral_3_small_flux2_fp8.safetensors"]),
                "VAELoader": ("vae_name", ["flux2-vae.safetensors"]),
                "KSampler": ("sampler_name", ["euler"]),
                "CheckpointLoaderSimple": ("ckpt_name", ["ae.safetensors", "sdxl.safetensors"]),
            }
            if node in combos:
                field, values = combos[node]
                return {"input": {"required": {field: [values]}}}
            if node in {"CLIPTextEncode","FluxGuidance","EmptyFlux2LatentImage","Flux2Scheduler","RandomNoise","BasicGuider","KSamplerSelect","SamplerCustomAdvanced","VAEDecode","SaveImage","ReferenceLatent","VAEEncode","LoadImage"}:
                return {"input": {"required": {}}}
            return {}
        comfy_api._OPTIONS_CACHE.clear()
        with mock.patch.object(comfy_api, "_specific_object_info", side_effect=info):
            options = comfy_api.runtime_options("http://spark:8188", force=True)
        names = {x["id"]: x for x in options["image_models"]}
        self.assertIn("flux2:flux2_dev_fp8mixed.safetensors", names)
        self.assertEqual("Flux 2 Dev", names["flux2:flux2_dev_fp8mixed.safetensors"]["name"])
        self.assertNotIn("checkpoint:ae.safetensors", names)
        self.assertTrue(options["features"]["flux2_text_to_image"])


class V5AutomationTests(unittest.TestCase):
    def test_workflow_schedule_and_webhook_trigger_are_persistent(self):
        from command_center import workflows
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "workflows.db"
            with mock.patch.object(workflows, "WORKFLOWS_DB", db):
                wf = workflows.create("Scheduled", {"steps":[{"id":"wait","type":"delay","with":{"seconds":0}}]}, owner="tester")
                schedule = workflows.create_schedule(wf["id"], {"type":"interval","every_seconds":300}, owner="tester")
                self.assertEqual("interval", schedule["kind"])
                self.assertTrue(schedule["next_run_at"])
                hook = workflows.create_hook(wf["id"], owner="tester")
                self.assertTrue(hook["secret"])
                fired = workflows.fire_hook(hook["id"], hook["secret"], {"hello":"world"})
                self.assertEqual("webhook", fired["trigger_type"])
                self.assertEqual(hook["id"], fired["trigger_id"])

    def test_event_store_and_channel_redaction(self):
        from command_center import events
        secret_store = {"notification_channels": []}
        def load(): return dict(secret_store)
        def save(value): secret_store.clear(); secret_store.update(value)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(events, "EVENTS_DB", Path(tmp) / "events.db"), \
             mock.patch.object(events, "load_secrets", side_effect=load), \
             mock.patch.object(events, "save_secrets", side_effect=save):
            channel = events.save_channel({"type":"webhook","name":"Ops","url":"https://example.com/hooks/super-secret-token"})
            self.assertNotIn("super-secret-token", channel["target"])
            evt = events.emit("workflow.failed", "Failure", "boom", severity="error")
            rows = events.list_events()
            self.assertEqual(evt["id"], rows[0]["id"])
            self.assertEqual(1, rows[0]["deliveries"].get("pending"))

    def test_v5_control_plane_routes_exist(self):
        from command_center.webapp import app
        paths = {r.path for r in app.routes}
        required = {
            "/api/universal-templates", "/api/workflow-templates",
            "/api/workflows/{workflow_id}/schedules", "/api/workflows/{workflow_id}/hooks",
            "/hooks/{hook_id}", "/api/events", "/api/notification-channels",
        }
        self.assertTrue(required.issubset(paths))

    def test_universal_templates_cover_new_gateway_capabilities(self):
        from command_center.universal_templates import catalog
        capabilities = {c for row in catalog() for c in row.get("spec", {}).get("capabilities", [])}
        self.assertTrue({"embeddings","rerank","stt","tts","vision"}.issubset(capabilities))

    def test_gateway_v5_routes_exist(self):
        from command_center.gateway import app
        paths = {r.path for r in app.routes}
        self.assertTrue({"/v1/embeddings","/v1/rerank","/v1/vision","/v1/audio/speech","/v1/audio/transcriptions"}.issubset(paths))

class MonitoringHotfixTests(unittest.TestCase):
    def _cfg(self):
        return {
            "cluster": {
                "controller": "spark-a",
                "ssh_user": "tester",
                "nodes": [
                    {"name": "spark-a", "management_ip": "127.0.0.1", "local": True},
                ],
            },
            "monitoring": {
                "enabled": True,
                "dcgm_port": 9400,
                "node_exporter_port": 9100,
                "prometheus_port": 9090,
                "grafana_port": 3000,
            },
        }

    def test_grafana_pin_uses_current_repository(self):
        data = json.loads((ROOT / "BACKEND_VERSIONS.json").read_text(encoding="utf-8"))
        self.assertEqual("grafana/grafana:13.2.2", data["grafana"])

    def test_monitoring_start_reconciles_missing_stack_instead_of_docker_start(self):
        cfg = self._cfg()
        registry = mock.Mock()
        registry.state = {"installations": {"monitoring-stack": {
            "type": "monitoring",
            "node": "spark-a",
            "nodes": ["spark-a"],
            "containers": [
                {"node": "spark-a", "name": "dgx-prometheus"},
                {"node": "spark-a", "name": "dgx-grafana"},
            ],
        }}}
        manager = WorkloadManager(cfg, registry)
        with mock.patch("command_center.monitoring.reconcile_monitoring", return_value=["repaired"]) as reconcile, \
             mock.patch("command_center.config.load_secrets", return_value={}), \
             mock.patch("command_center.config.save_config"):
            messages = manager.control("monitoring-stack", "start")
        self.assertEqual(["repaired"], messages)
        reconcile.assert_called_once()
        registry.event.assert_called_once()

    def test_monitoring_stop_ignores_absent_containers_via_stack_handler(self):
        cfg = self._cfg()
        registry = mock.Mock()
        registry.state = {"installations": {"monitoring-stack": {"type": "monitoring", "node": "spark-a"}}}
        manager = WorkloadManager(cfg, registry)
        with mock.patch("command_center.monitoring.stop_monitoring", return_value=["stopped"]) as stop:
            messages = manager.control("monitoring-stack", "stop")
        self.assertEqual(["stopped"], messages)
        stop.assert_called_once()


class V52UpgradeFrameworkTests(unittest.TestCase):
    def test_migration_plan_is_version_ordered(self):
        from command_center.migrations import plan_migrations
        rows = plan_migrations("4.8.0", "5.2.0")
        self.assertEqual(
            ["5.0.0-normalize-config", "5.1.1-monitoring-reconcile", "5.2.0-upgrade-framework"],
            [row["id"] for row in rows],
        )
        self.assertEqual(["5.2.0-upgrade-framework"], [row["id"] for row in plan_migrations("5.1.1", "5.2.0")])

    def test_repair_replays_applicable_migrations(self):
        from command_center.migrations import plan_migrations
        rows = plan_migrations("5.2.0", "5.2.0", repair=True)
        ids = {row["id"] for row in rows}
        self.assertIn("5.1.1-monitoring-reconcile", ids)
        self.assertIn("5.2.0-upgrade-framework", ids)

    def test_upgrade_scripts_are_packaged(self):
        self.assertTrue((ROOT / "upgrade").exists())
        self.assertTrue((ROOT / "windows" / "upgrade-command-center.ps1").exists())
        self.assertIn("--rollback", (ROOT / "upgrade").read_text(encoding="utf-8"))
        self.assertIn("--controller-only", (ROOT / "upgrade").read_text(encoding="utf-8"))

    def test_upgrade_preview_api_exists(self):
        from command_center.webapp import app
        paths = {r.path for r in app.routes}
        self.assertIn("/api/updates/plan", paths)

    def test_v52_config_schema_has_upgrade_defaults(self):
        from command_center.config import DEFAULT_CONFIG
        self.assertEqual(4, DEFAULT_CONFIG["schema"])
        self.assertEqual(3, DEFAULT_CONFIG["upgrades"]["keep_snapshots"])
        self.assertTrue(DEFAULT_CONFIG["upgrades"]["reconcile_infrastructure"])

    def test_upgrade_plan_detects_installed_version_workers_and_only_needed_migration(self):
        from command_center import upgrade_engine
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            app = base / "app"; app.mkdir()
            (app / "VERSION").write_text("5.1.1\n", encoding="utf-8")
            cfgdir = base / "config"; cfgdir.mkdir()
            (cfgdir / "config.json").write_text(json.dumps({"cluster":{"nodes":[
                {"name":"controller","local":True,"role":"controller"},
                {"name":"worker","local":False,"role":"worker"},
            ]}}), encoding="utf-8")
            with mock.patch.object(upgrade_engine, "APP", app), mock.patch.object(upgrade_engine, "CONFIG_DIR", cfgdir):
                plan = upgrade_engine.plan_upgrade(ROOT)
            self.assertEqual("5.1.1", plan["installed_version"])
            self.assertEqual("5.3.0", plan["package_version"])
            self.assertEqual(1, plan["workers"])
            self.assertEqual(["5.2.0-upgrade-framework"], [m["id"] for m in plan["migrations"]])


    def test_same_version_plan_is_a_noop(self):
        from command_center import upgrade_engine
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            app = base / "app"; app.mkdir()
            (app / "VERSION").write_text("5.3.0\n", encoding="utf-8")
            cfgdir = base / "config"; cfgdir.mkdir()
            (cfgdir / "config.json").write_text(json.dumps({"cluster":{"nodes":[
                {"name":"controller","local":True,"role":"controller"},
                {"name":"worker","local":False,"role":"worker"},
            ]}}), encoding="utf-8")
            with mock.patch.object(upgrade_engine, "APP", app), mock.patch.object(upgrade_engine, "CONFIG_DIR", cfgdir):
                plan = upgrade_engine.plan_upgrade(ROOT)
            self.assertEqual("same-version", plan["status"])
            self.assertEqual([], plan["migrations"])
            self.assertEqual(1, len(plan["actions"]))
            self.assertIn("No changes required", plan["actions"][0])

    def test_upgrade_same_version_with_closed_stdin_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            app = home / ".local" / "share" / "dgx-spark-command-center" / "app"
            app.mkdir(parents=True)
            (app / "VERSION").write_text("5.3.0\n", encoding="utf-8")
            cfg = home / ".config" / "dgx-spark-command-center"
            cfg.mkdir(parents=True)
            (cfg / "config.json").write_text(json.dumps({"cluster":{"nodes":[{"name":"controller","local":True,"role":"controller"}]}}), encoding="utf-8")
            env = dict(os.environ)
            env["HOME"] = str(home)
            proc = subprocess.run(
                [str(ROOT / "upgrade")],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30,
            )
            self.assertEqual(0, proc.returncode, proc.stderr)
            self.assertIn("Mode:              already current", proc.stdout)
            self.assertIn("Already up to date: 5.3.0", proc.stdout)
            self.assertNotIn("Update 1 worker", proc.stdout)
            self.assertNotIn("Traceback", proc.stdout + proc.stderr)
            self.assertNotIn("EOFError", proc.stdout + proc.stderr)

    def test_upgrade_noninteractive_requires_yes_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            app = home / ".local" / "share" / "dgx-spark-command-center" / "app"
            app.mkdir(parents=True)
            (app / "VERSION").write_text("5.1.1\n", encoding="utf-8")
            cfg = home / ".config" / "dgx-spark-command-center"
            cfg.mkdir(parents=True)
            (cfg / "config.json").write_text(json.dumps({"cluster":{"nodes":[{"name":"controller","local":True,"role":"controller"}]}}), encoding="utf-8")
            env = dict(os.environ)
            env["HOME"] = str(home)
            proc = subprocess.run(
                [str(ROOT / "upgrade")],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30,
            )
            self.assertEqual(2, proc.returncode)
            combined = proc.stdout + proc.stderr
            self.assertIn("non-interactive", combined)
            self.assertIn("--yes", combined)
            self.assertNotIn("Traceback", combined)
            self.assertNotIn("EOFError", combined)

    def test_upgrade_snapshot_captures_control_plane_sqlite_databases(self):
        from command_center import upgrade_engine
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            app = base / "app"; app.mkdir()
            (app / "VERSION").write_text("5.1.1\n", encoding="utf-8")
            cfg = base / "config"; cfg.mkdir(); (cfg / "config.json").write_text("{}", encoding="utf-8")
            data = base / "data"; data.mkdir()
            db = sqlite3.connect(data / "jobs.db"); db.execute("create table demo(x)"); db.execute("insert into demo values (1)"); db.commit(); db.close()
            snaps = base / "snaps"
            with mock.patch.object(upgrade_engine, "APP", app), \
                 mock.patch.object(upgrade_engine, "CONFIG_DIR", cfg), \
                 mock.patch.object(upgrade_engine, "DATA_DIR", data), \
                 mock.patch.object(upgrade_engine, "SNAPSHOT_DIR", snaps), \
                 mock.patch.object(upgrade_engine, "VENV", base / "missing-venv"), \
                 mock.patch.object(upgrade_engine, "UNIT_DIR", base / "units"):
                snap = upgrade_engine.create_snapshot("5.1.1")
            copied = sqlite3.connect(snap / "data" / "jobs.db")
            try:
                self.assertEqual(1, copied.execute("select count(*) from demo").fetchone()[0])
            finally:
                copied.close()
