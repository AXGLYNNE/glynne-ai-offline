import json
import os
import tempfile
import unittest

from glynne_ax_fit.hardware import GpuInfo, HardwareProfile
from glynne_ax_local.cli import _pick_model_interactively, main as cli_main
from glynne_ax_local.device_tools import execute_device_action, parse_device_calls
from glynne_ax_local.mcp_server import handle_mcp_request
from glynne_ax_local.memory import MemoryGraphSDK, execute_code_mode
from glynne_ax_local.runtime import LocalProfile
from glynne_ax_local.selector import select_optimal_model


def _make_hw(ram_gb: float, vram_gb: float = 0.0, backend: str = "cpu") -> HardwareProfile:
    gpus = (
        [
            GpuInfo(
                name="Test GPU",
                vendor="Test",
                vram_total_gb=vram_gb,
                vram_free_gb=vram_gb,
                backend=backend,
                unified_memory=(backend == "metal"),
            )
        ]
        if vram_gb > 0
        else []
    )
    return HardwareProfile(
        os_name="Linux",
        os_version="6.8",
        arch="x86_64",
        cpu_name="Test CPU",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        simd_flags=["AVX2"],
        ram_total_gb=ram_gb,
        ram_available_gb=ram_gb * 0.85,
        gpus=gpus,
        total_vram_gb=vram_gb,
        free_vram_gb=vram_gb,
        primary_backend=backend if gpus else "cpu",
        ram_bandwidth_gbs=40.0,
        vram_bandwidth_gbs=300.0 if gpus else 40.0,
        runtimes_installed=[],
    )


class TestGlynneAxLocal(unittest.TestCase):
    def test_selects_model_under_30_percent_on_16gb_mac(self):
        hw = _make_hw(ram_gb=24.0, vram_gb=18.0, backend="metal")
        _, best, _ = select_optimal_model(hw=hw, max_mem_pct=30.0)
        self.assertLessEqual(best.mem_usage_pct, 30.0)
        self.assertNotEqual(best.run_mode, "OOM")

    def test_low_end_4gb_pc_falls_back_to_lightest_without_oom(self):
        hw = _make_hw(ram_gb=4.0, vram_gb=0.0, backend="cpu")
        _, best, _ = select_optimal_model(hw=hw, max_mem_pct=30.0)
        self.assertNotEqual(best.run_mode, "OOM")
        self.assertLessEqual(best.file_size_gb, 1.5)

    def test_cli_status_unconfigured(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_profile = os.path.join(tmpdir, "profile.json")
            with patch("glynne_ax_local.cli.PROFILE_PATH", fake_profile), patch(
                "glynne_ax_local.cli.load_saved_profile", return_value=None
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(["--status"])
                self.assertEqual(rc, 0)
                data = json.loads(buf.getvalue())
                self.assertFalse(data["configured"])

    def test_local_profile_roundtrip(self):
        prof = LocalProfile(
            model_id="bartowski/Phi-3.5-mini-instruct-GGUF",
            model_name="Phi-3.5 Mini 3.8B",
            filename="Phi-3.5-mini-instruct-Q4_K_M.gguf",
            model_path="/tmp/Phi-3.5-mini-instruct-Q4_K_M.gguf",
            quant="Q4_K_M",
            mem_usage_pct=24.5,
            run_mode="CPU (RAM)",
            context_tokens=8192,
            ngl=0,
            threads=4,
            runtime_bin="llama-server",
            runtime_kind="llama-server",
        )
        restored = LocalProfile.from_dict(prof.to_dict())
        self.assertEqual(restored.model_name, "Phi-3.5 Mini 3.8B")
        self.assertEqual(restored.mem_usage_pct, 24.5)

    def test_cli_purge_removes_temp_home(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_home = os.path.join(tmpdir, ".glynne")
            models_dir = os.path.join(fake_home, "models")
            os.makedirs(models_dir, exist_ok=True)
            with open(os.path.join(models_dir, "dummy.gguf"), "wb") as f:
                f.write(b"0" * 1024)

            with patch("glynne_ax_local.runtime.GLYNNE_HOME", fake_home), patch(
                "glynne_ax_local.runtime.shutil.which", return_value=None
            ):
                rc = cli_main(["--purge", "--yes"])
                self.assertEqual(rc, 0)
                self.assertFalse(os.path.exists(fake_home))

    def test_memory_graph_code_mode_sandbox_and_prune(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sdk = MemoryGraphSDK(base_dir=tmpdir)
            res = execute_code_mode(
                """
mem.upsert("ax-fit", "proyecto", "Herramienta CLI para auditar hardware LLM.", tags=["python", "pypi"])
mem.upsert("vercel-old", "deploy", "Deploy antiguo v0.1.", tags=["vercel"])
mem.upsert("vercel-new", "deploy", "Deploy v0.2 con 100vw.", tags=["vercel"], links=[("replaces", "vercel-old"), ("part_of", "ax-fit")])
print(len(mem.query("vercel", hops=1)))
""",
                sdk=sdk,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["stdout"], "3")
            self.assertTrue(os.path.isfile(sdk.map_path))

            pruned = sdk.prune(min_score=0.25)
            self.assertIn("vercel-old", pruned["removed"])
            self.assertEqual(pruned["remaining_nodes"], 2)

            bad = execute_code_mode("import subprocess\nsubprocess.run(['ls'])", sdk=sdk)
            self.assertFalse(bad["ok"])
            self.assertIn("AST bloqueado", bad["error"])

    def test_mcp_server_code_mode_tool(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sdk = MemoryGraphSDK(base_dir=tmpdir)
            listed = handle_mcp_request({"id": 1, "method": "tools/list"}, sdk=sdk)
            tools = listed["result"]["tools"]
            self.assertEqual(len(tools), 1)
            self.assertEqual(tools[0]["name"], "run_memory_code")

            called = handle_mcp_request(
                {
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "run_memory_code",
                        "arguments": {
                            "code": 'mem.upsert("user-pref", "preferencia", "Usa macOS M5 Pro y Python.", tags=["mac"]); print("saved")'
                        },
                    },
                },
                sdk=sdk,
            )
            self.assertFalse(called["result"]["isError"])
            payload = json.loads(called["result"]["content"][0]["text"])
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["stdout"], "saved")

    def test_interactive_picker_selects_user_choice(self):
        from unittest.mock import patch

        hw = _make_hw(ram_gb=24.0, vram_gb=18.0, backend="metal")
        _, rec, evals = select_optimal_model(hw=hw, max_mem_pct=30.0)
        with patch("glynne_ax_local.cli.sys.stdin.isatty", return_value=True), patch(
            "builtins.input", return_value="2"
        ):
            picked = _pick_model_interactively(rec, evals, max_mem_pct=30.0, auto_select=False)
            self.assertNotEqual(picked.model_id, rec.model_id)

    def test_native_device_tools_and_code_mode_pc_sdk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_out = (
                'Creando carpeta...\n'
                f'<action>{{"name": "mkdir", "args": {{"path": "{tmpdir}/proyecto"}}}}</action>\n'
                f'<action>{{"name": "write_file", "args": {{"path": "{tmpdir}/proyecto/hola.txt", "content": "ok"}}}}</action>'
            )
            clean, calls = parse_device_calls(model_out)
            self.assertEqual(clean, "Creando carpeta...")
            self.assertEqual(len(calls), 2)
            for c in calls:
                res = execute_device_action(c["name"], c["args"])
                self.assertTrue(res["ok"])

            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "proyecto", "hola.txt")))

            sdk = MemoryGraphSDK(base_dir=os.path.join(tmpdir, "mem"))
            cm = execute_code_mode(
                f'pc.mkdir("{tmpdir}/desde_cm"); mem.upsert("dir", "fs", "creado"); print(pc.read_file("{tmpdir}/proyecto/hola.txt")["content"])',
                sdk=sdk,
            )
            self.assertTrue(cm["ok"], cm)
            self.assertEqual(cm["stdout"], "ok")
            self.assertTrue(os.path.isdir(os.path.join(tmpdir, "desde_cm")))

    def test_gguf_header_validation_and_sensitive_path_guard(self):
        from glynne_ax_local.device_tools import is_sensitive_path
        from glynne_ax_local.runtime import verify_gguf_header

        with tempfile.TemporaryDirectory() as tmpdir:
            good = os.path.join(tmpdir, "good.gguf")
            bad = os.path.join(tmpdir, "bad.gguf")
            with open(good, "wb") as f:
                f.write(b"GGUF\x03\x00\x00\x00")
            with open(bad, "wb") as f:
                f.write(b"<html>502</html>")
            self.assertTrue(verify_gguf_header(good))
            self.assertFalse(verify_gguf_header(bad))

        self.assertTrue(is_sensitive_path("/Users/test/.ssh/id_rsa"))
        self.assertTrue(is_sensitive_path("/Users/test/app/.env"))
        self.assertFalse(is_sensitive_path("/Users/test/Desktop/notas.md"))

        res = execute_device_action(
            "read_file",
            {"path": "~/.ssh/id_rsa"},
            confirm_cb=lambda _: False,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("cancelled"))


if __name__ == "__main__":
    unittest.main()
