"""Automatic downloader and process manager for native llama-server (C++ binary).

Provides high-performance, slot-parallel, prefix-cached local LLM inference
with zero Python GIL overhead and 100% self-contained binaries.
"""

import hashlib
import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional, Dict, Any
import httpx

logger = logging.getLogger(__name__)

DEFAULT_RELEASE_TAG = "b12172"
DEFAULT_DOWNLOAD_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{DEFAULT_RELEASE_TAG}/"
    f"llama-{DEFAULT_RELEASE_TAG}-bin-ubuntu-x64.tar.gz"
)
# From the GitHub release asset digest; update together with DEFAULT_RELEASE_TAG.
DEFAULT_DOWNLOAD_SHA256 = "4496c40c11710b520a745bd9845a47fc91c8d42077c4069130a075d08d4718f1"
BIN_DIR = Path(__file__).resolve().parent / "bin" / "llama-cpp"
# Vulkan build of the same release: runs the model on the GPU (Intel Arc / AMD / NVIDIA iGPU or dGPU).
# On an Arc iGPU it read prompts ~4x faster than 12 CPU threads (benchmark: 1806 vs 426 tok/s).
VULKAN_BIN_DIR = BIN_DIR.parent / "llama-cpp-vulkan"
VULKAN_DOWNLOAD_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{DEFAULT_RELEASE_TAG}/"
    f"llama-{DEFAULT_RELEASE_TAG}-bin-ubuntu-vulkan-x64.tar.gz"
)
VULKAN_DOWNLOAD_SHA256 = "a513b1808c81c60693897f5acac8d6b6b80e3c4cb8573c96ffbbfe872a412556"
SERVER_BIN_NAME = "llama-server"
DEFAULT_PORT = 8088


def gpu_available() -> bool:
    """True when the machine exposes a GPU render node (absent in VMs without GPU passthrough)."""
    return any(Path("/dev/dri").glob("renderD*"))


def use_vulkan() -> bool:
    """LLAMA_BACKEND=vulkan|cpu forces a backend; the default 'auto' uses Vulkan when a GPU is present."""
    choice = os.environ.get("LLAMA_BACKEND", "auto").lower()
    if choice in ("vulkan", "cpu"):
        return choice == "vulkan"
    return gpu_available()


def get_llama_server_binary() -> Optional[Path]:
    """Find local llama-server binary if available (the Vulkan build first when a GPU is used)."""
    if use_vulkan():
        vulkan_bin = VULKAN_BIN_DIR / SERVER_BIN_NAME
        return vulkan_bin if vulkan_bin.is_file() and os.access(vulkan_bin, os.X_OK) else None

    # 1. Local bin/llama-cpp directory
    local_bin = BIN_DIR / SERVER_BIN_NAME
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return local_bin

    # 2. Check direct bin/llama-server
    direct_bin = BIN_DIR.parent / SERVER_BIN_NAME
    if direct_bin.is_file() and os.access(direct_bin, os.X_OK):
        return direct_bin

    # 3. Check system PATH
    sys_bin = shutil.which(SERVER_BIN_NAME)
    if sys_bin:
        return Path(sys_bin)

    return None


def download_llama_server(
    dest_dir: Path = BIN_DIR,
    download_url: Optional[str] = None,
    sha256: Optional[str] = None,
) -> Path:
    """Download, verify (SHA256) and extract the precompiled llama-server C++ binary package.

    The default release is always verified; a custom `download_url` is verified when `sha256` is given.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    target_bin = dest_dir / SERVER_BIN_NAME
    if target_bin.is_file() and os.access(target_bin, os.X_OK):
        logger.info(f"llama-server already present at {target_bin}")
        return target_bin

    url = download_url or DEFAULT_DOWNLOAD_URL
    expected_sha256 = sha256 or (DEFAULT_DOWNLOAD_SHA256 if url == DEFAULT_DOWNLOAD_URL else None)
    if not expected_sha256:
        logger.warning(f"No SHA256 given for {url}; the downloaded binary will NOT be verified.")
    logger.info(f"Downloading precompiled llama-server from {url}...")

    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0))
                downloaded = 0
                digest = hashlib.sha256()
                with open(tmp_path, "wb") as f:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        f.write(chunk)
                        digest.update(chunk)
                        downloaded += len(chunk)
                        if total > 0 and downloaded % (1024 * 1024 * 5) < 65536:
                            pct = (downloaded / total) * 100
                            logger.info(f"Downloading llama-server: {pct:.1f}% ({downloaded // (1024*1024)}MB / {total // (1024*1024)}MB)")

        if expected_sha256 and digest.hexdigest() != expected_sha256.lower():
            raise RuntimeError(
                f"Checksum mismatch for {url}: expected {expected_sha256}, got {digest.hexdigest()}. "
                "Refusing to install."
            )

        logger.info(f"Extracting llama-server archive into {dest_dir}...")
        with tarfile.open(tmp_path, "r:gz") as tar:
            # Look for member paths
            members = tar.getmembers()
            # If archive has root folder like 'llama-b12172/', strip prefix
            for m in members:
                # Strip leading dir if present
                parts = Path(m.name).parts
                if len(parts) > 1 and parts[0].startswith("llama-"):
                    rel_name = Path(*parts[1:])
                else:
                    rel_name = Path(m.name)

                target_dest = dest_dir / rel_name
                if rel_name.is_absolute() or ".." in rel_name.parts:
                    logger.warning(f"Skipping unsafe archive member: {m.name}")
                    continue
                if m.isdir():
                    target_dest.mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    target_dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(m) as src, open(target_dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    target_dest.chmod(m.mode | 0o755 if "bin" in str(target_dest) or m.name.endswith(".so") or SERVER_BIN_NAME in m.name else m.mode)
                elif m.islnk() or m.issym():
                    # Handle symlink
                    target_dest.parent.mkdir(parents=True, exist_ok=True)
                    if target_dest.is_symlink() or target_dest.exists():
                        target_dest.unlink()
                    try:
                        os.symlink(m.linkname, target_dest)
                    except Exception as e:
                        logger.debug(f"Symlink failed for {m.name}: {e}")

        # Ensure executable
        if target_bin.exists():
            target_bin.chmod(0o755)

        logger.info(f"Successfully installed llama-server at: {target_bin}")
        return target_bin
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


class LlamaServerManager:
    """Manages the lifecycle of a dedicated native llama-server process."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        n_ctx: int = 16384,
        n_parallel: int = 4,
        n_threads: Optional[int] = None,
        n_threads_batch: Optional[int] = None,
        cache_ram_mib: int = int(os.environ.get("LLAMA_CACHE_RAM_MIB", "1024")),
        external_url: Optional[str] = None,
    ):
        self.host = host
        self.port = port
        self.n_ctx = n_ctx
        self.n_parallel = n_parallel
        cpus = os.cpu_count() or 4
        # Generation is memory-bound (best at ~8 threads), prompt reading is compute-bound (more helps).
        # Measured on a 16-core Core Ultra 7: tg peaked at 4-8 threads, pp kept rising to 12.
        self.n_threads = n_threads or int(os.environ.get("LLAMA_THREADS", min(8, cpus)))
        self.n_threads_batch = n_threads_batch or int(os.environ.get("LLAMA_THREADS_BATCH", min(12, cpus)))
        self.gpu_layers = int(os.environ.get("LLAMA_GPU_LAYERS", "99"))
        # An already-running llama-server (e.g. on the host, with the GPU, while the app runs in a VM).
        url = (external_url if external_url is not None else os.environ.get("LLAMA_SERVER_URL", "")).strip()
        self.external_url = url.rstrip("/").removesuffix("/v1") or None
        # llama-server's prompt cache defaults to 8 GiB of RAM and grows with every distinct prompt;
        # on an 8 GB machine that got the server OOM-killed mid-run. 1 GiB still holds the shared prefix.
        self.cache_ram_mib = cache_ram_mib
        self.process: Optional[subprocess.Popen] = None
        self._current_model_path: Optional[Path] = None
        self._lock = threading.Lock()

    @property
    def root_url(self) -> str:
        return self.external_url or f"http://{self.host}:{self.port}"

    @property
    def base_url(self) -> str:
        return f"{self.root_url}/v1"

    @property
    def health_url(self) -> str:
        return f"{self.root_url}/health"

    def build_command(self, binary_path: Path, model_path: Path, vulkan: bool) -> list:
        cmd = [
            str(binary_path),
            "-m", str(model_path),
            "--host", self.host,
            "--port", str(self.port),
            "-c", str(self.n_ctx),
            "-np", str(self.n_parallel),
            "-t", str(self.n_threads),
            "-tb", str(self.n_threads_batch),
            "--reasoning", "off",
            "--reasoning-budget", "0",
            "--reasoning-format", "none",
            "--slots",
            "--cache-ram", str(self.cache_ram_mib),
        ]
        if vulkan:
            cmd += ["-ngl", str(self.gpu_layers)]
        return cmd

    def is_healthy(self) -> bool:
        """Check if server is responding and ready to accept requests."""
        try:
            with httpx.Client(timeout=2.0) as client:
                r = client.get(self.health_url)
                if r.status_code == 200:
                    data = r.json()
                    status = data.get("status", "")
                    # "ok" or "no slot available" means model is loaded and ready
                    return status in ["ok", "no slot available"]
                return False
        except Exception:
            return False

    def ensure_server(
        self,
        model_path: Path,
        wait_ready: bool = True,
        timeout: int = 45,
    ) -> str:
        """Ensure llama-server binary is present and server is actively running."""
        with self._lock:
            if self.is_healthy():
                return self.base_url
            if self.external_url:
                raise RuntimeError(f"External llama-server at {self.external_url} (LLAMA_SERVER_URL) is not reachable.")

            vulkan = use_vulkan()
            binary_path = get_llama_server_binary()
            if not binary_path:
                binary_path = (
                    download_llama_server(VULKAN_BIN_DIR, VULKAN_DOWNLOAD_URL, VULKAN_DOWNLOAD_SHA256)
                    if vulkan
                    else download_llama_server()
                )

            model_path = Path(model_path).resolve()
            if not model_path.is_file():
                raise FileNotFoundError(f"Model file not found: {model_path}")

            # If a process was previously started by us and died, clean up
            if self.process is not None and self.process.poll() is not None:
                self.process = None

            log_dir = Path(__file__).resolve().parent / "logs"
            log_dir.mkdir(exist_ok=True)
            log_file = log_dir / "llama-server.log"

            cmd = self.build_command(binary_path, model_path, vulkan)

            logger.info(
                f"Starting native llama-server on port {self.port} with {self.n_parallel} slots "
                f"({'Vulkan GPU' if vulkan else 'CPU'})..."
            )
            logger.info(f"Command: {' '.join(cmd)}")

            with open(log_file, "a") as log_fp:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=log_fp,
                    stderr=subprocess.STDOUT,
                    cwd=str(binary_path.parent),
                    start_new_session=True,
                )

            self._current_model_path = model_path

            if wait_ready:
                start_t = time.time()
                logger.info("Waiting for llama-server to load model and report healthy...")
                while time.time() - start_t < timeout:
                    if self.is_healthy():
                        elapsed = time.time() - start_t
                        logger.info(f"llama-server is online and healthy after {elapsed:.1f}s.")
                        return self.base_url
                    if self.process.poll() is not None:
                        code = self.process.returncode
                        raise RuntimeError(f"llama-server exited prematurely with code {code}. Check {log_file}")
                    time.sleep(0.5)

                raise TimeoutError(f"llama-server did not become healthy within {timeout}s. Check {log_file}")

            return self.base_url

    def stop(self):
        """Stop managed llama-server process."""
        # ensure_server holds the lock while a model loads (up to its timeout); don't wait that out on shutdown.
        locked = self._lock.acquire(timeout=2)
        try:
            if self.process is not None and self.process.poll() is None:
                logger.info(f"Stopping llama-server (PID {self.process.pid})...")
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                self.process = None
        finally:
            if locked:
                self._lock.release()

    def get_status(self) -> Dict[str, Any]:
        """Return server status metadata."""
        healthy = self.is_healthy()
        binary = get_llama_server_binary()
        return {
            "backend": "external" if self.external_url else ("vulkan" if use_vulkan() else "cpu"),
            "external_url": self.external_url,
            "binary_installed": binary is not None,
            "binary_path": str(binary) if binary else None,
            "running": healthy,
            "port": self.port,
            "base_url": self.base_url,
            "model_path": str(self._current_model_path) if self._current_model_path else None,
            "slots": self.n_parallel,
            "pid": self.process.pid if self.process and self.process.poll() is None else None,
        }


# Global singleton instance
llama_server = LlamaServerManager()
