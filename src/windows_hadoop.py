"""Windows Hadoop (winutils.exe / hadoop.dll) and Java/Python environment helpers."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from src.logging_utils import get_logger

logger = get_logger(__name__)


def get_project_root() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).resolve().parent.parent


def configure_windows_spark_env(project_root: Path | None = None) -> dict[str, str]:
    """Configure environment variables required for PySpark local mode on Windows.

    Sets PYSPARK_PYTHON, PYSPARK_DRIVER_PYTHON, and (on Windows) HADOOP_HOME
    pointing to the project's local hadoop folder when winutils.exe is present.

    Args:
        project_root: Optional project root path. Defaults to parent of src/.

    Returns:
        Dictionary of key environment values that were verified or configured.

    Raises:
        EnvironmentError: If Java is missing or winutils.exe is missing on Windows.
    """
    root = project_root or get_project_root()

    # Always pin Spark workers and driver to the active Python interpreter (e.g. .venv Python 3.11)
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

    java_home = os.environ.get("JAVA_HOME", "")
    java_exe = shutil.which("java")
    if not java_home and not java_exe:
        # Auto-probe common JDK 17 installation paths on Windows or Linux containers
        candidates = (
            sorted(Path("C:/Program Files/Eclipse Adoptium").glob("jdk-17*"))
            if platform.system() == "Windows"
            else [Path("/usr/lib/jvm/java-17-openjdk-amd64"), Path("/usr/lib/jvm/java-17-openjdk-arm64"), Path("/usr/lib/jvm/default-java")]
        )
        for cand in candidates:
            if cand.is_dir():
                java_home = str(cand)
                os.environ["JAVA_HOME"] = java_home
                break

    if not java_home and not shutil.which("java"):
        raise EnvironmentError(
            "Java 17 is not found. Install Eclipse Adoptium JDK 17 and set JAVA_HOME."
        )

    # Verify Java runs cleanly on both Windows and Linux
    try:
        java_bin_name = "java.exe" if platform.system() == "Windows" else "java"
        java_cmd = str(Path(java_home) / "bin" / java_bin_name) if java_home else "java"
        result = subprocess.run(
            [java_cmd, "-version"],
            capture_output=True,
            text=True,
            check=True,
        )
        java_version_output = (result.stderr or result.stdout).strip().splitlines()[0]
    except Exception as exc:
        raise EnvironmentError(f"Failed to execute Java: {exc}") from exc

    hadoop_home_str = os.environ.get("HADOOP_HOME", "")
    if platform.system() == "Windows":
        local_hadoop_dir = root / "hadoop"
        local_bin_dir = local_hadoop_dir / "bin"
        winutils_path = local_bin_dir / "winutils.exe"
        hadoop_dll_path = local_bin_dir / "hadoop.dll"

        if winutils_path.is_file():
            hadoop_home_str = str(local_hadoop_dir)
            os.environ["HADOOP_HOME"] = hadoop_home_str
            os.environ["hadoop.home.dir"] = hadoop_home_str
            current_path = os.environ.get("PATH", "")
            bin_str = str(local_bin_dir)
            if bin_str.lower() not in current_path.lower():
                os.environ["PATH"] = f"{bin_str};{current_path}"
            if not hadoop_dll_path.is_file():
                logger.warning(
                    "winutils.exe found at %s, but hadoop.dll is missing. "
                    "Some native Hadoop operations may warn.",
                    winutils_path,
                )
        elif hadoop_home_str and (Path(hadoop_home_str) / "bin" / "winutils.exe").is_file():
            logger.info("Using pre-existing HADOOP_HOME: %s", hadoop_home_str)
        else:
            raise EnvironmentError(
                f"Windows requires winutils.exe for Spark Parquet writes. "
                f"Expected at: {winutils_path}. Run the Phase 1 setup script or download winutils.exe."
            )

    info = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "java_home": java_home or "PATH",
        "java_version": java_version_output,
        "hadoop_home": hadoop_home_str,
    }
    logger.info("Configured Spark environment: %s", info)
    return info
