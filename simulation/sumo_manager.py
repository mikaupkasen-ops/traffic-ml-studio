"""SUMO Environment Detection, Binary Management, and Installation Diagnostics."""

import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, Optional


class SumoManager:
    """Manages SUMO environment, binaries detection, and execution wrappers."""

    def __init__(self, custom_sumo_home: Optional[str] = None):
        self.custom_sumo_home = custom_sumo_home
        self._cached_status: Optional[Dict] = None

    @property
    def sumo_home(self) -> Optional[Path]:
        """Resolve SUMO_HOME path from custom setting, environment, or default Windows paths."""
        if self.custom_sumo_home:
            p = Path(self.custom_sumo_home)
            if p.exists():
                return p

        env_home = os.environ.get("SUMO_HOME")
        if env_home:
            p = Path(env_home)
            if p.exists():
                return p

        # Check common Windows installation paths
        common_paths = [
            Path("C:/Program Files (x86)/Eclipse/Sumo"),
            Path("C:/Program Files/Eclipse/Sumo"),
            Path("C:/Sumo"),
            Path("C:/tools/sumo"),
            Path("D:/Sumo"),
            Path("D:/tools/sumo"),
        ]
        for p in common_paths:
            if p.exists():
                return p

        return None

    def find_binary(self, binary_name: str) -> Optional[Path]:
        """Locate a SUMO binary (e.g. 'sumo', 'sumo-gui', 'netconvert')."""
        # 1. Check in PATH first
        in_path = shutil.which(binary_name)
        if in_path:
            return Path(in_path)

        # 2. Check in SUMO_HOME/bin
        home = self.sumo_home
        if home:
            exe_name = f"{binary_name}.exe" if os.name == "nt" else binary_name
            bin_path = home / "bin" / exe_name
            if bin_path.exists():
                return bin_path

        return None

    def check_traci(self) -> bool:
        """Check if TraCI Python package is importable."""
        try:
            import traci
            return True
        except ImportError:
            # Check if tools directory in SUMO_HOME can be added to sys.path
            home = self.sumo_home
            if home:
                tools_path = home / "tools"
                if tools_path.exists():
                    import sys
                    if str(tools_path) not in sys.path:
                        sys.path.append(str(tools_path))
                    try:
                        import traci
                        return True
                    except ImportError:
                        return False
            return False

    def get_sumo_version(self, sumo_path: Optional[Path]) -> Optional[str]:
        """Get version string from SUMO binary."""
        if not sumo_path or not sumo_path.exists():
            return None
        try:
            res = subprocess.run(
                [str(sumo_path), "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            # First line typically: "Eclipse SUMO sumo Version 1.20.0"
            lines = res.stdout.strip().split("\n")
            if lines:
                return lines[0].strip()
        except Exception:
            pass
        return None

    @property
    def is_sumo_available(self) -> bool:
        """Check if native SUMO binary is available on the host system."""
        return self.get_status()["is_available"]

    def detect_environment(self, force_refresh: bool = False) -> Dict:
        """Detect and return full environment diagnostic dictionary."""
        status = self.get_status(force_refresh=force_refresh)
        return {
            "sumo_installed": status["is_available"],
            "sumo_home": status["sumo_home"],
            "binaries": {
                "sumo": status["sumo_binary"],
                "sumo-gui": status["sumo_gui_binary"],
                "netconvert": status["netconvert_binary"],
            },
            "traci_available": status["traci_available"],
            "mode": "native_sumo" if status["is_available"] else "microscopic_krauss_builtin",
            "message": f"SUMO Native Engine ({status['sumo_version']})" if status["is_available"] else "Microscopic Krauss / IDM Engine (In-App Builtin)",
            "install_guide": self.get_installation_guide(),
        }

    def get_status(self, force_refresh: bool = False) -> Dict:
        """Get comprehensive diagnostic status of SUMO installation."""
        if self._cached_status and not force_refresh:
            return self._cached_status

        home = self.sumo_home
        sumo_bin = self.find_binary("sumo")
        gui_bin = self.find_binary("sumo-gui")
        netconvert_bin = self.find_binary("netconvert")
        traci_ok = self.check_traci()
        version_str = self.get_sumo_version(sumo_bin)

        is_ready = bool(sumo_bin is not None and sumo_bin.exists())

        status = {
            "is_available": is_ready,
            "sumo_home": str(home) if home else None,
            "sumo_binary": str(sumo_bin) if sumo_bin else None,
            "sumo_gui_binary": str(gui_bin) if gui_bin else None,
            "netconvert_binary": str(netconvert_bin) if netconvert_bin else None,
            "traci_available": traci_ok,
            "sumo_version": version_str,
            "simulation_backend": "SUMO Native Engine" if is_ready else "Microscopic Krauss / IDM Engine (In-App Builtin)",
        }
        self._cached_status = status
        return status

    @staticmethod
    def get_installation_guide() -> str:
        """Return clear step-by-step Windows installation guide for SUMO."""
        return """
### 🛠️ Panduan Instalasi Eclipse SUMO pada Sistem Windows

Aplikasi **Traffic ML Studio** mendukung eksekusi mesin mikrosimulasi lalu lintas **Eclipse SUMO**. Jika binary SUMO belum terdeteksi di komputer Anda, ikuti langkah instalasi berikut:

1. **Opsi A: Menggunakan Windows Package Manager (Winget) — Paling Mudah**
   Buka terminal PowerShell (Run as Administrator), lalu jalankan:
   ```powershell
   winget install Eclipse.SUMO
   ```

2. **Opsi B: Mengunduh Installer Resmi Eclipse SUMO**
   - Kunjungi situs resmi: [https://eclipse.dev/sumo/](https://eclipse.dev/sumo/) atau laman rilis GitHub.
   - Unduh file installer Windows (misal: `sumo-win64-1.20.0.msi` atau file `.zip`).
   - Pasang pada direktori standar, contoh: `C:\\Program Files (x86)\\Eclipse\\Sumo`.

3. **Konfigurasi Environment Variable `SUMO_HOME`:**
   - Tambahkan variabel sistem baru:
     - Nama variabel: `SUMO_HOME`
     - Nilai: `C:\\Program Files (x86)\\Eclipse\\Sumo`
   - Tambahkan `%SUMO_HOME%\\bin` ke variabel sistem `PATH`.

4. **Instalasi Paket TraCI untuk Lingkungan Virtual Python Proyek:**
   Buka terminal PowerShell pada direktori proyek:
   ```powershell
   .\\venv\\Scripts\\pip.exe install traci sumolib
   ```

*Catatan: Jika SUMO belum terpasang, Traffic ML Studio secara cerdas mengaktifkan **Microscopic Krauss / IDM Simulation Engine** bawaan internal sehingga simulasi antrean, pergerakan kendaraan, dan perubahan fase sinyal tetap dapat dijalankan dan divisualisasikan secara penuh.*
"""
