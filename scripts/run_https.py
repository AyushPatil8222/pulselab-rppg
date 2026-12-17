"""Generate a local self-signed HTTPS cert (if missing) and launch PulseLab on 0.0.0.0:8000."""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
from pathlib import Path


def get_lan_ip() -> str:
    """Detect the active LAN/Wi-Fi IPv4 address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def find_openssl() -> str:
    """Locate openssl executable on PATH or common Anaconda location."""
    found = shutil.which("openssl")
    if found:
        return found
    fallback = Path(r"C:\ProgramData\anaconda3\Library\bin\openssl.exe")
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError("openssl.exe not found. Install OpenSSL or add it to PATH.")


def ensure_cert(cert_dir: Path, lan_ip: str) -> tuple[Path, Path]:
    """Generate self-signed cert.pem and key.pem if not already present."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "cert.pem"
    key_path = cert_dir / "key.pem"
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path

    openssl = find_openssl()
    cnf_path = cert_dir / "openssl.cnf"
    cnf_path.write_text(
        "[req]\n"
        "distinguished_name = req_dn\n"
        "x509_extensions = v3_req\n"
        "prompt = no\n\n"
        "[req_dn]\n"
        f"CN = {lan_ip}\n\n"
        "[v3_req]\n"
        f"subjectAltName = DNS:localhost,IP:127.0.0.1,IP:{lan_ip}\n",
        encoding="utf-8",
    )
    cmd = [
        openssl,
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-days",
        "365",
        "-nodes",
        "-config",
        str(cnf_path),
    ]
    subprocess.run(cmd, check=True)
    return cert_path, key_path


def main() -> None:
    lan_ip = get_lan_ip()
    cert_path, key_path = ensure_cert(Path("certs"), lan_ip)
    print("\n=== PulseLab Local HTTPS Server ===")
    print(f"Open on iPhone Safari: https://{lan_ip}:8000")
    print("Open on this PC:       https://127.0.0.1:8000")
    print("(Accept the self-signed certificate warning once in Safari.)\n")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "pulselab.app.server:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--ssl-keyfile",
            str(key_path),
            "--ssl-certfile",
            str(cert_path),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
