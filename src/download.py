"""Baixa e extrai o BreakHis em data/ (passo único, precisa de internet).

Uso:
    python src/download.py                    # baixa e extrai em data/BreaKHis_v1/
    python src/download.py --remove-archive   # idem e apaga o .tar.gz (libera ~4 GB)

Só este script acessa a rede: na avaliação oficial não há internet e as demais
etapas leem apenas o que já está em data.root. Se a conexão cair, rode de novo:
o download continua de onde parou. O sha256 do arquivo é conferido com
data.archive_sha256 (config.yaml), para todos do grupo usarem o mesmo dataset.
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import sha256  # noqa: E402
from utils import RunLog, load_config  # noqa: E402

CHUNK = 1 << 20  # 1 MB


def remote_size(url: str) -> int | None:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
        n = r.headers.get("Content-Length")
    return int(n) if n else None


def download(url: str, dest: Path) -> None:
    """Baixa url em dest, retomando um dest.part de uma tentativa anterior."""
    part = dest.with_name(dest.name + ".part")
    total = remote_size(url)
    done = part.stat().st_size if part.exists() else 0
    if total and done > total:  # .part corrompido: recomeça
        part.unlink()
        done = 0
    if not (total and done == total):
        headers = {"Range": f"bytes={done}-"} if done else {}
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
            if done and r.status != 206:  # servidor ignorou o Range: recomeça do zero
                done = 0
            if done:
                print(f"  retomando a partir de {done / 2**30:.2f} GB")
            t0, start, last = time.perf_counter(), done, -1
            with open(part, "ab" if done else "wb") as f:
                while block := r.read(CHUNK):
                    f.write(block)
                    done += len(block)
                    pct = int(done * 100 / total) if total else -1
                    if pct != last:
                        last = pct
                        mbps = (done - start) / 2**20 / max(time.perf_counter() - t0, 1e-6)
                        print(f"\r  {pct:3d}%  {done / 2**30:.2f} de {total / 2**30:.2f} GB  "
                              f"({mbps:.1f} MB/s)", end="", flush=True)
            print()
    if total and part.stat().st_size != total:
        raise SystemExit(f"Download incompleto ({part.stat().st_size} de {total} bytes). "
                         "Rode de novo para continuar.")
    part.replace(dest)


def main():
    ap = argparse.ArgumentParser(description="Baixa e extrai o BreakHis")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--remove-archive", action="store_true",
                    help="apaga o .tar.gz depois de extrair")
    args = ap.parse_args()

    cfg = load_config(args.config)
    url = cfg["data"]["url"]
    root = Path(cfg["data"]["root"])  # data/BreaKHis_v1
    dest_dir = root.parent            # o .tar.gz já contém a pasta BreaKHis_v1/
    archive = dest_dir / Path(urllib.parse.urlparse(url).path).name

    if (root / "histology_slides").is_dir():
        print(f"O dataset já está em {root}/. Nada a fazer.")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)

    run = RunLog("download", cfg)
    if not archive.exists():
        print(f"Baixando {url}")
        with run.step("download"):
            try:
                download(url, archive)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                raise SystemExit(f"\nFalha de conexão ({e}). Rode de novo: o download "
                                 "continua de onde parou.") from None
    print("Conferindo o sha256...")
    with run.step("sha256"):
        digest = sha256(archive)
    expected = cfg["data"].get("archive_sha256")
    if expected and digest != expected:
        raise SystemExit(f"sha256 diferente do esperado (config.yaml): {digest}. Apague "
                         f"{archive} e baixe de novo.")

    print(f"Extraindo em {dest_dir}/ (alguns minutos)...")
    with run.step("extract"):
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(dest_dir, filter="data")  # bloqueia caminhos absolutos e ".."
    if not (root / "histology_slides").is_dir():
        raise SystemExit(f"Extraído, mas {root}/histology_slides não existe. "
                         "Confira data.root no config.yaml.")

    run.extra.update({"url": url, "archive_bytes": archive.stat().st_size,
                      "archive_sha256": digest, "sha256_checked": bool(expected)})
    if args.remove_archive:
        archive.unlink()
    run.save(Path(cfg["paths"]["outputs"]) / "download")
    print(f"Pronto: dataset em {root}/ (sha256 {digest[:16]}...)")
    if not expected:
        print(f"Para os colegas conferirem o mesmo arquivo, coloque em config.yaml:\n"
              f"  archive_sha256: {digest}")


if __name__ == "__main__":
    main()
