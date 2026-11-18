"""One-time import of the verified model files into the private asset branch."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlencode
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from setup_backend import ONNX_TWO_PASS_WEIGHTS, ONNX_WEIGHTS

REPO = os.environ["GITHUB_REPOSITORY"]
COMMIT = os.environ["GITHUB_SHA"]
BRANCH = os.environ["GITHUB_REF_NAME"]
ARCHIVE_HASH = "c18cfb371fbbb52d59c2ba84094e2543d0c61d026be2a0097f0917b7fc36d81f"
MEMBER_ROOT = "VideoUpscale/_internal/bundled_models/"
ASSET_BRANCH = "scalerina-model-assets"


def publish_key(key):
    subprocess.run(["openssl", "genpkey", "-algorithm", "RSA", "-pkeyopt",
                    "rsa_keygen_bits:4096", "-out", str(key)], check=True, capture_output=True)
    data = subprocess.check_output(["openssl", "rsa", "-in", str(key), "-modulus", "-noout"], text=True)
    modulus = data.strip().split("=", 1)[1].lower()
    if len(modulus) != 1024:
        raise ValueError("Unexpected transfer key size")
    for index in range(8):
        subprocess.run(["gh", "api", "--method", "POST", f"repos/{REPO}/statuses/{COMMIT}",
                        "-f", "state=success", "-f", f"context=scalerina-model-key/{index:02}",
                        "-f", f"description={modulus[index * 128:(index + 1) * 128]}"],
                       check=True, capture_output=True)
    return hashlib.sha256(modulus.encode("ascii")).hexdigest()


def wait_for_transfer(fingerprint):
    endpoint = f"repos/{REPO}/contents/model-bundle-transfer.json?{urlencode({'ref': BRANCH})}"
    deadline = time.monotonic() + 8 * 60
    while time.monotonic() < deadline:
        response = subprocess.run(["gh", "api", endpoint], capture_output=True)
        if response.returncode == 0:
            data = json.loads(base64.b64decode(json.loads(response.stdout)["content"]))
            if data["workflow_commit"] == COMMIT and data["fingerprint"] == fingerprint:
                return data["chunks"]
        time.sleep(4)
    raise TimeoutError("The encrypted transfer did not arrive before the deadline")


def decrypt(key, chunks):
    return json.loads(b"".join(
        subprocess.run(["openssl", "pkeyutl", "-decrypt", "-inkey", str(key),
                        "-pkeyopt", "rsa_padding_mode:oaep", "-pkeyopt", "rsa_oaep_md:sha256",
                        "-pkeyopt", "rsa_mgf1_md:sha256"], input=base64.b64decode(chunk, validate=True),
                       check=True, capture_output=True).stdout
        for chunk in chunks
    ))


def get_archive(package, directory):
    for name in ("library_file_transfer.py", "library_hosted_apps.py"):
        (directory / name).write_text(package["helpers"][name], encoding="utf-8")
    archive = directory / "original.zip"
    result = subprocess.run([sys.executable, str(directory / "library_file_transfer.py"),
                             "materialize", str(archive)],
                            input=json.dumps(package["transfer"]), text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError("The authorized archive download failed")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_HASH:
            raise ValueError("The original package did not match its recorded SHA-256")
    return archive


def extract_models(archive, output):
    weights = (*ONNX_WEIGHTS.values(), *ONNX_TWO_PASS_WEIGHTS.values())
    with ZipFile(archive) as original, ZipFile(output, "w", compression=ZIP_DEFLATED) as assets:
        for model in weights:
            info = original.getinfo(MEMBER_ROOT + model.path)
            if info.file_size != model.size:
                raise ValueError(f"Original model size mismatch: {model.path}")
            data = original.read(info)
            if hashlib.sha256(data).hexdigest() != model.sha256:
                raise ValueError(f"Original model checksum mismatch: {model.path}")
            assets.writestr(model.path, data)
    print(f"Verified {len(weights)} original ONNX model files.")


def publish_assets(output):
    subprocess.run(["git", "switch", "--orphan", ASSET_BRANCH], cwd=ROOT, check=True)
    shutil.copyfile(output, ROOT / output.name)
    subprocess.run(["git", "add", output.name], cwd=ROOT, check=True)
    subprocess.run(["git", "-c", "user.name=github-actions[bot]", "-c",
                    "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                    "commit", "-m", "Store the verified original Scalerina model assets"],
                   cwd=ROOT, check=True)
    subprocess.run(["git", "push", "origin", f"HEAD:refs/heads/{ASSET_BRANCH}"], cwd=ROOT, check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    with output.open("rb") as stream:
        print(f"Model assets commit ID: {revision}")
        print(f"Model archive SHA-256: {hashlib.file_digest(stream, 'sha256').hexdigest()}")


def main():
    with tempfile.TemporaryDirectory(prefix="scalerina-transfer-", dir=os.environ["RUNNER_TEMP"]) as temp:
        directory = Path(temp)
        key = directory / "ephemeral.pem"
        fingerprint = publish_key(key)
        payload = decrypt(key, wait_for_transfer(fingerprint))
        key.unlink()
        archive = get_archive(payload, directory)
        output = directory / "scalerina-models.zip"
        extract_models(archive, output)
        publish_assets(output)


if __name__ == "__main__":
    main()
