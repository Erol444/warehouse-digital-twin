"""Install the published two-class RF-DETR bundle into a Roboflow workspace."""

import hashlib
import time
from pathlib import Path
from urllib.parse import quote

import requests

from cloud import Cloud

RELEASE = "https://github.com/Erol444/warehouse-digital-twin/releases/download/v2.0.0/"
ARCHIVE = "warehouse-rfdetr-nano.zip"
SHA256 = "d5d75ec7f20140204749a2d576cc5e066bbcd03ce282273230a218b90abb2a30"
NAME = "Warehouse Digital Twin Fisheye"
MODEL = "warehouse-fisheye-nano-v2"


def release_file(run, name, sha):
    path = Path(run) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
        return path
    tmp = path.with_suffix(".part")
    try:
        with requests.get(RELEASE + name, stream=True, timeout=(15, 90)) as r:
            if not r.ok:
                raise RuntimeError(f"Could not download {name} (HTTP {r.status_code})")
            with tmp.open("wb") as f:
                for block in r.iter_content(1024**2):
                    f.write(block)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Wrong SHA-256 for {name}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def upload(api, project, archive):
    info = api.call(
        "POST",
        "/models/prepareUpload",
        params=dict(
            projectIds=project, modelName=MODEL, modelType="rfdetr-nano", nocache="true"
        ),
    )
    try:
        with archive.open("rb") as f:
            # Signed storage URL. Never forward the Roboflow authorization header.
            result = requests.put(info["url"], data=f, timeout=(10, 300))
    except requests.RequestException:
        raise RuntimeError(
            "Model upload interrupted. Check the project before retrying."
        ) from None
    if not result.ok:
        raise RuntimeError(f"Weight upload returned HTTP {result.status_code}")


def provision(run, install):
    api = Cloud()
    projects = api.call("GET", "")["workspace"]["projects"]
    project = next((p for p in projects if p["name"] == NAME), None)
    if not project:
        if not install:
            raise SystemExit(
                "Run with --deploy once or pass --model-id WORKSPACE/MODEL."
            )
        release_file(run, ARCHIVE, SHA256)
        result = api.call(
            "POST",
            "/projects",
            dict(
                name=NAME,
                type="object-detection",
                license="Private",
                annotation="objects",
            ),
        )
        project = result.get("project", result)
    project_id = project["id"].split("/")[-1]
    endpoint = "/" + quote(project_id, safe="") + "/models"

    def find():
        return next((m for m in api.call("GET", endpoint) if m["name"] == MODEL), None)

    model = find()
    if not model:
        if not install:
            raise SystemExit(
                "Run with --deploy once or pass --model-id WORKSPACE/MODEL."
            )
        if project.get("public") or project.get("type") != "object-detection":
            raise SystemExit(
                "Name conflict. Choose a private detection model with --model-id."
            )
        print(
            "Uploading verified RF-DETR Nano weights to your private project.",
            flush=True,
        )
        upload(api, project_id, release_file(run, ARCHIVE, SHA256))
    print(
        "Waiting for model conversion before starting the metered preview.", flush=True
    )
    for _ in range(90):
        model = find()
        state = (model.get("train") or {}).get("status") if model else None
        if state == "finished":
            return model["url"]
        if state in ("error", "failed", "cancelled"):
            raise SystemExit("Model conversion failed. Check the Models tab.")
        time.sleep(10)
    raise SystemExit(
        "Model unavailable. Check processing on the project's Models tab, then retry."
    )
