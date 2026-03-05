from __future__ import annotations

import base64
import io
import shutil
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from soundlab.pipeline import ProcessingConfig, process_wav_file

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

JOB_ROOT = Path("/tmp/soundlab_jobs")

# In-memory job state for progress tracking (works in local dev, not on serverless)
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def _float_or_none(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    return float(raw)


def _parse_config(form: dict[str, str]) -> ProcessingConfig:
    return ProcessingConfig(
        noise_level=float(form.get("noise_level", "5")),
        threshold_frequency_hz=float(form.get("threshold_frequency_hz", "115000")),
        noise_frequency_hz=_float_or_none(form.get("noise_frequency_hz")),
        allow_resample=form.get("allow_resample", "false").lower() == "true",
        reconstruct=form.get("reconstruct", "true").lower() == "true",
        csv_time_column=form.get("csv_time_column", "in s"),
        csv_voltage_column=form.get("csv_voltage_column", "C2 in V"),
    )


def _save_uploads(job_dir: Path) -> tuple[Path, Path | None]:
    """Save uploaded files and return (wav_path, reference_path)."""
    wav_file = request.files["wav_file"]
    input_dir = job_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    wav_name = secure_filename(wav_file.filename or "upload.wav")
    wav_path = input_dir / wav_name
    wav_file.save(wav_path)

    reference_path = None
    reference_file = request.files.get("reference_wav")
    if reference_file and reference_file.filename:
        ref_name = secure_filename(reference_file.filename)
        reference_path = input_dir / ref_name
        reference_file.save(reference_path)

    return wav_path, reference_path


def _validate_upload():
    """Return an error response or None if valid."""
    wav_file = request.files.get("wav_file")
    if wav_file is None or wav_file.filename == "":
        return jsonify({"error": "wav_file is required"}), 400
    if not (wav_file.filename or "").lower().endswith(".wav"):
        return jsonify({"error": "Only .wav file is supported"}), 400
    return None


def _run_job(
    job_id: str,
    wav_path: Path,
    output_dir: Path,
    config: ProcessingConfig,
    reference_path: Path | None,
) -> None:
    """Run processing in a background thread, updating progress as we go."""

    def _on_progress(stage: str, current: int, total: int) -> None:
        with _jobs_lock:
            _jobs[job_id]["stage"] = stage
            _jobs[job_id]["current"] = current
            _jobs[job_id]["total"] = total

    try:
        result = process_wav_file(
            wav_path=wav_path,
            output_dir=output_dir,
            config=config,
            reference_wav_path=reference_path,
            progress=_on_progress,
        )

        if result.warning_requires_resample_confirmation:
            job_dir = wav_path.parent.parent
            shutil.rmtree(job_dir, ignore_errors=True)
            with _jobs_lock:
                _jobs[job_id]["status"] = "warning"
                _jobs[job_id]["warning_message"] = result.warning_message
            return

        response_artifacts = [
            {
                "name": artifact["name"],
                "kind": artifact["kind"],
                "download_url": f"/api/download/{job_id}/{artifact['name']}",
            }
            for artifact in result.artifacts
        ]

        with _jobs_lock:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["result"] = {
                "warning_requires_resample_confirmation": False,
                "job_id": job_id,
                "metadata": result.metadata,
                "artifacts": response_artifacts,
            }
    except Exception as exc:
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = str(exc)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/process")
def api_process():
    err = _validate_upload()
    if err:
        return err

    sync_mode = request.form.get("sync", "false").lower() == "true"
    config = _parse_config(request.form)

    job_id = str(uuid.uuid4())
    job_dir = JOB_ROOT / job_id
    output_dir = job_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    wav_path, reference_path = _save_uploads(job_dir)

    # ---- Synchronous mode (Vercel / serverless) ----
    if sync_mode:
        result = process_wav_file(
            wav_path=wav_path,
            output_dir=output_dir,
            config=config,
            reference_wav_path=reference_path,
        )

        if result.warning_requires_resample_confirmation:
            shutil.rmtree(job_dir, ignore_errors=True)
            return jsonify({
                "warning_requires_resample_confirmation": True,
                "warning_message": result.warning_message,
            })

        response_artifacts = []
        for artifact in result.artifacts:
            art_entry: dict[str, Any] = {
                "name": artifact["name"],
                "kind": artifact["kind"],
                "download_url": f"/api/download/{job_id}/{artifact['name']}",
            }
            # Embed file data as base64 for serverless (no shared /tmp)
            art_path: Path = artifact["path"]
            if art_path.is_file():
                raw = art_path.read_bytes()
                ext = art_path.suffix.lower()
                if ext == ".wav":
                    mime = "audio/wav"
                elif ext == ".png":
                    mime = "image/png"
                elif ext == ".csv":
                    mime = "text/csv"
                else:
                    mime = "application/octet-stream"
                art_entry["data_url"] = f"data:{mime};base64,{base64.b64encode(raw).decode()}"
            response_artifacts.append(art_entry)

        return jsonify({
            "warning_requires_resample_confirmation": False,
            "job_id": job_id,
            "metadata": result.metadata,
            "artifacts": response_artifacts,
        })

    # ---- Async mode (local dev with progress) ----
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "processing",
            "stage": "Starting",
            "current": 0,
            "total": 1,
        }

    thread = threading.Thread(
        target=_run_job,
        args=(job_id, wav_path, output_dir, config, reference_path),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.get("/api/progress/<job_id>")
def api_progress(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.get("/api/download/<job_id>/<path:filename>")
def download_artifact(job_id: str, filename: str):
    safe_job = secure_filename(job_id)
    safe_filename = secure_filename(filename)
    output_dir = JOB_ROOT / safe_job / "output"
    as_attachment = request.args.get("inline") != "1"
    return send_from_directory(output_dir, safe_filename, as_attachment=as_attachment)


@app.get("/api/download-zip/<job_id>")
def download_zip(job_id: str):
    """Download multiple artifacts as a zip. Pass ?files=name1,name2 or omit for all."""
    safe_job = secure_filename(job_id)
    output_dir = JOB_ROOT / safe_job / "output"

    if not output_dir.is_dir():
        return jsonify({"error": "Job not found"}), 404

    requested = request.args.get("files", "")
    if requested:
        names = [secure_filename(n) for n in requested.split(",") if n.strip()]
    else:
        names = [f.name for f in output_dir.iterdir() if f.is_file()]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in names:
            fpath = output_dir / name
            if fpath.is_file():
                zf.write(fpath, name)

    buf.seek(0)
    return Response(
        buf.getvalue(),
        mimetype="application/zip",
        headers={"Content-Disposition": f"attachment; filename=soundlab_{safe_job[:8]}.zip"},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002)
