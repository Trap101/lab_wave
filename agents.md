# Agents

## Purpose
This project uses one primary engineering agent to refactor and operate the sound lab pipeline.

## Primary Agent
- **Droid (Factory AI software engineering agent)**
  - Refactors signal-processing code into reusable modules.
  - Builds and maintains the Flask web interface for WAV/CSV/noise/reconstruction workflows.
  - Runs validation checks (syntax + smoke tests) after code changes.

## Optional Delegated Agents
- **worker**: used for parallel codebase inspection and focused research tasks.

## Scope in This Repo
- WAV -> oscilloscope-style CSV conversion
- Noise insertion with threshold/resample gating
- Reconstruction to reference duration/sample-rate
- FFT/residue artifact generation
- Web API + UI flow for upload, process, and download
