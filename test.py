from __future__ import annotations

from pathlib import Path

from soundlab.pipeline import ProcessingConfig, process_wav_file

INPUT_ROOT = Path("./input")
SOURCE_SUBFOLDER_NAME = "audio"
OUTPUT_ROOT = Path("./output")
WAV_GLOB_PATTERN = "*.wav"


def main() -> None:
    source_subfolder = INPUT_ROOT / SOURCE_SUBFOLDER_NAME
    output_root = OUTPUT_ROOT
    if not source_subfolder.exists():
        raise FileNotFoundError(f"Folder not found: {source_subfolder}")

    output_root.mkdir(parents=True, exist_ok=True)
    wav_paths = sorted(source_subfolder.glob(WAV_GLOB_PATTERN))
    if not wav_paths:
        print(f"No wav files found under: {source_subfolder}")
        return

    config = ProcessingConfig()
    for wav_path in wav_paths:
        out_dir = output_root / wav_path.parent.relative_to(INPUT_ROOT)
        result = process_wav_file(wav_path=wav_path, output_dir=out_dir, config=config)
        if result.warning_requires_resample_confirmation:
            print(result.warning_message)
            continue
        print(f"Processed {wav_path.name}: {len(result.artifacts)} artifacts")


if __name__ == "__main__":
    main()
