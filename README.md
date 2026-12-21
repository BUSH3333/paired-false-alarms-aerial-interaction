# Paired Analysis of False Alarms and a Review of Missed Pushes in Aerial Two-Person Interaction Recognition

Code, configuration and derived text records accompanying the manuscript submitted to *Drones* (MDPI).

## What is in this repository

- `run.py` and `steps/`: the paired analysis pipeline and its individual steps.
- `requirements.txt` and `01_一键复测.cmd`: environment and one-command replication entry point.
- `assets/`: training, evaluation, pose-processing and review scripts, plus frozen configuration / protocol / selection-freeze files in JSON.
- `fusion_review/`: kernel-fusion comparison scripts and archived comparison metadata.
- `00_先看这里.md`: original Chinese usage notes.
- Text-format result summaries (CSV) and checksum / manifest records where present.

## What is NOT in this repository

Raw videos, original dataset archives (UAV-Human, NTU RGB+D, Aeriform, Okutama-Action), third-party annotation files, manuscript documents, images, and binary model assets (`.pt`, `.onnx`, `.npz`, `.zip`) are excluded. Source datasets must be obtained from their respective providers under their own access conditions; the project-specific fine-tuned pose weights and the local inference script are available on request from the corresponding author. SHA-256 checksums for the inference files are listed in Appendix A.7.4 of the manuscript.

The analyses are retrospective and use archived predictions; running the pipeline requires the archived binary assets and the source data listed above.

## Reproducing

1. Install the dependencies in `requirements.txt`.
2. Obtain the source datasets under their respective licenses and the binary assets from the corresponding author.
3. Follow `00_先看这里.md`; `01_一键复测.cmd` invokes `run.py`.
4. Appendix A.3, A.5 and A.7 of the manuscript describe the external pose processing, the push-reassessment rules and the recomputation steps.

## Statement on AI-assisted preparation

The text-based portion of this archive was assembled, organized and uploaded with WorkBuddy (v5.8.3) and DeepSeek Harness (0.3.0-rc.4). These tools were used for archive preparation and transfer only: they did not write the research code, perform the analyses, generate the results, or contribute to the scientific content. The authors take full responsibility for the contents of this repository.

## Corresponding author

Dongdong Zhang — dong_dong5870@163.com
