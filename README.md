# DroidClue
**Every Permission Tells a Story.**

LLM-Assisted Explainable Android Malware Detection Using Machine Learning  
Air University, Kharian Campus · BS Cyber Security · BS-CYS-F24A · Artificial Intelligence Lab · Fall 2026  
Instructor Amna Shahnawaz · Due 20 December 2026

[DroidClue.ipynb](DroidClue.ipynb) compares three supervised classifiers and explains their decisions on extracted Android permissions and API references. No APKs or malware binaries are needed.

## [DroidClue - Artifact Lab](https://droidclue.streamlit.app/)

Run from this workspace with Python 3.13. The prepared Windows environment already contains the pinned dependencies.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Manual input works offline. For language extraction configure GROQ_API_KEY through a private .streamlit/secrets.toml or environment variable. Never send secrets in a description. Only **Initialize Analysis** sends text to Groq. Review both lists before classification. An unknown indicator is zero only after explicit confirmation for a hypothetical input.

Laboratory lets you inspect all 241 indicators, edit evidence and review a prediction with Tree SHAP. Intelligence compares saved model and extraction benchmarks. Artifacts explores the dataset and preprocessing. System shows how the components fit together.

[Deployment and installation](docs/DEPLOYMENT_GUIDE.md) | [Code walkthrough](docs/CODE_WALKTHROUGH.md) | [Extraction and evaluation](docs/LLM_EXPLANATION.md) | [Viva](docs/VIVA.md)

The exported model is a checked reproduction of the Colab forest. Historical scores describe structured profiles. The [live evaluation](docs/REPORT_NOTES.md) measures extraction and classification on synthetic descriptions separately. Run `python -m unittest discover -s tests -v` in the prepared environment for offline checks. Run `python live_eval.py` to collect missing responses using Groq quota and `python live_report.py` to rescore saved cases offline. See [evaluation instructions](docs/LLM_EXPLANATION.md). The standalone extended notebook is DroidClue-Colab.ipynb. DroidClue.ipynb preserves the original ML experiment.

## Study design

The notebook downloads [UCI TUANDROMD, ID 855](https://archive.ics.uci.edu/dataset/855/tuandromd) into memory. It checks binary values and labels, discards the empty row and ambiguous groups, and retains one observation per remaining profile. This changes malware prevalence sharply. See [report notes](docs/REPORT_NOTES.md) for the audit and measured results.

All models share a stratified 80/20 split with seed 42. Logistic regression uses training-only scaling. Random forest and XGBoost use the binary inputs directly. Mean malware F1 across five training folds determines the winner before testing. The notebook compares errors, ranking metrics and timing, then explains decisions using coefficients, split importance, permutation and local contributions.

## Run All with automatic Colab sync on Windows

Open the trusted **D:\DroidClue** folder in desktop VS Code using the profile with **DroidClue Colab Sync** installed. After initial installation, run **Developer: Reload Window** once. Reopen [DroidClue-Colab.ipynb](DroidClue-Colab.ipynb) from disk if an older tab is still open. Select the Google Colab CPU kernel and click **Run All**. Use the Colab kernel for this notebook. The helper identifies the notebook by filename, not by authenticating the remote kernel.

The local extension activates when the workspace contains that notebook. After the section 17 export cell finishes successfully, it calls the VS Code notebook save API. This saves the whole notebook, including pending edits and outputs, without changing autosave for other files. The export includes a hidden copy of the ZIP in HTML output, adding about 0.85 MB at the current size. Keep VS Code open through the notification.

- **Export ready** means the kernel produced the ZIP. Only **DroidClue synced** or **DroidClue already synced** confirms local verification.
- The local ZIP is `DroidClue-Colab-results.zip`. The 14 extracted files are in `results/colab/latest/`. The original Windows `DroidClue-results.zip` stays separate.
- Each distinct replacement preserves the previous ZIP and its files in `results/colab/history/<UTC timestamp>/`. The timestamp records when it was archived. Byte-identical ZIPs skip replacement. There is no automatic history pruning.
- The helper checks the saved output against the live SHA-256, verifies ZIP CRCs, names and basic completeness, stages writes and reads the destination back. It does not assess scientific validity or rewrite the report. A crash between the directory swap and ZIP replacement can leave different versions. Rerun the export with the original session available to restore consistency.
- If sync fails, check the VS Code notification, disk space, locked files, workspace trust, output retention and local `python.exe` availability. The helper uses Windows Python 3.13 and its standard library. The 14 filenames, CSV row counts and 64 MiB uncompressed size limit match this project. Changing the export schema requires updating the verifier.

The helper is optional. Disable **DroidClue Colab Sync** in Extensions to turn it off. For reinstallation on this PC, use **Extensions: Install from VSIX...** and select `sync/droidclue-sync.vsix`. The local installer is ignored by Git. Source and the Windows self-check are in `sync/`. Run `python sync/test_sync.py` from the workspace with a verified Colab ZIP. It uses temporary folders and does not fit models.

### Standalone Colab

Upload either notebook to [Colab](https://colab.research.google.com/) and run all cells on a CPU runtime with internet access. Missing core packages install automatically. SHAP and widgets have fallbacks. Download `DroidClue-results.zip` from the runtime Files pane before disconnecting. Browser-only execution does not trigger the Windows helper.

## Local setup

Use Python 3.13 and a Jupyter frontend. From PowerShell in the repository run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For local notebook execution also install ipykernel and select that environment in VS Code. Run all cells. The relative results folder and ZIP are regenerated in the kernel working directory. The archive includes CSV tables, JSON summaries and nine PNG figures. Save earlier runs elsewhere before rerunning. Timing varies by runtime. Package versions are recorded in metrics.json.

## Interpretation and references

Scores describe distinct, unambiguous historical profiles. They cannot establish safety, current threat prevalence or detection of new families. Feature importance measures association. See the [viva guide](docs/VIVA.md).

[Dataset DOI](https://doi.org/10.24432/C5560H) · [Scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html) · [XGBoost](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) · [SHAP](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

OpenAI Codex assisted with implementation, documentation and local testing.

## Reliability check

See the [paired extraction comparison](docs/REPORT_NOTES.md) for the independent English and Roman Urdu cases. Run `python compare_extraction.py` with the saved results/reliability and results/live folders to rescore offline. New benchmark runs write to results/revised. The original 30-case evaluation and Random Forest release remain separate. Review the [deployment audit](docs/DEPLOYMENT_GUIDE.md) before sharing.
