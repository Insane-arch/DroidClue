# Run and deploy DroidClue

Use Python 3.13, the same minor version as the exported estimator. The deployment requirements cover the app. The notebook installs its own missing ML libraries. Its Windows sync extension is independent.

## Windows PowerShell

From D:\DroidClue run the following. Skip creation and installation if using the prepared environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Use the URL printed by Streamlit. With no key select Manual, add a feature, review unknowns and classify. For text mode copy .streamlit/secrets.toml.example to .streamlit/secrets.toml and enter GROQ_API_KEY privately in your editor. Restart the app. An environment variable of the same name takes precedence. The live_eval.py runner accepts either source. The basic evaluate.py command reads only the environment. Never paste keys into chat, source, notebooks, screenshots, command history or Git.

## Community Cloud after authorization

1. Review the exact Git files before publishing. Use an approved private GitHub repository. Include app.py, predictor.py, llm_backend.py, requirements.txt, .streamlit/config.toml and the tracked files in assets/ and models/. The app needs no notebooks, result ZIPs, local environments, sync extension, test data or real secrets files. Verify the model checksum against the trusted release. Joblib can execute code. Never accept user-supplied models or replace the trusted metadata with unreviewed files.
2. Sign into [Community Cloud](https://share.streamlit.io/) with GitHub. Connect the approved account and grant access to the intended repository. Choose Create app, then deploy from GitHub. Select repository, branch and app.py as entry point.
3. Open Advanced settings, select Python 3.13 and configure Secrets using the TOML keys from the example. Supply the actual key only in the private Secrets editor. Leave the default model unless the replacement supports strict outputs. Save and deploy only after permission. Keep access private and monitor provider usage. Each click on Initialize Analysis can consume quota.
4. Inspect logs for dependency failures without printing credentials. Open the assigned URL in an authorized session, test manual and natural-language flows, edit a flag and check that no repeated API call occurs. Compare the performance tab against the verified reference. Record the actual URL only after testing it.
5. If a key leaks, revoke it at Groq, replace the server secret and restart. Do not store descriptions in application logs.

### Verify a running update

Open a fresh browser session after deployment. Check that the phone artwork loads, all four tabs work and the matrix contains 241 tiles. Click Initialize Analysis for the example below. Test the imported backend with “The app requests microphone access but does not request camera permission. It might access precise location, but I am unsure.” Verify RECORD_AUDIO under Present, CAMERA under Absent and ACCESS_FINE_LOCATION under Ambiguities. For this example, confirm the hypothetical zero assumption and check that the prediction and Tree SHAP chart render.

If the previous generic HTTP 400 message still appears, check the deployed branch and reboot the app from the Community Cloud workspace to reload imported modules. Test again with a narrow viewport and reduced motion. Keep the pinned package versions when refreshing the environment.

[Deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## Reproduction

The app only loads the bundled model. To deliberately rebuild it, use a separate checkout with the original checksum-matched Colab ZIP and run `python export_model.py`. A newer synchronized ZIP may contain different timings. Locate the original in history if necessary. The script verifies the UCI archive, refits the original forest and checks metrics and round-trip predictions before writing models/. Review the resulting files together before promoting a new release. A hash catches unintended changes only when its reference is trusted.

## Local deployment audit

The Windows environment uses Python 3.13, Streamlit 1.68.0 and Pillow 13.0.0. The older Streamlit pin excluded the Pillow fix identified in the package audit. After upgrading, pip check passed and PyPI release metadata showed no unwithdrawn advisories for the 55 installed versions at review time. This is a point-in-time check. Repeat the audit against the resolved Linux dependencies before a public release.

The local pre-commit hook runs `python -I check_secrets.py`. An isolated Git index accepted ordinary source and blocked a dummy Groq token and a forced private path. Git ignores local environment files, secret files, private key files and private Streamlit settings. The reviewed config and blank example are exceptions. Keep the real key exclusively in private configuration. Detailed Streamlit client errors are disabled. Git hooks are local, can be bypassed and do not transfer to clones. On a fresh clone install the same hook or run the check against staged changes manually. Review the staged diff and enable repository secret scanning and push protection where available.

Limit access to authorized users. Each extraction request can use the shared Groq quota. This classroom app has no per-user provider budget. Keep it private until the access and quota policy is decided. The local test does not verify a Community Cloud build or hosted permissions.
