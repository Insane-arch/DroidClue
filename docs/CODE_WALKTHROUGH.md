# DroidClue code walkthrough

## Follow one prediction

Suppose a person reports camera permission and explicitly denies microphone access. An extractor should put CAMERA in present_features and RECORD_AUDIO in absent_features. These are claims for the reviewer to verify. Two of 241 indicators are known. With permission to assume zeros, the final row contains one 1 and 240 zeros. Only one of those zeros was stated. This distinction explains why the interface calls the result hypothetical.

### llm_backend.py

json translates Python dictionaries into JSON strings and back. os reads configuration. Request prepares an HTTPS POST and urlopen sends it. HTTPError carries a server response. OSError and HTTPException cover connection and transport failures. These modules come with Python.

FIELDS is the single list of required keys. ALIASES gives examples of natural language for permission names. DEFAULT_MODEL can be overridden. Unsupported is a specific kind of ValueError so evaluation can count unsupported responses separately.

```python
yes, no = set(data[FIELDS[0]]), set(data[FIELDS[1]])
if (yes | no) - set(columns):
    raise Unsupported("Unknown feature in the present or absent list.")
if yes & no:
    raise ValueError("The same indicator cannot be present and absent.")
```

1. After stable deduplication, use sets to check membership and detect contradictions.
2. Union collects both groups. Subtraction leaves only unrecognized names.
3. Reject those names before they can reach inference.
4. Intersection finds a feature given opposite states.
5. Stop and require a correction instead of choosing whichever assignment came last.

validate(data, columns) also requires the exact four keys and checks each array for length, empty strings and item length. It collapses identical repeats in first-seen order. It returns the checked dictionary. Unknown names are allowed as explanatory text only in the last two lists.

extract(text, columns, key, model) rejects blank or oversized text and missing credentials before making a request. The schema comprehension creates one string array per required field. additionalProperties forbids extra fields such as a prediction. Strict mode enforces structure. Python checks meaning where possible.

```python
{"role": "system", "content": rules + json.dumps(ALIASES) + json.dumps(list(columns))}
{"role": "user", "content": text}
```

The first message supplies the task, an empty four-list JSON example and the training vocabulary. The second passes untrusted input. The HTTP body includes the model, temperature, messages and response format. The key goes only in the authorization header on the original request. The socket timeout is 25 seconds per blocking operation.

One click on Initialize Analysis allows up to three requests. The first uses strict JSON Schema. The response determines the next step.

| Outcome | Action |
| --- | --- |
| HTTP 400 with `json_validate_failed`, or unreadable JSON | Count a generation failure. After two such failures, make the last attempt in JSON object mode. |
| Network failure, HTTP 429 or 5xx | Retry within the same budget. These errors do not count toward a format change. |
| Other HTTP errors, including credentials or configuration | Stop immediately. |
| Parsed answer | Check the schema and textual evidence. A rejected answer cannot reach the classifier. |

`retry_delay` waits one second before the first retry and two before the second. A longer Retry-After value in seconds or HTTP date takes precedence. If the delay exceeds 45 seconds the app stops and offers Manual entry. `provider_code` keeps only recognized error codes. Logs omit descriptions, credentials, provider messages and completions. The interface shows fixed errors and only displays known feature names from the lists.

`json.load(response)` reads the outer API envelope. `choices[0]` selects the first completion. `json.loads(content)` parses the inner answer. Both modes call `grounded`, which runs `validate` before and after checking the text. Missing fields fail validation. An omitted positive stays unknown. The narrow rule for a standalone explicit denial also recognizes “does not ask for”. A valid name can still be a wrong interpretation.

**Roman Urdu:** Pehle jawab ka dhaancha check hota hai. Phir dekhte hain ke feature waqai dataset mein hai aur dono lists mein aik saath nahin hai.

### predictor.py and models/

Path resolves files relative to this module. json reads the exact ordered schema and metadata. ROOT anchors the path. COLUMNS has 214 permission names followed by 27 API names. META stores labels, threshold, training versions, model parameters, reference metrics and source fingerprints.

load_model() reads only the bundled artifact. hashlib checks its SHA-256 before joblib deserializes from an in-memory io.BytesIO stream. Trust the release and metadata together. A checksum cannot authenticate files replaced together. Verify feature_names_in_ and classes_ to avoid reversing probabilities or assigning an input to the wrong column.

```python
if len(yes) + len(no) < 241 and not assume_zero:
    raise ValueError("Confirm the hypothetical zero assumption for unknown indicators.")
return pd.DataFrame([[int(name in yes) for name in columns]], columns=columns, dtype="int8")
```

1. Since lists are disjoint and unique, their combined length is the known count.
2. Stop if anything is unknown without consent.
3. Iterate in training order. Membership becomes 1 or 0. The outer list supplies one row. pandas assigns feature names and signed 8-bit integers. The label is never included. The forest uses unscaled binary values. Randomly reordering names could change or invalidate a prediction.

```python
probability = float(model.predict_proba(row)[0, 1])
explanation = shap.TreeExplainer(model)(row)
contributions = explanation.values[0, :, 1]
base = float(explanation.base_values[0, 1])
```

1. Select row zero, class one. The forest averages the trees' class estimates.
2. TreeExplainer computes local evidence using the fitted trees.
3. Take every feature for the malware output of the first row.
4. Read the corresponding expected output. NumPy isclose checks that baseline plus all signed effects reconstructs the estimate, allowing floating-point error. Failure stops the explanation.

predict(model, row) returns the label, probability, baseline and named pandas Series. At exactly 0.50 the threshold comparison is true and the display label is Malware. Labels are an ordered array with Goodware at zero. Contributions multiplied by 100 are percentage points. The top eight alone need not sum to the difference.

**Roman Urdu:** Har column ki jagah muqarrar hai. SHAP batata hai kis feature ne model ka score kitna barhaya ya kam kiya. Yeh wajah ka saboot nahin hai.

### Artifact Lab in app.py

Streamlit reruns the script when a widget changes. Only **Initialize Analysis** sends text to Groq. The setting function reads the environment first, then private Streamlit secrets. Manual entry works without a key. The forest function caches only the read-only classifier.

The theme lives in .streamlit/config.toml. The art function reads a named SVG from assets/ and encodes it as a local image URL. lab.css styles the native widgets and controls the responsive layout, floating motion and scanning. A reduced-motion preference disables animations and transitions. There are no external image requests or custom scripts. Check the tab and radio selectors when upgrading Streamlit.

#### 01 / Laboratory

1. analyze() offers Description and Manual input. Starting extraction clears the previous parsed answer. A spinner displays elapsed time while extract checks the answer. The submitted text and accepted lists stay in this session. Changing the description hides stale evidence. A revision number gives each successful extraction new controls.
2. review() accepts edits in two multiselects and rejects overlaps. Only training feature names appear as evidence. The app gives a generic notice for unmapped details. Moving an ambiguous name into either list resolves its state.
3. matrix() draws one tile per schema column in training order. Hover or tap for the index, name and state. Keyboard users can search for a name to highlight a tile. The label is HTML-escaped. Looking up a name never changes evidence.
4. Present and absent count as resolved. Ambiguous and unknown are separate groups. For example, one present, one absent and one ambiguous leaves 238 other unknowns. Completeness is 2/241 and zero filling affects 239 indicators.
5. Confirm and classify requires evidence. An incomplete review also requires explicit consent. The checkbox key includes both lists. A change to the lists or consent clears the previous prediction. Looking up a feature preserves it.
6. vector builds a single row. A spinner covers the actual forest and Tree SHAP computation. report() uses the returned probability to fill a segmented ring. The threshold determines the green Goodware or red Malware state. The chart and table show the eight largest absolute effects with signs in percentage points. The table identifies assumed zeros.

#### Remaining sections

**02 / Intelligence** compares columns from models/model_metadata.json. The model selector reads the matching confusion matrix with actual classes on rows and predictions on columns. models/extraction_metrics.json copies aggregate fields from results/live/metrics.json and results/reliability/metrics.json. These are historical development benchmarks. The 30 synthetic cases and the eight paired descriptions have separate denominators.

**03 / Artifacts** uses the schema and the saved permission count to split the tiles into permissions and APIs. Preprocessing counts come from the metadata. The distribution bars divide each stage's goodware count by its total. The table keeps both class counts.

**04 / System** reuses the local SVG objects to explain the sequence and links the repository, dataset and technical references. No tab retrains a model.

tests/test_lab.py checks the tab names, schema order, classifier selection and a real prediction on a saved case. It verifies that looking up a feature preserves the result and editing evidence clears it.

### export_model.py

This offline release tool is never called on an app request. The main guard downloads the original ZIP only when the file runs directly. rebuild(reference, archive) takes two byte strings and returns held-out inputs, labels and probabilities. Source digests stop accidental replacement with another dataset or run. zipfile reads the reference metrics and audit. pandas reads the single CSV. Numeric coercion turns invalid values into missing values before the binary check.

Group identifiers represent equality across every input. Group label nunique must be one. The first occurrence guard keeps one copy of each unambiguous pattern. Splitting with the original ordering, seed and stratification preserves the experiment. cross_val_score fits separate training-fold clones. fit on the full training split produces the estimator for deployment.

The loop over observed metrics checks every value against the original reference, with tolerance for numerical rounding. The confusion matrix and two published examples provide additional checks. joblib compresses the estimator in memory. NumPy verifies exact classes and probabilities after loading. Only then are three files written. platform and importlib.metadata record the actual reproduction environment separately from the original Colab version fields. Run with assertions enabled.

### evaluate.py and tests/

cases(test, truth) uses a local NumPy generator and yields dictionaries, one per sampled position. The positive list contains the source row's ones. The mentioned list controls how much the synthetic description discloses. The first zero provides a true negation. Another zero is described tentatively for partial cases. API signatures become class and method references. The original index and label stay in the evaluator. tests/cases.json freezes these examples.

evaluate(samples, columns, model, convert, request, pause) receives the classifier and functions explicitly. This makes it possible to replace just the network request in tests. time.perf_counter measures each attempt. Only request(case["text"]) reaches the provider. Validation failures are counted. Transport errors end the batch. The sleep spaces requests. A set intersection gives true positives and the two set differences give false positives and false negatives. Only closed descriptions authorize comparing an extracted profile with the direct one. The final loop aggregates by completeness. Scikit-learn computes binary classification scores and handles a missing positive prediction with zero_division=0. See LLM_EXPLANATION.md for denominators.

tests/test_pipeline.py uses unittest and patch. BytesIO stands in for a response body. Tests check the request boundary, rejected JSON, label leakage, duplicate and contradictory names, empty input, credentials, quota and timeout errors. Model tests verify shape, types, the digest guard and SHAP arithmetic. The benchmark test uses an answer lookup to test wiring only. AppTest interacts with controls and counts requests. The notebook contract test checks shared code and the export marker.

### Notebook map

Numbers count every cell including Markdown, starting at one in DroidClue-Colab.ipynb. DroidClue.ipynb remains the original academic baseline.

| Cell | What to explain |
|---|---|
| 2 | sys, subprocess and importlib handle missing libraries in the current kernel. Seed Python and NumPy. Path creates the output directory. finish saves and closes Matplotlib figures. |
| 4 | urlopen reads the official ZIP. The fallback requests UCI 855. Check the target, input count and permission/API boundary. |
| 6 | describe computes per-feature statistics. Add group, type and missing counts in a collapsible table. |
| 8 | Map goodware to zero and malware to one. Identify invalid rows, repeated records and rare flags. short reduces chart labels only. |
| 9 | Group identical vectors and cross-tabulate labels to detect conflicts. |
| 11 | Keep unique unambiguous rows. Assert count, label alignment and disjoint split. Compare class proportions. |
| 12 | Compare common inputs within training classes. The upper triangle excludes diagonal self-correlations and duplicate pairs. |
| 14 | Build a scaled logistic pipeline, 150-tree forest and shallow boosted ensemble. Only the linear pipeline standardizes columns. |
| 16 | Reuse five stratified training folds. Collect training and validation F1 for each model. Highest mean validation F1 wins. |
| 17 | Fit the three estimators to identical training rows. perf_counter records fit time. |
| 19 | Predict once per model, time the batch, apply threshold, compute reports and matrices. Cross-check F1 and balanced accuracy from counts. |
| 21 | Draw ROC, precision-recall and comparison plots. Threshold sweeps describe ranking without changing the chosen cutoff. |
| 23 | Compare impurity reductions, standardized logistic coefficients and five shuffled-column F1 drops. |
| 25 | explain_profiles checks SHAP reconstruction. Alternate explanations are logistic additive effects or single-flag differences if SHAP fails. |
| 26 | show_record reads a test position and displays signed effects. A loop selects a correct example and an error when available. |
| 28 | Display one example without widgets. |
| 29 | Connect the slider to show_record. A widget problem leaves the prior example usable. |
| 31 | Compare winner, runner-up, fold variation, errors and training gaps. |
| 33 | Generate the conclusion from measured counts. |
| 35 | Embed the backend for independent Colab execution. No call happens on definition. |
| 37 | Define the same validated conversion as the Streamlit app. |
| 38 | Use a fixed mock unless explicitly enabled with a key. Print a hypothetical prediction using the existing forest. |
| 40 | Define the reproducible description generator and evaluation loop. |
| 41 | Reconstruct 30 known rows and check every bit. Optional live evaluation is off by default. |
| 44 | Write three CSVs, two JSON files and nine PNGs. Check the ZIP then emit a hidden transfer payload. |

### Existing synchronization and dependencies

sync/package.json activates the installed extension in trusted folders containing the Colab notebook. sync/extension.js checks the completed export cell, saves the document and dispatches local Python. sync/sync.py decodes the matched hash, checks the ZIP, stages files, rotates previous results and verifies readback. sync/test_sync.py exercises failure and duplicate paths in temporary storage. None of these are required by Streamlit. requirements.txt pins the deployment stack. The notebook separately checks optional packages.

**Viva check:** Why keep the LLM out of the decision? Its structured extraction is still fallible. A reviewed vector lets the same fixed estimator and explanation be tested independently of the provider.

## Live verification workflow

### 1. Strict extraction and validation

The system instructions now explicitly distinguish individually named negatives from a statement that every remaining indicator is absent. Listing hundreds of flags can cause rejected or duplicated output. Only the complete benchmark templates authorize the scorer to fill the rest. Interactive users still decide for themselves. The default model receives reasoning_effort set to low. Other model identifiers skip that provider-specific setting. The response format still requires all four string arrays and forbids additional keys.

The notebook contains the same extract function and the same summarize function as the Python modules. The original evaluate function delegates its final arithmetic to summarize(groups). This lets the direct experiment and the recorded run use the same formulas. The offline notebook contract test checks that they have not drifted.

### 2. Collect once with live_eval.py

Run from the project folder in the prepared environment. The CLI reads the environment or private Streamlit TOML with Python's tomllib. Its key stays in process memory. The key goes into the provider authorization header. Only the approved synthetic descriptions leave the machine as user messages.

```python
attempts = []
row["result"] = extract(case["text"], COLUMNS, key, model, attempts=attempts,
                        retry=not row.get("recovery"))
```

The backend appends each status and elapsed time to the list, excluding scheduled sleeps. Only an accepted four-list answer becomes a result. Sharing the retry loop prevents the runner from multiplying the app's request budget.

- collect(samples, retry_rejected=False) walks the list in order. OUT is results/revised. The historical results/live directory stays untouched. The source index is a stable file name. Existing cases are skipped by default. To change input cases, model or prompt for a new experiment, preserve the previous directory under a different name first.
- A long quota wait or invalid credentials stops collection. The optional --retry-rejected pass allows one further attempt per unresolved case. It retains all earlier attempt records. The simple evaluate.py benchmark and the equivalent notebook benchmark pass retry=False to keep one request per case.
- A temporary file is renamed after writing. A partial write cannot be mistaken for an accepted case. Failed responses carry status and timing without a fabricated result.

### 3. Score without another request

live_report.py loads the frozen model once. report() checks the 30 distinct indices and expected model ID, then pairs every prepared case with its saved response. score(case, record, forest) returns a row. Failures have no invented features. Accepted answers pass validate again.

```python
actual = set(result["present_features"])
expected = set(case["mentioned"])
```

The first set contains the extractor's claims. The second contains only disclosed positives, so withheld facts cannot reduce partial recall. The intersection counts correct features. Set differences identify added and missed names for the CSV. Negation requires an explicit absent entry. On partial samples the code checks if the uncertain flag was left out of both binary lists and returns before prediction.

For a complete case, reference is built from the original positives. converted is built from the reviewed schema of the live output without correcting its contents. equals compares the entire ordered DataFrame. The reference probability is thresholded and compared to the predicted label. The truth is used only for end-to-end scoring. predict verifies all SHAP values before returning. The CSV records the strongest contribution by magnitude and absolute reconstruction residual. An exact vector can still produce a wrong label.

summarize pools counts for accepted calls, calculates failure rates over all attempted cases and separates complete from partial. report adds the matrix, initial success count, failed IDs and coverage-aware rates. A case with no prediction is not counted as a correct end-to-end decision. requests.csv has each attempt. cases.csv has each final outcome. metrics.json contains both groups.

### 4. Figures, real interaction and offline checks

plot_live.py uses the notebook environment's Matplotlib and pandas. It reads the exported figures of merit, draws grouped bars for extracted positives and negation, then separates exact matches, decision agreement and class metrics. The latency graph uses source indices. Dots show cumulative request duration for retried cases.

tests/live_app.py is opt-in. AppTest executes app.py, enters each fixed description, clicks Initialize Analysis and checks that confirmation is initially disabled. It accepts hypothetical zero filling and clicks classify. Three metrics and eight explanation rows must be present. The recorded examples are separate from the 30 scored cases. No mock replaces the API in this test.

tests/test_live.py uses a temporary directory and a fake quota response to test the wait and resume behavior without using any provider quota. A second check verifies that rejected cases and partial cases cannot accidentally become predictions. The ordinary unittest command does not discover the paid live_app.py script.

tests/test_groq.py simulates provider responses. It checks repeated requests, the format switch, failures in both modes, retry limits, evidence checks and log redaction. These tests run offline.

**Roman Urdu:** Agar API ka jawab ghalat format mein aaye to hum usay prediction nahin banatay. Dobara koshish ka waqt aur pehli nakami dono record hotay hain. Har sahi jawab bhi zaroori nahin ke har feature ko theek samjhay.

## Final extraction guard

```python
data = data.copy()
data[field] = list(dict.fromkeys(items))
```

The first line protects the original response. The second creates ordered keys, then returns a list. A repeated key occupies one position. validate permits up to 500 raw entries per list for repeats, then at most 241 distinct items. The intersection check runs before ambiguous names are removed. predictor.vector consumes the returned dictionary so duplicates cannot inflate completeness.

grounded(data, text, columns) first validates the four lists. It normalizes capitalization and underscores, preserves dots in method references and splits simple clauses. For each training name the permission branch searches the raw name, ALIASES and WORDS. The API branch accepts a class and method pair. re.escape treats punctuation literally. Boundaries avoid matching a method prefix or treating Camera.open as standalone CAMERA evidence.

A narrow full-clause rule recovers individual negatives such as "It does not request microphone access". It never enumerates unnamed features. A conflicting positive triggers the same validation error. A claim without a hit, with uncertainty wording in a matching clause, or explicitly marked ambiguous is withheld. Broader negation and Roman Urdu interpretation depend on Groq. The check establishes textual support, not the truth of the claim. It may withhold valid paraphrases or miss complex negation scope.

app.py passes only reviewed selections into vector. Removing the original ambiguity list at that point allows a reviewer to resolve a flag deliberately. Unselected uncertain flags remain unknown until the existing hypothetical consent. The direct reference in evaluate.py and live_report.py ignores the model's ambiguity list so extraction errors cannot change ground truth.

compare_extraction.py pairs saved responses by index. compare counts true, extra and missed positives, explicit negatives and withheld uncertainty. exact requires both stated lists to match. summary pools counts before division. The second loop replays accepted historical responses without calling Groq. Run this script from the project root to regenerate metrics and CSV from the saved result folders. The notebook mirrors the revised backend and conversion functions.

check_secrets.py runs from a local Git pre-commit hook. It reads staged file names and blobs through Git, checks private paths, a Groq token pattern and private key headers, and fails without printing contents. tests/test_pipeline.py checks order, contradictions, evidence, input length and UI behavior. tests/test_live.py checks the maximum retries, cooldown, one recovery pass and resume logic.
