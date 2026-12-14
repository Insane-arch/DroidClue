# From text to evidence

A language model predicts tokens from context. Here its only task is to extract statements into lists. Groq hosts the model. The forest and Tree SHAP run in the Streamlit process.

[Groq's model page](https://console.groq.com/docs/model/openai/gpt-oss-20b) lists openai/gpt-oss-20b. Its [structured output documentation](https://console.groq.com/docs/structured-outputs) lists strict JSON Schema support. Account access and remaining quota require a live call. GROQ_MODEL can select another model supporting the same strict format.

## Worked example (illustrative, not a live response)

> The app requests microphone access but no camera permission. It might use location. The interface is blue.

```json
{
  "present_features": ["RECORD_AUDIO"],
  "absent_features": ["CAMERA"],
  "unmapped_features": ["blue interface"],
  "ambiguities": ["possible location use"]
}
```

Only two states are known. The user can fix an error in either list. An absent permission does not rule out every related API reference. The remaining 239 flags stay unknown until explicit confirmation. If confirmed, each becomes zero for one hypothetical calculation. Missing values in the original dataset were handled differently because an empty row had no usable training label.

The system message contains rules, aliases and exact raw headers. The user message contains the description alone. No label, API key, model weights, probabilities or file contents are put in either message. Authorization travels in the HTTP header. No tools or code execution are offered to the LLM. The backend rejects extra fields and invalid states. This limits prompt injection but a malicious or misunderstood description could still produce incorrect allowed names. Always review the extraction. Do not submit private information.

## Handling failed requests

The app starts with strict JSON Schema and permits two retries for temporary failures. Groq can reject a generated answer with HTTP 400 and `json_validate_failed`. Other HTTP 400 responses stop immediately. After two generation failures the last request uses JSON object mode. Python still requires all four arrays and checks vocabulary, contradictions and textual evidence. If extraction fails, the reviewer can use Manual entry. The app keeps provider error details and free-form responses out of the interface.

## Separate evaluation

The basic evaluate.py command and the notebook benchmark make one request per case. The interactive notebook example and live_eval.py use the app's bounded retries. The following collection and interaction commands consume quota. Use an authorized environment key or private Streamlit secrets.

```powershell
python live_eval.py
python live_eval.py --retry-rejected
python live_report.py
python plot_live.py
python tests/live_app.py
```

The second command is optional and permits one recovery attempt per unresolved case. The runner spaces calls, respects numeric retry delays and saves outcomes by source index. The reporting steps require no network. Run the plotting command in an environment with Matplotlib and pandas. The historical results/live folder is preserved. Archive results/revised before starting another experiment. The interaction test uses separate descriptions. Reports count final accepted responses for extraction metrics and include failed attempts in requests.csv. Mean final-attempt latency includes unsuccessful final calls. The successful mean excludes them. Neither includes backoff sleeps.

Seed 42 samples 30 distinct test positions without replacement. The first 15 templates enumerate positives and explicitly deny all others. The remaining 15 describe a subset, explicitly negate a known zero and express uncertainty about another flag. The descriptions reuse aliases, normalized permission names and method names. Labels are stored locally for scoring only. These synthetic descriptions cannot demonstrate generalization to real users or new families.

- For valid responses pool positive flags across each group. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). A zero denominator scores zero. Partial recall covers only explicitly mentioned positives.
- Negation measures inclusion of the named negative. Ambiguity measures whether any uncertainty was reported, not its semantic correctness.
- Complete cases measure equality of reconstructed binary vectors and agreement with direct forest decisions. The explicit closed list permits zero filling. Accuracy, precision, recall and F1 compare the reconstructed prediction to the held-out label. Partial cases never produce benchmark verdicts.
- Unsupported response rate counts attempted responses rejected for unrecognized positive or negative names. Legitimate unmapped observations are allowed. Failure rate includes invalid responses and transport failures. Latency measures seconds per attempt including failures, excluding the sleep. Interpret scores with the attempt count and failure rate.

Mock tests check request separation, validation and scoring with known replies. They cannot measure real extraction accuracy, latency, language understanding or injection resistance.

**Roman Urdu:** LLM sirf jumlay se maloomat nikalta hai. Jo baat likhi hi nahin, usay hum khud se ghalat nahin samajhtay. Faisla trained forest karta hai.

## Evidence policy

Identical list items are collapsed in order. Conflicting present and absent flags stop prediction. The provider is asked to name uncertain flags explicitly. Python checks matched clauses for uncertainty, requires permission words or known aliases, and accepts APIs only with a named class and method. Missing evidence is presented for review. This conservative matching can reject legitimate wording. It cannot resolve every negation, spelling variation or misleading sentence. The independent comparison measures stated lists only. See REPORT_NOTES.md for limitations.
