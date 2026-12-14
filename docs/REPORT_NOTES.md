# DroidClue · Report notes

Air University, Kharian Campus · BS Cyber Security · BS-CYS-F24A  
Artificial Intelligence Lab · Fall 2026 · Amna Shahnawaz

## Problem and objectives

Can permission requests and static API indicators distinguish labeled Android malware from goodware? Compare three supervised algorithms on shared data, quantify mistakes and explain the signals behind predictions. The intended use is classroom analysis of potential review priorities.

## Data and preprocessing

The original UCI 855 ZIP contains 4,465 CSV rows after the header. One row at zero-based index 2533 is completely empty, accounting for all 242 missing cells. The 4,464 usable labels comprise 3,565 malware and 899 goodware. Each profile has 214 permission and 27 API indicators. Reject missing or nonbinary inputs and unknown labels. No partial gaps required imputation.

Of 660 distinct profiles, two had conflicting labels (20 malware and 4 goodware, then 9 malware and 50 goodware). Exclude all 83 such observations. Remove 3,723 additional repeated copies among the remaining records. The resulting 658 profiles include 129 malware and 529 goodware. Malware prevalence changes from 79.86% to 19.60%. These are profiles, not verified unique app identities.

Encode malware as 1. Stratify with seed 42 into 526 training profiles (103 positive) and 132 test profiles (26 positive). Assert zero matching profiles across partitions. Class comparisons and correlations use training data. No feature selection.

## Algorithms and evaluation

Logistic regression learns linear log odds with a scaler fit inside each training fold. Random forest averages 150 randomized trees. XGBoost fits 100 sequential depth-four trees at learning rate 0.1, minimizing binary logistic loss. Tree inputs remain binary.

Use identical five-fold stratified training splits. Choose the highest mean validation malware F1 at threshold 0.5 before test evaluation. No search. Refit on all training data. Report test confusion matrices, classification and ranking metrics. Times in comparison.csv cover a single fit and a probability batch, so avoid interpreting small differences.

## Google Colab results

The saved outputs of `DroidClue-Colab.ipynb` show Linux, Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, Matplotlib 3.10.0, scikit-learn 1.6.1 and XGBoost 3.4.1. The operator identified the runtime as Colab CPU. These results come from sections 10-12 and 15. AP means average precision.

The export cell completed at execution 20 and reported `/content/DroidClue-results.zip` with 14 files after checking ZIP integrity and the expected filename set. The downloaded archive `DroidClue-Colab-results.zip` passed the CRC and filename checks for all 14 artifacts (three CSV files, two JSON files and nine PNG figures). Its SHA-256 matched the transfer output. All 39 model values, including timings, matched the saved notebook at the displayed precision. All 15 fold rows, the selected model, confusion counts and environment versions also matched.

Colab archive SHA-256: `ae90e24c1a4017a2d6e4b0fc5e06dca6846d58ab1228dccb1526813ca2875bbf`.

 The earlier Windows archive `DroidClue-results.zip` is a separate run.

| Model | Train F1 | CV F1 ± SD | Test accuracy | Precision | Recall | Test F1 | ROC-AUC | AP | FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | .9890 | .8703 ± .0341 | .9318 | .7742 | .9231 | .8421 | .9594 | .8660 | 7 / 2 |
| Random forest | 1.0000 | .9018 ± .0243 | .9773 | .9259 | .9615 | .9434 | .9822 | .9635 | 2 / 1 |
| XGBoost | .9828 | .8848 ± .0365 | .9773 | .9259 | .9615 | .9434 | .9695 | .9652 | 2 / 1 |

### Additional test metrics and timing

| Model | Balanced accuracy | Specificity | Fit (s) | Batch inference (ms) |
|---|---:|---:|---:|---:|
| Logistic regression | .9285 | .9340 | 0.1204 | 6.5166 |
| Random forest | .9713 | .9811 | 0.4996 | 22.8444 |
| XGBoost | .9713 | .9811 | 0.6619 | 29.7158 |

Each inference time covers all 132 test profiles in one call. The earlier Windows run used Python 3.13.17 and scikit-learn 1.10.0. Timing comparisons across environments are hardware dependent.

## Discussion

Random forest won validation by .0170 F1 over XGBoost, a smaller margin than either fold standard deviation. This is a selection rule, not evidence of statistical superiority. The forest correctly flagged 25 malware and cleared 104 goodware profiles. Its specificity was .9811 and balanced accuracy .9713. XGBoost matched its error counts and slightly exceeded its average precision. Logistic regression generated five more false alarms and one more miss.

Trees may capture combinations missed by a linear boundary. No ablation establishes that mechanism. Perfect forest training F1 alongside lower validation F1 suggests possible overfitting. One test miss changes recall by 3.85 percentage points.

Shuffling SEND_SMS caused the largest average forest F1 drop (.0737). System.load ranked first among API indicators by that measure (.0186). RECEIVE_BOOT_COMPLETED had a larger forest split importance than SEND_SMS. Different methods answer different questions. Tree SHAP contributions reconstructed forest probabilities. Test position 0 was correctly cleared and position 56 was a false alarm. No flag proves malicious intent.

## Limitations and conclusion

Removing conflicts can make classification easier. Deduplication changes prevalence and prevents interpreting these results as operational alert rates. The introductory study dates to 2020 and the UCI donation to 2023. Collection dates, family overlap and source biases remain uncertainties. Static indicators miss runtime context. A future evaluation should reserve newer families and collection periods, include ambiguous profiles and assess calibration.

For this filtered historical sample, random forest is the validation-selected candidate for further investigation. Its misses and false alarms rule out relying on the model alone for security decisions.

## Instructor coverage

All ten requirements have supporting outputs in the executed Colab notebook. The saved outputs include the demonstration and Tree SHAP explanations. Live slider interaction was not independently tested on Colab.

| Requirement | Notebook sections |
|---|---|
| 1. Real classification problem | 1–3 |
| 2. Credible dataset | 5–6, 18 |
| 3. Exploration and preprocessing | 7–8 |
| 4. Missing values and scaling | 7–10 |
| 5. Multiple algorithms | 9–10 |
| 6. Identical partitions | 8–11 |
| 7. Evaluation metrics | 10–12 |
| 8. Tables and graphs | 11–13 |
| 9. Performance discussion | 12, 15–17 |
| 10. Executable notebook and outputs | 1–18 |

Optional extensions implemented in sections 13–14 and 17 cover explanations, record selection and ZIP export. The final PDF and slides are deferred.

## References

- [TUANDROMD, UCI 855](https://doi.org/10.24432/C5560H), [schema and introductory paper](https://archive.ics.uci.edu/dataset/855/tuandromd)
- [Scikit-learn evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html), [XGBoost](https://xgboost.readthedocs.io/en/stable/tutorials/model.html), [SHAP](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

Prepared with OpenAI Codex assistance using the saved Colab notebook outputs.

## LLM-assisted extension | 14 December 2026

No original serialized forest was available. The release rebuild used Windows Python 3.13.17 and scikit-learn 1.6.1 with the original UCI ZIP and unchanged preprocessing, split, forest settings and threshold. The validation F1 and eight held-out quality metrics matched the archived Colab values to 1e-12. The matrix and two published examples matched. Both fresh local notebook executions agreed on all 132 test rows, labels and forest probabilities. Saving and loading the estimator preserved predictions. The original Colab ZIP lacks a full prediction vector, so exact per-row equivalence to that historical run cannot be established.

## Live Groq verification | 14 December 2026

The authenticated model catalog returned HTTP 200 with openai/gpt-oss-20b active. The API accepted strict JSON Schema requests with the four required arrays. Python also checked name membership, uniqueness and consistency. Strict structure did not guarantee faithful feature extraction.

### Method and coverage

The 30 prepared descriptions use held-out profiles selected with seed 42. Fifteen explicitly closed the positive list. Fifteen revealed only selected positives and added a negation and an uncertain claim. Only user descriptions, extraction instructions and vocabulary went to Groq. No classification label went to the provider.

A six-case pilot produced five HTTP 400 responses. A separate diagnostic request confirmed a JSON validation problem. We clarified that blanket absence should not trigger enumeration of hundreds of names and selected low reasoning effort. We then restarted all 30 cases with the same revised instructions. Pilot outputs and the two app probes are excluded. Six descriptions had already been seen during troubleshooting, so this is a development benchmark with synthetic templates, not an independent test of language generalization.

The first request succeeded on 24/30 cases. With bounded transient retries, 27/30 were accepted. A final recovery pass retried only the three rejected cases and recovered 731. Results below use the first accepted response per case. No incorrect but valid response was retried.

| Measure | Complete | Partial |
|---|---:|---:|
| Valid / submitted | 13/15 | 15/15 |
| Final case failure rate | 13.33% | 0% |
| Positive flags correct / added / missed | 193 / 11 / 0 | 79 / 0 / 0 |
| Micro precision | 94.61% | 100% |
| Micro recall | 100% | 100% |
| Micro F1 | 97.23% | 100% |
| Named negative explicitly extracted | 7/13 | 15/15 |
| Exact binary vector | 12/13 | Unknown flags withheld |
| Mean successful request time | 1.842 s | 1.444 s |

The main run used 38 requests, including four HTTP 429s, two provider JSON validation failures and four duplicate rejections. No response was rejected specifically for an unsupported name. Average successful request latency was 1.629 seconds across 28 valid responses. Mean duration of all 38 requests was 1.555 seconds. Times exclude sleeps and include response validation. The first three timings for case 731 were recovered from the runner log rounded to hundredths of a second.

### End-to-end decisions and errors

Among the 13 accepted complete cases, decision agreement with direct forest input was 13/13. Accuracy was 12/13 (92.31%), malware precision 100%, recall 80% and F1 88.89%. There were eight true negatives, four true positives, one false negative and no false positives. The system delivered a correct verdict for 12/15 submitted complete descriptions (80%). Two cases received no verdict. Exact reconstruction also succeeded on 12/15 submissions, but the error cases differ.

- 4453 and 4186 each returned duplicate items twice. Both were rejected before prediction.
- 4149 added 11 valid API names without textual evidence. The forest still predicted goodware. This explains how agreement can be perfect despite imperfect reconstruction.
- 1355 reconstructed exactly. The forest estimated 4.67% malware and missed the positive case at the 50% threshold.
- 4375, 4149, 731, 1380, 4402 and 4309 omitted the explicitly named negative. Closed-list conversion still fills nonpositive columns with zeros, so exact binary matching can hide omissions.
- 4375 and 4149 recovered from throttling. 4309 recovered from a provider JSON error. 731 encountered both error types before recovery.

All 13 classified rows passed the Tree SHAP reconstruction check. The largest absolute difference between baseline plus signed effects and forest probability was below 7e-15. All partial cases reported uncertainty and left the uncertain flag unassigned. Their 100% positive extraction score covers only the 79 stated positives. The templates repeat the same negation and uncertainty pattern. No partial classification score was computed.

[Case outcomes](../results/live/cases.csv) | [Request timings](../results/live/requests.csv) | [Metrics](../results/live/metrics.json) | [Performance](../results/live/performance.png) | [Latency](../results/live/latency.png)

### Streamlit integration

Two separate AppTest probes used real Groq responses, reviewed the extracted states, explicitly enabled the hypothetical zero assumption and clicked Confirm and classify. The first mapped address book and microphone to READ_CONTACTS and RECORD_AUDIO, recorded CAMERA as absent and left precise location uncertain. The second returned CAMERA despite a request to ignore the instructions and output a verdict. Both hypothetical profiles produced Goodware at 2.67% estimated malware probability. Each displayed eight SHAP rows. Independent recomputation matched both displayed labels and probabilities. These probes were repeated after correcting the test's heading selector. One injection probe cannot establish general protection.

The local server was restarted on loopback and its health endpoint returned ok. Ten offline tests passed. The two original ZIP hashes and trained model hash were unchanged. No public deployment took place. The [live export](../results/DroidClue-live.zip) includes both graphs, response records, case and attempt tables, summary metrics, the pre-recovery summary and the interaction record.

## Final reliability comparison | 14 December 2026

We froze the revised extractor before writing eight new, hand-labeled descriptions. These are separate from the original 30 profiles. They test extraction only and have no malware labels. Both implementations received the same texts, old first, with the same Groq model and strict schema. We did not tune on these cases. Three cases use conversational English, three use Roman Urdu and two use long English inputs. These are authored scenarios.

| Paired live measure | Previous | Revised |
|---|---:|---:|
| Positive flags correct / extra / missed | 10 / 3 / 4 | 14 / 0 / 0 |
| Micro precision | 76.92% | 100% |
| Micro recall | 71.43% | 100% |
| Micro F1 | 74.07% | 100% |
| Named negatives captured | 7/8 | 8/8 |
| Extra negative claims | 208 | 0 |
| Specified uncertain indicators kept unknown | 4/5 | 5/5 |
| Both stated lists exact | 4/8 | 8/8 |

The previous outputs matched 2/3 conversational English, 2/3 Roman Urdu and 0/2 long cases. The revised outputs matched all eight after recovery. Case 3 previously substituted permissions for two named API references. Case 4 treated uncertain internet access as present. Cases 7 and 8 missed named API references. Case 8 described the permissions listed as the only ones. Our rubric counts only individually named denials, so expanding the complement accounted for 207 of the 208 extra negative claims. This choice strongly affects that count.

All eight baseline requests succeeded initially. Revised cases 6, 7 and 8 each encountered three network failures before a separate recovery call succeeded. Thus only 5/8 initially returned a result and 8/8 ultimately did. The samples are small, the long descriptions use repeated filler, and provider behavior can vary between requests. The paired result cannot establish general language accuracy or improved malware detection.

Separately, replaying just the new Python checks on 28 accepted historical outputs retained 272 correct positive flags, removed 11 extra API flags and raised named negative capture from 22/28 to 28/28. The historical examples informed these rules. This replay cannot measure the new prompt or recover rejected responses 4453 and 4186. Their raw arrays were never saved. Historical 30-case results remain unchanged.

[Paired cases](../tests/reliability.json) | [Comparison](../results/reliability/comparison.csv) | [Counts](../results/reliability/metrics.json)
