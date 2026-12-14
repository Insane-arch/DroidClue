# DroidClue viva guide

## What is the learning task?

**Artificial intelligence** is the field of making computers perform tasks such as recognizing patterns and making decisions. **Machine learning** uses examples to learn a rule. In **supervised learning**, those examples have known labels. Here **binary classification** predicts one of two labels, goodware (0) or malware (1).

A **feature** is one input. An Android permission such as CAMERA indicates requested access. An API is a function exposed to software, such as a camera operation. A static API flag records a reference in the extracted data. It cannot tell us if the function actually ran.

## How do we prepare and evaluate data?

**Preprocessing** checks for invalid values, encodes labels and resolves repeated profiles. One row is empty. Two groups have identical inputs with both labels. We exclude both groups and count each other profile once. This reduces repeated evidence and changes the population.

**Leakage** occurs when information unavailable at prediction time influences learning or evaluation. Repeated inputs across partitions can inflate performance. Split unique profiles first and fit the scaler inside the training pipeline.

**Training** estimates model parameters. **Cross-validation** rotates the validation fold through five partitions of training data. Stratification keeps class proportions similar. We select by mean malware F1. **Testing** assesses that frozen choice on the remaining 20%. The three test scores are descriptive.

**Overfitting** means learning details that fail to generalize. A persistent gap between training and validation performance is a warning sign.

## How do the classifiers work?

- **Logistic regression** learns a weighted sum and maps it to a probability with a sigmoid. Scaling affects the penalty applied to coefficients.
- **Random forest** averages probabilities from many trees that see different sampled rows and feature subsets.
- **XGBoost** builds trees in sequence using loss gradients to improve previous predictions. Small trees and gradual updates help control complexity.

## How do we read the scores?

| Actual / predicted | Goodware | Malware |
|---|---|---|
| Goodware | True negative (TN) | False positive (FP), false alarm |
| Malware | False negative (FN), miss | True positive (TP) |

- Accuracy is the fraction of all correct decisions.
- Precision = TP / (TP + FP). How many alerts were right?
- Recall = TP / (TP + FN). How much malware did we catch?
- F1 = 2TP / (2TP + FP + FN). A high score needs both precision and recall.
- Specificity = TN / (TN + FP). Balanced accuracy averages specificity and recall.
- ROC-AUC measures how often a random positive ranks above a random negative, counting ties as half. Average precision weights precision by gains in recall across thresholds.

## How do we explain decisions?

Explainable AI makes the factors behind a model decision inspectable. Global feature importance summarizes a model across examples. Forest importance credits useful splits. Permutation importance checks how much F1 falls after shuffling one column. Correlated flags can mask one another.

SHAP assigns contributions to features relative to a reference prediction. Together with the baseline they reconstruct the model output in the stated units. A missing flag can contribute too. Neither a contribution nor a coefficient proves malicious intent.

## Likely questions

**Why did malware become the minority?** Many malware rows repeat the same profiles. Counting each profile once changes the class mix.

**Can two distinct apps have identical features?** Yes. A profile is a limited description, not an app identifier. Conflicting labels demonstrate the ambiguity.

**Why use F1 instead of accuracy?** Predicting only the majority class can yield high accuracy and miss every malware profile. F1 focuses on the positive class, but does not include TN.

**What does seed 42 do?** It fixes random choices for repeatability within an environment. Library versions and hardware can still affect results and timing.

**Would you switch if another model wins on test?** No. That would turn the test set into selection data and require a fresh independent evaluation.

**How would you demonstrate the result?** Show the validation winner, read its confusion matrix, then compare one correct example with a mistake. Explain the units and sign of one contribution.

**Is it an antivirus?** No. It classifies historical feature profiles. It cannot inspect an APK, infer runtime behavior, verify probability calibration or establish detection of new families.

## LLM and Streamlit viva

**Who decides the class?** The fixed Random Forest uses the reviewed binary vector. Groq returns only extracted claims. Tree SHAP explains the model output.

**Why both schema and Python checks?** JSON structure cannot guarantee a real column, a truthful statement or mutually exclusive states.

**What happens to "might request camera access"?** It belongs in ambiguities until confirmed. Roman Urdu: Shayad ka matlab haan nahin hota.

**Why ask before zero filling?** A missing statement is unknown. Filling it changes the input and can move the decision. Roman Urdu: Zikr na hona aur ijazat na hona alag baatein hain.

**How do we prevent leakage?** Only the description goes to the extractor as user data. Labels stay in evaluation. The test set never selects the classifier.

**Can we call the language pipeline 97.73% accurate?** No. That is the structured-profile forest score. See the live evaluation below for separate scores.

**What is a mock?** A controlled answer replacing the network call so that the rest of the program can be checked reliably. It cannot prove the provider understood a sentence.

**Why cache the model?** Streamlit reruns the script on interactions. Caching avoids repeated loading. Session state keeps each user's review separate.

**Why trust the model file?** Joblib can execute code while loading. Use only the reviewed release and verify its checksum before loading.

**How does the app fail safely?** Invalid input stops prediction. Missing credentials leave manual mode available. A SHAP mismatch stops the explanation.

**What did AI assist with?** Codex assisted with implementation, documentation and tests. Groq performed live extraction. See CODE_WALKTHROUGH.md for the actual code path.


## Live Groq viva | 14 December 2026

**How did you verify availability?** An authenticated catalog lookup listed openai/gpt-oss-20b as active. Live strict requests returned the four expected lists. The application still checks duplicates, contradictions and names.

**Did all 30 succeed?** We attempted all 30. The first calls yielded 24 valid results. After retries 28 were usable. Two failed twice because they contained duplicate items. We kept those failures in the denominator for coverage.

**What is the extraction result?** We pooled 193 correctly reported, 11 extra and zero missed positives over 13 accepted complete cases. Precision was 94.61%, recall 100% and F1 97.23%. Twelve vectors matched exactly. Fifteen partial descriptions reproduced all 79 stated positives, with no claim about unmentioned ones.

**Does exact matching prove negation understanding?** No. Only seven of 13 valid complete outputs explicitly captured the named negative. Filling a closed list with zeros can hide that omission. Roman Urdu: Zero bharne se jawab mil sakta hai, lekin is se yeh sabit nahin hota ke model ne nafi samjhi.

**Why is agreement 100% but accuracy 92.31%?** Agreement compares two predictions by the same forest. Accuracy compares the prediction to the true label. The forest missed source row 1355 even with the correct vector.

**How many users received a correct decision?** On the synthetic complete cases, 12 of 15 got the correct decision, one got a wrong decision and two got no decision.

**What does the SHAP check prove?** All 13 sets of signed contributions added to the baseline reconstructed the predicted probability. It checks arithmetic, not the truth of any permission claim.

**What was the response time?** Accepted calls averaged 1.63 seconds. Rate-limit waits can make the actual user wait longer.

**Does passing an injection test make the system immune?** No. The tested request for a verdict was ignored. A different prompt could still induce a wrong allowed feature. The model never sees credentials as prompt text and has no tools.

## Reliability questions

**What is the difference between a repeat and a conflict?** CAMERA twice in one list is one claim. CAMERA in both present and absent is a contradiction. We keep the first occurrence of each item and reject contradictory states.

**Why might the new guard miss a real indicator?** It requires matching words or aliases. A new synonym, Roman Urdu spelling or unusual punctuation may fail the check. The reviewer can correct it.

**Why avoid inferring Camera.open from camera permission?** Authorization and a static method reference are distinct observations. The API rule looks for the class and method together.

**Does 8/8 mean 100% malware detection?** No. The examples measure exact stated feature lists after retries. They have no malware ground truth. Only five revised requests succeeded initially.

**Why keep the old benchmark?** Changing it would obscure what was measured. Replaying accepted responses tests a filter in isolation.

**Roman Urdu:** Aik hi feature do dafa aaye to aik martaba ginain. Agar woh haan aur nahin dono mein ho to jawab rok dein. Shayad ka matlab maloom nahin hai.
