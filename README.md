<div align="center">

<a href="https://easyomicsmarker.vercel.app"><img src="assets/banner.svg" alt="EasyOmicsMarker" width="100%"></a>

### Machine learning for omics biomarkers, without writing code.

Find, validate and explain biomarkers from your omics data in a few clicks.<br>
Everything runs in your browser, so your data never leave your computer.

[![License: MIT](https://img.shields.io/badge/License-MIT-1E40AF.svg)](LICENSE)
[![Next.js](https://img.shields.io/badge/Next.js-14.2-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![Pyodide](https://img.shields.io/badge/Pyodide-0.27.2-6D28D9)](https://pyodide.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[**Web app**](https://easyomicsmarker.vercel.app) · [Quick start](#quick-start) · [User guide](#user-guide) · [AI assistant](#omicsai-assistant) · [FAQ](#faq) · [Citation](#citation)

</div>

---

## Table of contents

- [About](#about)
- [Highlights](#highlights)
- [How it compares](#how-it-compares)
- [Quick start](#quick-start)
  - [Use the web app](#use-the-web-app)
  - [Run it on your own computer](#run-it-on-your-own-computer)
  - [Deploy your own copy](#deploy-your-own-copy)
- [User guide](#user-guide)
  - [Built-in tutorial](#built-in-tutorial)
  - [The twelve steps](#the-twelve-steps)
  - [Preparing your data](#preparing-your-data)
  - [Choosing an analysis](#choosing-an-analysis)
  - [Validation](#validation)
  - [Reading the results](#reading-the-results)
  - [Testing biomarkers on a new cohort](#testing-biomarkers-on-a-new-cohort)
  - [Exporting figures, tables and the report](#exporting-figures-tables-and-the-report)
- [Omics.AI assistant](#omicsai-assistant)
  - [Choosing a provider](#choosing-a-provider)
  - [Adding your API key](#adding-your-api-key)
  - [Running a private model with LM Studio](#running-a-private-model-with-lm-studio)
  - [Using your institution's AI server](#using-your-institutions-ai-server)
  - [What the assistant can see](#what-the-assistant-can-see)
- [Privacy and security](#privacy-and-security)
- [Models and metrics](#models-and-metrics)
- [Technical details](#technical-details)
- [FAQ](#faq)
- [Citation](#citation)
- [License](#license)
- [Affiliations](#affiliations)
- [Contact](#contact)

---

## About

EasyOmicsMarker is a no-code web application that takes bench scientists and clinicians through a complete machine-learning analysis of omics data. Upload a table of measurements, define the outcome, and the app guides you step by step: quality control, model training, nested cross-validation, explanations, and a report with methods and results ready for a manuscript.

It is built for people who know their biology but not Python or R. Every model is fitted in Python compiled to WebAssembly ([Pyodide](https://pyodide.org/)) inside the browser. There is no server, no account and no upload: the data stay on your computer.

## Highlights

<table>
<tr>
<td width="50%" valign="top">

**🎯 Three prediction tasks**<br>
Two-class, multi-class and survival (time to event).

**🧹 Data quality first**<br>
Missing values, distributions, PCA and the Kaplan-Meier curve of the cohort, before any model is trained.

**🧭 Four analysis modes**<br>
Single model, compare algorithms, compare feature sets, and optimal panel search.

**🧬 Consensus biomarkers**<br>
Train several algorithms on identical splits and keep the features they agree on.

**✅ Rigorous validation**<br>
Nested cross-validation with repeated seeds. Imputation, scaling and tuning are fitted inside the training folds only.

**🔍 Explainable results**<br>
See which features drive each prediction, for every model.

</td>
<td width="50%" valign="top">

**🧪 New cohorts**<br>
Test a consensus or a selected panel on an independent dataset in a new run.

**💬 Omics.AI assistant**<br>
Discuss your results with the AI model of your choice, using your own key. Patient-level data are never sent to cloud AI.

**📄 Publication-ready output**<br>
Journal-style figures (Nature, JAMA, Lancet, NEJM), assembled figure panels, CSV tables, and an auto-written methods and results report.

**🎓 Guided from start to finish**<br>
A tutorial on every page, plain-language hints, and warnings when a setting may mislead.

**🔒 Private by design**<br>
No server, no account, no upload. Your data stay in your browser.

**🆓 Free and open source**<br>
MIT licensed. Use it online or run it on your own computer.

</td>
</tr>
</table>

<table>
  <tr>
    <td><img src="assets/results.png" alt="Summary of survival results"></td>
    <td><img src="assets/time-roc.png" alt="Time-dependent ROC curves"></td>
  </tr>
  <tr>
    <td align="center"><sub>Performance at a glance</sub></td>
    <td align="center"><sub>Time-dependent ROC curves</sub></td>
  </tr>
  <tr>
    <td><img src="assets/shap.png" alt="Feature explanations"></td>
    <td><img src="assets/consensus.png" alt="Consensus biomarkers across models"></td>
  </tr>
  <tr>
    <td align="center"><sub>Which features drive the predictions</sub></td>
    <td align="center"><sub>Consensus biomarkers across models</sub></td>
  </tr>
</table>

## How it compares

EasyOmicsMarker compared with existing tools for omics biomarker analysis:

<table>
<thead>
<tr><th align="left">Feature</th><th><b>EasyOmicsMarker</b></th><th>Profiler</th><th>cBioProfiler</th><th>MetaboAnalyst 6.0</th><th>OmicLearn</th><th>AutoXAI4Omics</th><th>SIAMCAT</th><th>Bravo-Merodio et al.</th></tr>
</thead>
<tbody>
<tr><td>Intuitive GUI</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
<tr><td colspan="9"><b>Analysis tasks</b></td></tr>
<tr><td>Binary classification</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
<tr><td>Multiclass (3+ classes)</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td></tr>
<tr><td>Survival analysis</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
<tr><td colspan="9"><b>Data input and preparation</b></td></tr>
<tr><td>Input data QC</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">✅</td><td align="center">–</td></tr>
<tr><td>Data processing</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
<tr><td colspan="9"><b>Biomarker discovery</b></td></tr>
<tr><td>Feature selection</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
<tr><td>Compact panel search</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
<tr><td>Feature-set comparison</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
<tr><td colspan="9"><b>Modeling and validation</b></td></tr>
<tr><td>Number of models</td><td align="center"><b>13</b></td><td align="center">23</td><td align="center">6</td><td align="center">5</td><td align="center">7</td><td align="center">13</td><td align="center">6</td><td align="center">4</td></tr>
<tr><td>Hyperparameter tuning</td><td align="center">✅</td><td align="center">–</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
<tr><td>Validation</td><td align="center"><b>Nested CV and hold-out test set</b></td><td align="center">CV</td><td align="center">Nested CV</td><td align="center">CV</td><td align="center">CV</td><td align="center">Hold-out test set</td><td align="center">CV</td><td align="center">CV</td></tr>
<tr><td colspan="9"><b>Privacy and access</b></td></tr>
<tr><td>Data security</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
<tr><td>No coding or installation</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
<tr><td colspan="9"><b>Interpretation and reporting</b></td></tr>
<tr><td>Explainable AI</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td></tr>
<tr><td>AI assistant</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
<tr><td>Technical report</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">✅</td></tr>
<tr><td>Auto-written Methods</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
<tr><td colspan="9"><b>Ready-to-use deliverables</b></td></tr>
<tr><td>Publication-ready plots</td><td align="center">✅</td><td align="center">✅</td><td align="center">–</td><td align="center">✅</td><td align="center">–</td><td align="center">✅</td><td align="center">✅</td><td align="center">✅</td></tr>
<tr><td>Figure panel assembly</td><td align="center">✅</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">–</td></tr>
</tbody>
</table>

<sub>AI: artificial intelligence, CV: cross-validation, QC: quality control.</sub>

---

## Quick start

### Use the web app

1. Open **[easyomicsmarker.vercel.app](https://easyomicsmarker.vercel.app)** in a recent version of Chrome, Edge, Firefox or Safari.
2. Click **Run Analysis**.
3. Follow the steps in the sidebar. Click **Tutorial** at the top right at any time for a walkthrough of the page you are on.

Nothing to install. The first run downloads the Python runtime once, and later runs start faster.

Not ready with your own data? Pick a built-in example on the Data step:

| Example | Task |
| --- | --- |
| ICGC LIRI-JP, liver cancer | Two-class (tumor vs non-tumor) |
| IBD lipidomics | Multi-class (three groups) |
| TCGA-LIHC, liver cancer | Survival (overall survival) |

### Run it on your own computer

If you prefer not to use our hosted web app, for example on a network without internet access or under your institution's data policy, you can install and run EasyOmicsMarker locally.

**Requirements:** [Node.js](https://nodejs.org/) 18 or later and [Git](https://git-scm.com/).

```bash
git clone https://github.com/datalegacy/EasyOmicsMarker.git
cd EasyOmicsMarker
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). For a faster production build:

```bash
npm run build
npm start
```

> [!NOTE]
> The browser downloads the Python runtime (Pyodide) and its packages from the jsDelivr CDN the first time an analysis runs, so the first run needs an internet connection.

### Deploy your own copy

EasyOmicsMarker is a standard Next.js app and can be hosted on any platform that supports Next.js. With [Vercel](https://vercel.com/):

1. Fork this repository on GitHub.
2. In Vercel, click **Add New → Project** and import your fork.
3. Keep the detected framework (Next.js) and the default build settings, then click **Deploy**.

---

## User guide

### Built-in tutorial

Every page of the app has its own guided tour. Click **Tutorial** at the top right at any time: the tour highlights each part of the page and explains what it does and how to choose. Click **Next** to move on, or **Skip tutorial** to close it.

<table>
  <tr>
    <td><img src="assets/tutorial-button.jpg" alt="The Tutorial button at the top right of the app"></td>
    <td><img src="assets/tutorial-tour.jpg" alt="The guided tour explaining the step panel"></td>
  </tr>
  <tr>
    <td align="center"><sub>Click <b>Tutorial</b> at the top right</sub></td>
    <td align="center"><sub>The tour walks you through the page</sub></td>
  </tr>
</table>

The AI assistant panel and the Export page have their own tours too.

### The twelve steps

<p align="center"><img src="assets/workflow.svg" alt="The twelve steps of an analysis" width="100%"></p>

| # | Step | What you do |
| :-: | --- | --- |
| 1 | **Mode** | Choose two-class, multi-class or survival |
| 2 | **Data** | Upload a CSV or Excel file, or pick an example |
| 3 | **Target** | Choose the class column, or the follow-up time and event columns |
| 4 | **Quality** | Review the data and choose how missing values and scaling are handled |
| 5 | **Analysis** | Single model, compare algorithms, compare feature sets or optimal panel search |
| 6 | **Features** | Select the features to use |
| 7 | **Models** | Choose the algorithms |
| 8 | **Explanations** | Turn feature explanations on or off |
| 9 | **Validation** | Set the cross-validation folds, training ratio and repeats |
| 10 | **Review** | Check the settings and run |
| 11 | **Results** | Explore metrics, plots and explanations |
| 12 | **Export** | Download figures, tables and the report |

You can go back to any earlier step from the sidebar.

### Preparing your data

Files are `.csv` or Excel, with samples in rows and features in columns. Values should be normalized and, for omics data, log-transformed. The **Download sample data** button on the Data step gives a template for each task.

| Column | Content |
| --- | --- |
| Sample ID | First column, one unique identifier per sample |
| Class (two-class, multi-class) | Two classes, or three or more classes |
| Follow-up time (survival) | Numeric time to the event or to the last follow-up |
| Event (survival) | `1` for an event, `0` for censored |
| Features | Numeric columns: genes, proteins, metabolites or clinical variables |

- **Files with features in rows** are detected and transposed.
- **Outcome columns** (class, time, event) are detected automatically and kept out of the predictors. If a column is detected wrongly, you can tick it to use it as a predictor anyway.
- **Missing values** are handled on the Quality step: kNN or median imputation, or dropping features or samples.

### Choosing an analysis

| Mode | Use it when you want to |
| --- | --- |
| **Single model** | Train and evaluate one algorithm. |
| **Compare algorithms** | Train several algorithms on the same splits, compare their performance, and find the consensus biomarkers they agree on. |
| **Compare feature sets** | Test whether one feature set predicts better than another, with a paired Wilcoxon test across seeds. |
| **Optimal panel search** | Find the smallest panel, from up to 50 candidates, that predicts almost as well as all of them (NSGA2-CHS), checked on a held-out test set. |

### Validation

Performance is estimated with **nested cross-validation**:

- The **outer loop** estimates how well the model generalizes: each fold is scored by a model that never saw it during training or tuning.
- The **inner loop** tunes the hyperparameters within each outer training fold.
- **Imputation, scaling and feature selection** are fitted on the training folds only, so no information leaks from the test folds.
- **Repeated seeds** show how stable the results are.

Optimal panel search also keeps a **held-out test set** that is used only once, to check the final panel.

### Reading the results

- **Summary tiles:** the main metric of each model at a glance.
- **Two-class and multi-class:** ROC and precision-recall curves, confusion matrix, calibration, and per-class metrics.
- **Survival:** Kaplan-Meier curves by predicted risk group with the log-rank test, time-dependent ROC and AUC, Brier score and hazard ratios.
- **Importance and explanations:** which features drive each model's predictions.
- **Consensus:** the features most models agree on, with a Venn or UpSet plot of model agreement.

Every plot can be restyled, and the **How to read this** notes explain what it shows.

### Testing biomarkers on a new cohort

On the Consensus tab, click **Analyze these consensus features in a new run**. After an optimal panel search, click **Analyze the selected panel in a new run**. The new run opens at the Mode step with the same task. Then upload the independent dataset on the Data step. The new run uses only the features in the panel. The other features of the new cohort are ignored, and the app tells you if any panel feature is missing.

### Exporting figures, tables and the report

- **Figures:** PNG, JPG, PDF or TIFF at 300 or 600 DPI (or a custom resolution), in a generic style or the style of Nature, JAMA, The Lancet or NEJM.
- **Figure panels:** assemble several plots into one multi-panel figure labeled A, B, C…. Plots are grouped by type, so a whole group can be added, removed or moved at once, and the group button puts several plots under one letter, side by side or stacked.
- **Tables:** every result table as CSV.
- **Report:** methods and results written for you, with references, in Markdown, Word or PDF.

---

## Omics.AI assistant

Omics.AI is an optional chat panel where you can discuss your data and results with an AI model of your choice: ask what a plot means, which biomarkers look promising, or for help writing the Methods. Open it with the round AI button at the top right of the app.

The assistant uses **your own API key**. Your questions go straight from your browser to the provider you choose. Nothing passes through our server.

### Choosing a provider

| Provider | Models | Cost | Get a key |
| --- | --- | --- | --- |
| **OpenRouter** (easiest) | GPT, Claude, Gemini and many more with one key | Prepaid credits, some models are free | [openrouter.ai/settings/keys](https://openrouter.ai/settings/keys) |
| **Google AI Studio** | Gemini | Free tier, no card needed | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| **OpenAI** | GPT | Pay as you go | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |
| **Anthropic** | Claude | Pay as you go | [platform.claude.com/settings/keys](https://platform.claude.com/settings/keys) |
| **Qwen** (Alibaba Model Studio) | Qwen | Free quota for new users | [Model Studio API keys](https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/api-key) |
| **Local AI** | Any model in LM Studio, or your institution's server | Free on your own computer | No key needed for LM Studio |

> [!IMPORTANT]
> A ChatGPT Plus or Claude Pro subscription does **not** include API access. API keys are billed separately by each provider.

> [!WARNING]
> Free models on OpenRouter and the free tier of Google AI Studio may use your prompts to improve their products. Do not use them for confidential data.

### Adding your API key

1. Open Omics.AI and click **Model and API key**.
2. **Provider:** choose one of the providers above.
3. **API key:** paste your key and click **Check key**. With OpenRouter you can instead click **Connect with OpenRouter** and sign in, with no key to copy.
4. **Model:** pick a model from the list, or click **Find working models**. The app sends a one-word test to the most likely models and stops after five that work, to save your quota.
5. Tick **Remember keys on this device** if you want the key kept for next time. It is stored only in this browser.

Each provider has a step-by-step guide in the panel: click the **Step-by-step guide** link under the key field.

<details>
<summary><b>Step by step for each provider</b></summary>
<br>

**OpenRouter**
1. Sign up at [openrouter.ai](https://openrouter.ai/) (Google or GitHub sign-in works).
2. Add credits at [Credits](https://openrouter.ai/settings/credits) (not needed for free models).
3. Open [Keys](https://openrouter.ai/settings/keys) and create a new key.
4. Copy the key (shown only once) and paste it in the app, or click **Connect with OpenRouter**.

**Google AI Studio**
1. Sign in at [aistudio.google.com](https://aistudio.google.com/) with a Google account.
2. Open [API keys](https://aistudio.google.com/apikey) and click **Create API key**.
3. Choose a project for the key (new accounts get a default project).
4. Copy the key and paste it in the app.

**OpenAI**
1. Sign in at [platform.openai.com](https://platform.openai.com/).
2. Add a payment method and credit under [Billing](https://platform.openai.com/settings/organization/billing/overview).
3. Open [API keys](https://platform.openai.com/api-keys) and click **Create new secret key**.
4. Copy the key (shown only once) and paste it in the app.

**Anthropic**
1. Sign up for a Claude Console account at [platform.claude.com](https://platform.claude.com/) (separate from a claude.ai subscription).
2. Buy credits under [Billing](https://platform.claude.com/settings/billing).
3. Open [API keys](https://platform.claude.com/settings/keys) and click **Create key**.
4. Copy the key (shown only once) and paste it in the app.

**Qwen**
1. Create an account at [alibabacloud.com](https://www.alibabacloud.com/).
2. Open [Model Studio](https://modelstudio.console.alibabacloud.com/ap-southeast-1) and agree to the terms to activate the free quota.
3. Open [API Key](https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/api-key) and click **Create API Key**.
4. Copy the key (shown only once) and paste it in the app. To avoid charges after the free quota, turn on **Free Quota Only** in the console.

</details>

### Running a private model with LM Studio

With Local AI, the model runs on your own computer and nothing leaves it. It is free, and it is the only option that can receive patient-level data. You need a fairly strong computer (16 GB of memory or more).

1. Install [LM Studio](https://lmstudio.ai/) and open it.
2. Download a model that reads images (marked as vision), for example Gemma or Qwen-VL.
3. In LM Studio, switch on the local server and turn on **Enable CORS**.
4. In Omics.AI, choose **Local AI**, keep the address `http://localhost:1235/v1` (or use the address LM Studio shows), and pick your model.

If you switched on authentication in LM Studio, paste its API token as the key. Chrome or Edge may ask to allow access to devices on your local network: click **Allow**.

### Using your institution's AI server

1. Get the server address (it usually ends in `/v1`) and, if needed, an API key from your IT team. The server must be OpenAI-compatible and allow requests from this site (CORS).
2. In Omics.AI, choose **Local AI**, replace the address with your server's, and paste the key.
3. Click **Check key**, then pick a model or use **Find working models**.
4. Tick **This server is approved for patient data at my institution** only if your institution has approved it. Otherwise patient-level data stay on your computer.

### What the assistant can see

You choose what to share with each message: summaries of the data, settings, metrics, plots and tables. With a cloud provider, **patient IDs and per-patient values are never sent**. Only Local AI on your own computer, or an institution server you have marked as approved, can receive patient-level data, and only if you tick them.

---

## Privacy and security

- **No upload.** Files are read by your browser. All computation runs locally in WebAssembly.
- **No account and no tracking of your data.** There is no backend that stores datasets or results.
- **AI is optional and under your control.** Requests go directly from your browser to the provider you choose, with your own key, and cloud providers never receive patient-level data.
- **Keys stay with you.** API keys are kept in memory, or in your browser's storage only if you tick **Remember keys on this device**.
- **Self-hosting.** Institutions can run their own copy (see [Run it on your own computer](#run-it-on-your-own-computer)).

---

## Models and metrics

| Task | Models |
| --- | --- |
| Two-class and multi-class | Random forest, support vector machine, PLS-DA, logistic regression, elastic net, neural network, XGBoost, LightGBM, CatBoost |
| Survival | Ridge-penalized Cox, elastic-net Cox, random survival forest, gradient-boosted Cox |

| Task | Metrics |
| --- | --- |
| Two-class and multi-class | AUC, AUPRC, balanced accuracy, sensitivity, specificity, PPV, NPV, F1, MCC, confusion matrix |
| Survival | Harrell's C-index, time-dependent AUC and ROC, Brier score, integrated Brier score, calibration slope, Kaplan-Meier risk groups with the log-rank test |

---

## Technical details

<details>
<summary><b>Software versions</b></summary>
<br>

| Component | Version | Role |
| --- | --- | --- |
| **Next.js** | 14.2.35 | Web application framework |
| `react` | 18.3.1 | User interface |
| **Pyodide** | 0.27.2 | Python 3.12.7 runtime in WebAssembly |
| `numpy` | 2.0.2 | Numerical computing |
| `scipy` | 1.14.1 | Statistics and optimization |
| `pandas` | 2.2.3 | Reading data tables |
| `scikit-learn` | 1.6.1 | Classification models, cross-validation and metrics |
| `xgboost` | 2.1.2 | Gradient boosting and gradient-boosted Cox |
| `lightgbm` | 4.5.0 | Gradient boosting |
| `statsmodels` | 0.14.4 | Statistical tests |
| `optuna` | 5.0.0 | Bayesian hyperparameter tuning |
| `lime` | 0.2.0.1 | Local explanations |

Survival models, SHAP, SurvSHAP(t) and CatBoost are implemented in NumPy and follow lifelines, scikit-survival, shap, survshap and catboost. Third-party assets are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

</details>

<details>
<summary><b>Project structure</b></summary>
<br>

```text
EasyOmicsMarker/
├── app/                  Next.js pages, layout and global styles
├── components/           Charts, AI chat panel, guided tour and UI components
├── lib/                  Data handling, export, report writing, AI providers and the worker bridge
│   └── ml.worker.js      Web worker that runs Pyodide
├── python/
│   └── ml_pipeline.py    Machine-learning pipeline run inside the browser
├── public/               Built-in example datasets, templates and images
└── assets/               Images used in this README
```

`npm run dev` and `npm run build` copy `python/ml_pipeline.py` into `public/py/` so the browser can load it.

</details>

---

## FAQ

<details>
<summary><b>Is my data uploaded anywhere?</b></summary>
<br>
No. The file is read by your browser and every model is trained on your computer. The only optional exception is the AI assistant, which sends only what you choose, and never patient-level data to cloud providers.
</details>

<details>
<summary><b>How large can my dataset be?</b></summary>
<br>
It depends on your computer's memory, because everything runs in the browser. Datasets with hundreds of samples and tens of thousands of features work on a typical laptop. For very large datasets, filter features first, use fewer models or repeats, or close other tabs.
</details>

<details>
<summary><b>Why is the first run slow?</b></summary>
<br>
The first run downloads the Python runtime and its scientific packages into your browser. They are cached, so later runs start faster.
</details>

<details>
<summary><b>Do I need to know machine learning?</b></summary>
<br>
No. Every step has defaults that suit most studies, a tutorial, and plain-language hints. The app also warns you when a setting may give misleading results, for example a dataset that is too small for the chosen validation.
</details>

<details>
<summary><b>Do I need an API key?</b></summary>
<br>
Only for the optional Omics.AI assistant. The analysis itself needs no key and no account. Google AI Studio has a free tier, and Local AI with LM Studio is free.
</details>

<details>
<summary><b>Can I use it offline?</b></summary>
<br>
Run it locally (see <a href="#run-it-on-your-own-computer">Run it on your own computer</a>). The first analysis needs internet access to download the Python runtime. After that, the browser cache is used.
</details>

<details>
<summary><b>How do I report a bug or ask for a feature?</b></summary>
<br>
Open an issue on <a href="https://github.com/datalegacy/EasyOmicsMarker/issues">GitHub Issues</a> or email us (see <a href="#contact">Contact</a>).
</details>

---

## Citation

A manuscript describing EasyOmicsMarker is in preparation. Until it is published, please cite this repository:

```bibtex
@software{easyomicsmarker2026,
  title  = {EasyOmicsMarker: a no-code web application for omics biomarker discovery and validation},
  author = {Le, Hoang Bach Dat and Long, Nguyen Phuoc},
  year   = {2026},
  version = {1.0.0},
  url    = {https://github.com/datalegacy/EasyOmicsMarker}
}
```

## License

Released under the [MIT License](LICENSE).

## Affiliations

[CGU - The Pharmaco-Omics Lab](https://pharmacoomics.com/)
- Graduate Institute of Biomedical Sciences, College of Medicine, Chang Gung University, Taoyuan 333, Taiwan
- Molecular Medicine Research Center, Chang Gung University, Taoyuan 333, Taiwan.

## Contact

**CGU - The Pharmaco-Omics Lab** · [pharmacoomicslab@gmail.com](mailto:pharmacoomicslab@gmail.com)

- Nguyen Phuoc Long, MD, PhD (PI)
- [Dat Le](https://github.com/datalegacy) (Main Developer)
- [Kien Doan](https://github.com/kientrungdoan) (Developer)


Questions, bug reports and feature requests are welcome in [GitHub Issues](https://github.com/datalegacy/EasyOmicsMarker/issues).

<div align="center">
<br>
<sub>Made with care at Chang Gung University, Taiwan.</sub>
</div>
