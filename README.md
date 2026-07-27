<div align="center">

# 🌍 Urban Air Intelligence
### AI-Powered Air Quality Forecasting & Source Attribution Platform

**ET AI Hackathon 2.0 Submission**

Predict tomorrow's pollution. Explain today's pollution.

---

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-Forecasting-EC6B23?style=flat-square)
![NMF](https://img.shields.io/badge/NMF-Source%20Attribution-success?style=flat-square)
![NASA FIRMS](https://img.shields.io/badge/NASA-FIRMS-red?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-Production_API-009688?style=flat-square&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-blue?style=flat-square)
![OpenStreetMap](https://img.shields.io/badge/OpenStreetMap-Geospatial-7EBC6F?style=flat-square&logo=openstreetmap&logoColor=white)
![Open-Meteo](https://img.shields.io/badge/Open--Meteo-Live_Weather-0095D9?style=flat-square)
![Status](https://img.shields.io/badge/ML_Pipeline-Completed-success?style=flat-square)

---

**An AI system capable of identifying pollution sources, forecasting PM2.5 concentrations, and generating explainable insights using satellite fire data, meteorological observations, and air-quality sensor measurements.**

Demo • Architecture • Installation • Usage • Roadmap • Team

</div>

---

- [🚨 Problem Statement](#problem-statement)
- [✨ Features](#features)
- [💡 Motivation](#motivation)
- [🏗️ Complete System Architecture](#complete-system-architecture)
- [📂 Repository Structure](#repository-structure)
- [⚙️ Tech Stack](#tech-stack)
- [📊 Models Used](#models-used)
- [📈 Results](#results)
- [▶️ Installation](#installation)
- [🚀 Hackathon Progress](#hackathon-progress)
- [👥 Team](#team)
- [🙏 Acknowledgements](#acknowledgements)
- [📜 License](#license)

---
<a id="problem-statement"></a>

# 🚨 Problem Statement

Urban air pollution is rarely caused by a single source.

A sudden spike in PM2.5 may originate from

- Vehicular traffic
- Industrial emissions
- Biomass burning
- Construction dust
- Seasonal agricultural fires

Current AQI dashboards only report **how polluted** the air is.

They do **not explain**

- Why pollution increased
- Which source contributed the most
- Whether pollution is likely to worsen in the coming hours

This project addresses these challenges through a unified AI pipeline capable of

- Forecasting PM2.5 concentrations
- Identifying dominant pollution sources
- Incorporating satellite-observed fire activity
- Providing explainable outputs suitable for downstream LLM agents

---
<a id="features"></a>

# ✨ Features

## 🌍 Explainable Pollution Source Attribution

Estimate the contribution of major pollution sources for every prediction using an interpretable machine learning pipeline.

**Supported source categories**

- 🚗 Traffic Emissions
- 🏭 Industrial Emissions
- 🔥 Biomass Burning
- 🧪 Solvent / VOC Emissions

Additional capabilities:

- Confidence score for every attribution
- Explainable factor mapping using NMF
- Fire-aware biomass estimation using NASA VIIRS observations
- Automatic handling of missing fire data during inference

---

## 📈 Hyperlocal PM2.5 Forecasting

Forecast future PM2.5 concentrations using historical air quality, weather observations, and temporal patterns.

**Forecast horizons**

- ⏱️ 1 Hour Ahead
- 📅 24 Hours Ahead
- 🗓️ 48 Hours Ahead

Model inputs include:

- Historical PM2.5 observations
- Meteorological variables
- Temporal lag features
- Rolling statistical features
- Seasonal & cyclic time encodings
- Satellite-derived fire indicators

---

## 🔥 Satellite Fire Intelligence

Integrates **NASA FIRMS VIIRS** satellite observations to quantify the impact of biomass burning on urban air quality.

Extracted fire features include:

- Fire Count
- Fire Radiative Power (FRP)
- Near Fire Zone Statistics
- Far Fire Zone Statistics
- Upwind Fire Detection
- Distance-based Fire Aggregation

---

## 🚓 Enforcement Intelligence *(Work in Progress)*

An AI-powered enforcement assistant designed to support environmental agencies by identifying likely emission sources and recommending inspection priorities.

Planned capabilities include:

- Pollution hotspot identification
- Industry prioritization
- Fire-event correlation
- Explainable inspection recommendations
- Automated environmental alerts

---

## 🗺️ Multi-City Comparative Dashboard *(Work in Progress)*

Interactive analytics platform for monitoring and comparing air quality across multiple cities.

Planned visualizations include:

- AQI Trends
- Pollution Source Attribution
- Forecast Comparison
- Historical Analysis
- Cross-City Benchmarking
- Interactive Geospatial Maps

---

## 🩺 Citizen Health Advisory *(Planned)*

An LLM-powered advisory system that converts technical air-quality predictions into easy-to-understand health guidance.

Planned features:

- Personalized health recommendations
- Multilingual support
- AQI-based precautionary measures
- Source-aware recommendations
- Vulnerable population alerts
- Natural language explanations

---

## 🤖 Multi-Agent AI Workflow

The complete solution is designed as a **LangGraph-based Multi-Agent System**, where specialized AI agents collaborate to solve different parts of the environmental monitoring workflow.

Current agent architecture:

- 🌍 Source Attribution Agent
- 📈 Forecasting Agent
- 🚓 Enforcement Intelligence Agent *(In Progress)*
- 🩺 Health Advisory Agent *(Planned)*
- 🗺️ Dashboard & Analytics Agent *(In Progress)*

Together, these agents form an end-to-end intelligent urban air quality monitoring and decision-support platform.

---
<a id="motivation"></a>

# 💡 Motivation

Most existing air-quality systems answer only one question

> "How polluted is the air?"

This project attempts to answer three.

> **What caused today's pollution?**

> **What will pollution look like tomorrow?**

> **How confident is the model in its prediction?**

---
<a id="complete-system-architecture"></a>

# 🏗️ Complete System Architecture

```
                                                NASA FIRMS
                                            Satellite Fire Data
                                                    │
                                                    │
                                                    ▼
                                            Fire Feature Builder
                                                    │
                                                    │
                        CAAQMS Sensors ─────► Final Dataset ◄──── AQI Dataset
                                                    │
                                                    ▼
                                               Data Cleaning
                                                    │
                                                    ▼
                                            MissForest Imputation
                                                    │
                                                    ▼
         ─────────────────────────────────────────────────────────────────────────────────────────

                                            Attribution Pipeline
        
                                                Pollutants
                                                    │
                                                    ▼
                                            NMF Source Separation
                                                    │
                                          Automatic Factor Mapping
                                                    │
                                         Fire Assisted Biomass Split
                                                    │
                                           Confidence Estimation
                                                    │
                                                    ▼
                                                Traffic %
                                               Industrial %
                                                Biomass %
                                                  VOC %
        
        ─────────────────────────────────────────────────────────────────────────────────────────
        
                                           Forecasting Pipeline
        
                                            Historical PM2.5
                                                Weather
                                             Fire Features
                                              Lag Features
                                            Rolling Features
                                           Temporal Features
                                                    │
                                                    ▼
                                                 XGBoost
                                                    │
                                                    ▼
                                             PM2.5 Forecasts
                                                 1 Hour
                                                 24 Hour
                                                 48 Hour
        
        ─────────────────────────────────────────────────────────────────────────────────────────
        
                                              Pipeline API
                                                    │
                                                    ▼
                                           LangGraph Agent (WIP)
                                                    │
                                                    ▼
                                        Natural Language Explanations
```

---
<a id="repository-structure"></a>

# 📂 Repository Structure

```text
├── 01_source_attribution/
│   ├── attribution_outputs/                 # Saved NMF models, imputers, mappings and attribution artifacts
│   ├── 01_source_attribution_nmf.ipynb      # Pollution source attribution using NMF and fire-aware biomass estimation
|
├── 02_aqi_forecasting/
│   ├── forecasting_outputs/                 # Saved forecasting models, feature lists and preprocessing artifacts
│   ├── 02_forecasting_final.ipynb           # PM2.5 forecasting (1h, 24h, 48h) using XGBoost
│
│   outputs/                                 # Batch inference predictions and evaluation outputs
|
├── preprocessing/
│   ├── combine_aqi.py
│   ├── combine_caaqms.py
│   ├── combine_viirs.py
│   ├── final_join.py
│   ├── combine_aqi_test.py
│   ├── combine_viirs_test.py
│   └── final_test_join.py
│
├── test_data/                               # Sample unseen station data used for end-to-end testing
│
├── data/                                    # Raw and processed datasets used for training
│
├── pipeline.py                              # End-to-end inference pipeline (imputation → attribution → forecasting)
├── run_batch_inference.py                   # Runs the complete pipeline over an entire test dataset
│
├── main.py(WIP)
├── pyproject.toml                           # Project dependencies
└── README.md
```

---
<a id="tech-stack"></a>

# ⚙️ Tech Stack

| Category | Technologies |
|----------|--------------|
| **Programming Language** | Python 3.12 |
| **Machine Learning** | Scikit-learn, XGBoost, Non-negative Matrix Factorization (NMF), MissForest |
| **Data Processing** | Pandas, NumPy, Joblib |
| **Data Visualization** | Matplotlib, Seaborn |
| **Satellite Data Processing** | NASA FIRMS VIIRS, Geospatial Distance Calculations (Haversine), Bearing & Upwind Analysis |
| **Air Quality Data** | CPCB, CAAQMS, Hourly AQI Datasets |
| **AI Frameworks** | LangChain, LangGraph *(Work in Progress)* |
| **Model Persistence** | Joblib |

---
<a id="models-used"></a>

# 📊 Models Used

| Module | Model |
|----------|-------|
| Missing Value Imputation | MissForest |
| Source Attribution | Non-negative Matrix Factorization |
| Forecasting | XGBoost |
| Fire Attribution | Rule-Based Fire Weighting |
| Explainability | Reconstruction Error |

---
<a id="results"></a>

# 📈 Results

Current pipeline is capable of

✅ Source Attribution

✅ PM2.5 Forecasting

✅ Fire-aware Biomass Estimation

✅ Confidence Estimation

✅ Batch Inference

---
<a id="installation"></a>

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/Code-r4Life/Urban-Air-Intelligence.git
cd urban-air-intelligence
```

## Using uv

If you already have **uv** installed,

```bash
uv sync
```

If not, install it first.

**Windows**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---
<a id="hackathon-progress"></a>

# 🚀 Hackathon Progress

| Problem Statement Requirement | Our Solution | Current Status |
|-------------------------------|--------------|:--------------:|
| **1. Geospatial Pollution Source Attribution Engine** | Built an explainable pollution source attribution pipeline using **Non-negative Matrix Factorization (NMF)**, meteorological observations, and **NASA VIIRS fire data**. The system estimates contributions from traffic, industrial emissions, biomass burning, and VOC sources while generating confidence scores and interpretable factor mappings. | ✅ Completed |
| **2. Hyperlocal Predictive AQI Forecasting Agent** | Developed a **multi-horizon PM2.5 forecasting pipeline** that predicts air quality **1 hour, 24 hours, and 48 hours ahead** using XGBoost, temporal lag features, rolling statistics, meteorological variables, and satellite-derived fire information. | ✅ Completed |
| **3. Enforcement Intelligence & Prioritisation Agent** | Developing an AI-powered enforcement assistant that correlates pollution forecasts, source attribution, fire activity, and emission hotspots to recommend inspection priorities for environmental agencies. | ✅ Completed |
| **4. Multi-City Comparative Intelligence Dashboard** | Building an interactive dashboard for comparing pollution trends, source attribution, forecasts, and environmental indicators across multiple cities in India. | ✅ Completed |
| **5. Citizen Health Risk Advisory System** | Developing an LLM-powered multilingual advisory system that generates personalized health recommendations based on forecast AQI, dominant pollution sources, and vulnerable population groups. | ✅ Completed |
| **LangGraph Multi-Agent Workflow** | Integrating all AI modules into a unified multi-agent architecture using **LangGraph**, enabling autonomous reasoning, forecasting, source attribution, enforcement recommendations, and citizen advisory generation. | ✅ Completed |
| **Real-Time Sensor Integration** | Planned deployment pipeline for ingesting live CAAQMS observations and NASA VIIRS satellite data for continuous end-to-end inference. | 🚧 Planned |

---
<a id="team"></a>

# 👥 Team

* **Shinjan Saha**
* **Arya Gupta**
* **Srijan Sarkar**
* **Pritam Paul**

---
<a id="acknowledgements"></a>

# 🙏 Acknowledgements

- Central Pollution Control Board (CPCB)
- Continuous Ambient Air Quality Monitoring Stations (CAAQMS)
- NASA FIRMS (Fire Information for Resource Management System)
- ET AI Hackathon 2.0

---
<a id="license"></a>

# 📜 License

This repository has been developed as part of **ET AI Hackathon 2.0**.

---

<div align="center">

### ⭐ If you found this project interesting, consider giving it a star!

Made with ❤️ by Team Outlaws

</div>
