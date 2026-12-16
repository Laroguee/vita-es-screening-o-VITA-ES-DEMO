# VITA-ES: Plataforma Edge-to-Cloud de Tamizaje de Cáncer de Mama

[![Huawei ICT Competition](https://img.shields.io/badge/Huawei%20ICT%20Competition-2026--2027-red?style=for-the-badge&logo=huawei)](https://e.huawei.com/en/talent/#/ict-academy/ict-competition)
[![Track](https://img.shields.io/badge/Track-Innovation%20Competition-blue?style=for-the-badge)](https://e.huawei.com)
[![Topic](https://img.shields.io/badge/Topic%201-AI%20Applications%20Powered%20by%20Huawei%20Cloud-orange?style=for-the-badge)](https://www.huaweicloud.com)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.63+-FF4B4B?style=for-the-badge&logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

## 📑 Resumen Ejecutivo

**VITA-ES** es una plataforma de **Software como Dispositivo Médico (SaMD Clase IIa) y Gemelo Digital Bioeléctrico agnóstica al hardware** para el triaje oportuno de cáncer de mama mediante **Espectroscopía de Bioimpedancia Eléctrica (EIS)** e Inteligencia Artificial Multimodal diseñada para **Huawei Cloud** (**ModelArts, ECS, RDS, DCS e IoTDA**).

El cáncer de mama es la neoplasia maligna más frecuente y la principal causa de mortalidad por cáncer en mujeres a nivel mundial. En América Latina y zonas rurales o periurbanas, más del 65% de los diagnósticos se realizan en etapas tardías (Estadios III y IV) debido a la escasez de mastógrafos digitales, barreras geográficas y listas de espera de meses para biopsias.

Dado que el diseño, fabricación y certificación eléctrica (`IEC 60601-1`) de la sonda física exceden el plazo de la competencia, **VITA-ES** se presenta hoy como un **Gemelo Digital Bioeléctrico + motor de IA clínica entrenado con 791 casos reales** (y compatible con archivos CSV de espectrómetros EIS comerciales), validando el modelado de **Cole-Cole**, el interlock de calidad **SQI**, la explicabilidad **TreeSHAP** y la arquitectura **Huawei Cloud** para quedar listo *plug-and-play* cuando el dispositivo físico de adquisición esté fabricado post-competencia.

---

## 🏛️ Arquitectura Edge-to-Cloud con Huawei Cloud

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                   DISPOSITIVO EDGE                                     │
│  Sonda Portátil VITA-ES (Microcontrolador + Frontend de Bioimpedancia AD5933)           │
│  ┌─────────────────────────┐          ┌─────────────────────────────────────────────┐  │
│  │ Ingesta Multifrecuencia │          │ Inferencia Ultra-Rápida Offline             │  │
│  │ (15.625 kHz a 1.0 MHz)  │─────────▶│ MindSpore Lite Edge Engine (~6 ms)          │  │
│  └─────────────────────────┘          └─────────────────────────────────────────────┘  │
└───────────────────────────────────────┬────────────────────────────────────────────────┘
                                        │ Telemetría Segura (BLE 5.3 / 4G LTE-M / TLS 1.3)
                                        ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                  HUAWEI CLOUD SUITE                                    │
│                                                                                        │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │  Huawei Cloud ECS (Elastic Cloud Server - EulerOS / c7.large.2)                  │  │
│  │  Gateway de Servicios Clínicos & Plataforma Web Interactiva Streamlit            │  │
│  └─────────────────────────┬───────────────────────────────────────┬────────────────┘  │
│                            │                                       │                   │
│                            ▼                                       ▼                   │
│  ┌───────────────────────────────────────┐   ┌──────────────────────────────────────┐  │
│  │ Huawei Cloud ModelArts                │   │ Huawei Cloud DCS (Redis 6.0)         │  │
│  │ • Online Inference API (Ascend 910B)  │   │ • Búfer de telemetría de espectros   │  │
│  │ • Reentrenamiento continuo federado   │   │ • Sub-millisecond streaming cache    │  │
│  │ • Monitoreo de Data Drift             │   │ • Gestión de sesiones de sondas      │  │
│  └───────────────────────────────────────┘   └──────────────────────────────────────┘  │
│                            │                                                           │
│                            ▼                                                           │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │ Huawei Cloud RDS (Relational Database Service - PostgreSQL 14 Enterprise)        │  │
│  │ • Almacenamiento seguro y cifrado en reposo (KMS AES-256)                        │  │
│  │ • Expedientes clínicos electrónicos de pacientes, curvas EIS y firmas médicas   │  │
│  │ • Trazabilidad conforme a estándares HIPAA y normativas de salud                 │  │
│  └──────────────────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🧬 Fundamentos Biofísicos: Modelo de Cole-Cole en Tejido Mamario

Las células del parénquima mamario se comportan como circuitos eléctricos complejos compuestos por resistencias intra y extracelulares ($R_i, R_e$) y capacitores dieléctricos de membrana lipídica ($C_m$).

La impedancia compleja $Z(\omega)$ en función de la frecuencia angular $\omega = 2\pi f$ se describe formalmente mediante la **ecuación de Cole-Cole**:

$$Z(\omega) = R_\infty + \frac{R_0 - R_\infty}{1 + (j \omega \tau)^\alpha}$$

Donde:
* **$R_0$ (Impedividad a frecuencia cero, $I_0$):** Resistencia dominada exclusivamente por el espacio extracelular.
* **$R_\infty$:** Resistencia a frecuencia infinita donde la membrana celular se vuelve eléctricamente transparente.
* **$\tau$:** Tiempo característico de relajación dipolar.
* **$\alpha$ ($0 < \alpha \le 1$):** Parámetro de distribución y dispersión de Cole.

### 🔬 ¿Por qué el Cáncer altera la Bioimpedancia?
1. **Proliferación celular desordenada y angiogénesis:** El tejido tumoral maligno presenta membranas celulares depolarizadas, rotura de uniones intercelulares estrechas (gap junctions) y un marcado incremento de fluidos intersticiales y electrolitos (Na+, Cl-).
2. **Caída drástica de $R_0$ ($I_0$):** Mientras el tejido graso sano y el estroma conectivo presentan valores de $I_0 > 1500\ \Omega$, el **Carcinoma** colapsa la resistencia extracelular a rangos de **$250 - 550\ \Omega$**.
3. **Desplazamiento del Arco de Nyquist:** El semicírculo en el plano $(Z', -Z'')$ se reduce drásticamente de diámetro ($DA$) y el pico reactivo ($-Z''_{\max}$, *Max IP*) se contrae, proporcionando una firma biométrica distintiva.

---

## 📁 Arquitectura del Repositorio

```text
VITA-ES-DEMO/
├── Data/
│   ├── breast_tissue.csv          # Cohorte EIS real (Jossinet / UCI, N=106, 6 clases)
│   ├── dataR2.csv                 # Cohorte metabólica real (Coimbra BCCD, N=116)
│   └── wdbc.data                  # Cohorte citológica FNA real (Wisconsin WDBC, N=569)
├── models/
│   ├── model_xgb.pkl              # Campeón en sensibilidad oncológica (XGBoost)
│   ├── model_rf.pkl / model_svm.pkl / model_cnn1d.keras
│   ├── model_coimbra.pkl / model_wdbc.pkl
│   ├── vitanet_int8_weights.npz   # Pesos cuantizados INT8 (compresión 4.0x)
│   ├── onnx/                      # Artefactos ONNX Opset 14 para MindSpore Lite Edge
│   └── models_comparison.json     # Métricas reproducibles 5-Fold CV + curvas ROC + TreeSHAP
├── modelarts_deploy/
│   ├── customize_service.py       # Microservicio REST oficial para Huawei Cloud ModelArts
│   ├── config.json                # Especificación OpenAPI /v1/infers/vita-es-triage
│   ├── mindspore_vitanet.py       # Definición nativa MindSporeVitaNet1D (mindspore.nn.Cell)
│   └── test_modelarts_local.py    # Prueba local de contrato HTTP ModelArts
├── src/
│   ├── data_loader.py             # Carga de datasets reales y ecuación Cole-Cole
│   ├── feature_extraction.py      # Extracción de 9 parámetros EIS e Interlock SQI (Taubin)
│   ├── models_zoo.py              # Entrenamiento 5-Fold CV, curvas ROC, TreeSHAP e INT8
│   ├── inference.py               # Motor multimodal bayesiano (N=791), TreeSHAP y Grafo SRS
│   ├── uncertainty.py             # Clinical Uncertainty Index (CUI) calibrado por SNR
│   ├── sonda_emulator.py          # Gemelo Digital HIL (AD5933/AD5940 + tramas BLE 5.0)
│   └── cloud_services.py          # Conectores duales Huawei Cloud (IoTDA, ModelArts, RDS, DCS)
├── app.py                         # Estación Clínica Interactiva en Streamlit (4 pestañas)
├── Dockerfile                     # Contenedor endurecido (UID 1001) para Huawei Cloud ECS
├── docker-compose.yml             # Orquestación local/ECS (App + PostgreSQL + Redis)
├── deploy_huawei_cloud.sh         # Aprovisionamiento automatizado vía Huawei Cloud KooCLI
├── LICENSE                        # Licencia Open-Source MIT
└── README.md                      # Documentación técnica oficial
```

---

## 📊 Las 9 Características Biofísicas Canónicas

| Característica | Nombre Completo | Significado Fisiológico |
| :--- | :--- | :--- |
| **I0** | Zero-Frequency Impedivity | Resistencia extracelular ($R_0$ en $\Omega$). Principal predictor tumoral. |
| **PA500** | Phase Angle at 500 kHz | Ángulo de fase sensible a la capacitancia de membrana celular. |
| **HFS** | High-Frequency Slope | Pendiente del ángulo de fase entre 500 kHz y 1 MHz. |
| **DA** | Spectral Distance | Distancia euclídea entre los extremos espectrales (15.6 kHz y 1 MHz). |
| **Area** | Semicircle Area | Integral del semicírculo de impedancia en el plano de Nyquist. |
| **A/DA** | Normalized Area | Área normalizada por $DA$; cuantifica la dispersión dipolar. |
| **Max IP** | Maximum Imaginary Part | Pico reactivo máximo ($-Z''_{\max}$); punto de frecuencia de relajación. |
| **DR** | Low-to-High Real Drop | Diferencia $I_0 - Z'_{1000}$; refleja la penetración intracelular. |
| **P** | Spectral Curve Length | Longitud total del arco de impedancia en el plano complejo. |

---

## 🚦 Semáforo de Riesgo y Triaje Clínico (Mapeo Pre-Imagen ACR BI-RADS® v2025)

La plataforma traduce las probabilidades bioeléctricas y multimodales a un equivalente de triaje pre-imagen homologado con el estándar **ACR BI-RADS® v2025 Manual** (incluyendo indicación clínica estructurada, composición/densidad mamaria **A–D**, localización horaria y campos auditables AOM en **Huawei Cloud RDS**):

* 🔴 **ALTO RIESGO (Carcinoma / Regla Oncológica v2025):**
  * *Categoría Equivalente:* **BI-RADS 4A / 4B / 4C / 5** (sub-estratificación por severidad de probabilidad posterior; prohíbe asignar Categoría 3 si la indicación es cáncer de mama actual).
  * *Acción:* Derivación prioritaria a **Biopsia con Aguja Gruesa (BAG)** guiada por imagen y mamografía/ultrasonido diagnóstico urgente (plazo máximo: 7 días hábiles).
* 🟣 **NO CONCLUYENTE / RECALL (`CUI > 55%` o fallo `SQI`):**
  * *Categoría Equivalente:* **BI-RADS 0 (Incompleto — Evaluación Adicional)**
  * *Acción:* Bloquea el alta automática ante señal ruidosa o zona fronteriza y exige ultrasonido/mamografía confirmatoria.
* 🟡 **RIESGO MODERADO (Fibroadenoma / Mastopatía - Lesión Benigna Proliferativa):**
  * *Categoría Equivalente:* **BI-RADS 3 (Probablemente Benigno, >0%–≤2%)**
  * *Acción:* Evaluación complementaria por ecografía mamaria y vigilancia clínica a corto plazo (0 a 6 meses).
* 🟢 **BAJO RIESGO (Tejido Mamario Sano - Glandular / Conectivo / Adiposo):**
  * *Categoría Equivalente:* **BI-RADS 1/2 (Negativo / Hallazgo Benigno)**
  * *Acción:* Continuar con esquema regular de tamizaje preventivo anual y generación de informe clínico oficial de **7 secciones ACR BI-RADS® v2025**.

---

## 🚀 Guía de Instalación y Ejecución Local

### 1. Prerrequisitos
* Python 3.10 o superior (recomendado Python 3.12).
* Git.

### 2. Clonar el Repositorio y Crear Entorno Virtual
```bash
git clone https://github.com/Laroguee/vita-es-screening-o-VITA-ES-DEMO.git
cd VITA-ES-DEMO

# Crear y activar entorno virtual
python -m venv venv
# En Windows:
venv\Scripts\activate
# En Linux/macOS:
source venv/bin/activate
```

### 3. Instalar Dependencias
```bash
pip install -r requirements.txt
```

### 4. Entrenar y Validar el Model Zoo de IA Médica
```bash
python src/models_zoo.py
```
*Resultados verificables de Validación Cruzada Estratificada ($k=5$, $N=106$ casos reales de Jossinet — sincronizados con [`models/models_comparison.json`](models/models_comparison.json)):*

| Modelo del Model Zoo | Exactitud Histológica (6 Clases) | Exactitud Triaje BI-RADS (3 Niveles) | Sensibilidad Carcinoma (`car`) | Especificidad Carcinoma (`car`) | ROC-AUC Carcinoma | ROC-AUC Macro (OvR) | Latencia Media |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Campeón)** | **71.70%** | **83.96%** | **90.48%** | **96.47%** | **0.9591** | 0.9126 | **0.07 ms** |
| **Ensamble Multimodelo** | 70.75% | 82.08% | **90.48%** | 95.29% | **0.9731** | **0.9236** | 0.77 ms |
| **1D CNN (VITA-Net)** | 68.87% | 78.30% | 80.95% | 95.29% | **0.9630** | 0.9044 | 12.05 ms |
| **Balanced Random Forest** | 67.92% | 80.19% | 85.71% | 94.12% | **0.9737** | 0.9188 | 0.66 ms |
| **SVM (Kernel RBF)** | 60.38% | 73.58% | 85.71% | 95.29% | **0.9754** | 0.8824 | **0.04 ms** |

*Modelos Auxiliares de Fusión Multimodal ($k=5$ Stratified CV) y Explicabilidad:*
* **Coimbra BCCD (`dataR2.csv`, $N=116$):** Exactitud CV = **72.41%** | Sensibilidad = **75.00%**
* **Wisconsin WDBC (`wdbc.data`, $N=569$):** Exactitud CV = **97.36%** | Sensibilidad = **94.34%**
* **Explicabilidad Clínica (XAI):** Atribución local exacta **TreeSHAP** (`pred_contribs=True`) en tiempo real por paciente + Grafo de Conocimiento Normativo (**SRS El Salvador RTS 11.03.04:23 / MINSAL / ACR BI-RADS**).
* **Optimización Edge Huawei MindSpore / INT8:** Definición nativa `MindSporeVitaNet1D (mindspore.nn.Cell)` en `modelarts_deploy/mindspore_vitanet.py` y pesos cuantizados `vitanet_int8_weights.npz` (compresión **4.0x**).

### 5. Iniciar la Aplicación Streamlit
```bash
streamlit run app.py
```
Abra su navegador en: **`http://localhost:8501`**

---

## 🐳 Despliegue con Docker (Huawei Cloud ECS / CCE)

### Construcción de la Imagen:
```bash
docker build -t vita-es-platform:v1.0 .
```

### Ejecución del Contenedor:
```bash
docker run -d -p 8501:8501 --name vita-es-app vita-es-platform:v1.0
```

Verificar estado y healthcheck:
```bash
docker ps
curl http://localhost:8501/_stcore/health
```

---

## ☁️ Integración con Huawei Cloud: Estado Actual vs. Escalado Regional

Siguiendo las guías oficiales del *11th Huawei ICT Competition (Q7/Q8/Q12)*, se establece una separación explícita entre lo que **ya opera hoy en el prototipo funcional** y lo que se **aprovisionará en nube gestionada al recibir los vouchers de la Etapa Regional**:

### ✅ Implementado en el Prototipo Actual (Etapa Preliminar / Nacional)
1. **Conector Dual Huawei Cloud (`src/cloud_services.py`):**
   * **Huawei Cloud RDS (PostgreSQL) — Modo Dual:** Ejecuta transacciones SQL ACID reales con auditoría criptográfica `SHA-256` sobre SQLite local (`Data/vita_es_rds.db`) o PostgreSQL en Docker (`docker-compose.yml`), listo para cambiar a **Huawei Cloud RDS for PostgreSQL 15** mediante `HUAWEI_RDS_HOST`.
   * **Huawei Cloud DCS (Redis) — Modo Dual:** Almacenamiento llave-valor de sesiones con `TTL 3600s` y latencia real medida (`1.47 ms`), compatible con **Huawei Cloud DCS for Redis** vía `HUAWEI_DCS_HOST`.
   * **Huawei Cloud ModelArts (Servicio Empaquetado):** Microservicio REST completo en `modelarts_deploy/customize_service.py` y `config.json` (`/v1/infers/vita-es-triage`), verificado localmente (`python modelarts_deploy/test_modelarts_local.py`).
   * **Huawei Cloud IoTDA & Cloud Eye / LTS:** Publicación en vivo de tramas firmadas (`$oc/devices/VITA-PRB-0428/sys/properties/report`) y stream auditable en `Data/cloud_eye_lts_logs.json`.
2. **Edge AI (MindSpore Lite / ONNX INT8):** Exportación `ONNX Opset 14` (`models/onnx/`) y cuantización estática `INT8` (`models/vitanet_int8_weights.npz`, reducción `4.0x`).
3. **Automatización DevOps (`Dockerfile`, `docker-compose.yml`, `deploy_huawei_cloud.sh`):** Scripts listos para despliegue en **Huawei Cloud ECS** mediante **Huawei KooCLI (`hcloud`)**.

### 🚀 Planificado para Escalado Cloud (Etapa Regional con Voucher Huawei Cloud — 100% Software/Cloud)
1. **Huawei Cloud ECS (EulerOS / Ubuntu `c7.large.2`):** Levantamiento en instancia pública con IP Elástica y puerto `8501` ejecutando `bash deploy_huawei_cloud.sh`, alimentado por el Gemelo Digital y barridos EIS reales en CSV.
2. **Huawei Cloud ModelArts Online Service (Ascend NPU):** Publicación del paquete `modelarts_deploy/` como endpoint HTTPS público con auto-escalado.
3. **Huawei Cloud RDS for PostgreSQL 15 + KMS, DCS for Redis e IoTDA gestionados:** Activación directa vía variables de entorno sin cambiar código de aplicación.

### 🛠️ Hoja de Ruta Post-Competencia (Fuera del Calendario del Concurso)
1. **Integración Física *Plug-and-Play*:** Fabricación y certificación eléctrica (`IEC 60601-1`) del PCB de la sonda portátil (`AD5940/ESP32-S3`), acoplándose directamente al contrato MQTT/BLE de **Huawei Cloud IoTDA** ya entrenado y validado.
2. **Validación Clínica Multicéntrica:** Estudios prospectivos y registro sanitario ante la **SRS El Salvador (`RTS 11.03.04:23`)**.

---

## 📚 Referencias Científicas

1. **J. Jossinet (1996).** *Variability of impedivity in normal and pathological breast tissue.* Medical & Biological Engineering & Computing, 34(5): 346-350.
2. **J. E. Silva, J. P. Marques de Sá, J. Jossinet (2000).** *Classification of Breast Tissue by Electrical Impedance Spectroscopy.* Medical & Biological Engineering & Computing, 38(1): 26-30.
3. **K. S. Cole, R. H. Cole (1941).** *Dispersion and absorption in dielectrics. I. Alternating current characteristics.* The Journal of Chemical Physics, 9(4): 341-351.
4. **World Health Organization (WHO) (2024).** *Global Breast Cancer Initiative Implementation Framework: Assessing, strengthening and monitoring cancer early detection and diagnosis.*

---

## 👩‍💻 Equipo de Desarrollo VITA-ES
* **Universidad:** Universidad Don Bosco (El Salvador)
* **Estudiantes:**
  * **Luis Alejandro Ramos Ordoñez** *(Team Leader — Arquitectura Cloud IA, Model Zoo & Cuantización Edge)*
  * **Marjorie Nicole Cabrera Rauda** *(Ingeniería Biomédica, Biofísica Cole-Cole & Regulación Sanitaria SRS)*
  * **Gabriel Enrique Pérez Romero** *(Sistemas Ciberfísicos, Telemetría Huawei IoTDA & Estación Clínica)*
* **Instructor Académico:** Prof. **Rodrigo Eduardo Pinto Santos**
* **Competencia:** 11th Huawei ICT Competition 2026-2027
* **Track:** Innovation Competition — *Topic 1: Creating Innovative AI Applications Powered by Huawei Cloud*
