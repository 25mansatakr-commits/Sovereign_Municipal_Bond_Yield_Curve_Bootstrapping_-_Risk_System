# Assignment 12: Sovereign & Municipal Bond Yield-Curve Bootstrapping & Risk System

**Domain:** Fixed Income Analytics  
**Student:** Krishna Mansata

## Project contents

```text
Sovereign_Municipal_Bond_Yield_Curve_Bootstrapping_-_Risk_System/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── assignment12_dataset.csv
└── outputs/
```

`main.py` is the runnable Python implementation. The input dataset is included in `data/`, so it does not need to be uploaded separately when the repository is cloned.

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and create a new notebook.
2. Clone this repository:

```python
!git clone https://github.com/25mansatakr-commits/Sovereign_Municipal_Bond_Yield_Curve_Bootstrapping_-_Risk_System.git
%cd Sovereign_Municipal_Bond_Yield_Curve_Bootstrapping_-_Risk_System
```

3. Install the Python dependencies:

```python
!pip install -r requirements.txt
```

4. Install Java 17 for the PySpark section:

```python
!apt-get -qq update
!apt-get -qq install -y openjdk-17-jdk-headless
```

5. Run the assignment:

```python
!python main.py
```

The script reads `data/assignment12_dataset.csv` automatically. No manual CSV upload is required.

## Run on a computer

Use Python 3.10 or newer. From a terminal opened in the project directory, run:

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

Java 17 is needed for the PySpark processing section. If Java or PySpark is unavailable, the script reports that the PySpark section was skipped. The TensorFlow and FastAI examples are optional and are skipped if those packages are not installed. PyTorch is included in the required dependencies because the script uses it directly.

## Generated files

Running the script creates processed CSV files and model/data outputs under `data/`, plots under `outputs/`, and a wheel package under `dist/`. These are generated when the program runs and do not need to be committed before the first run.
