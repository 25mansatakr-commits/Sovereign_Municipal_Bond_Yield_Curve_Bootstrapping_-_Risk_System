# Assignment 12: Sovereign & Municipal Bond Yield-Curve Bootstrapping & Risk System

**Domain:** Fixed Income Analytics  
**Student:** Krishna Mansata

## 1. Project Overview

This project implements a Sovereign and Municipal Bond Yield-Curve Bootstrapping and Risk Analytics System using Python.

It covers bond pricing, yield curve construction, risk measurement, statistical analysis, machine learning, data processing, and interest rate simulation.

## 2. Project Structure

```text
Sovereign_Municipal_Bond_Yield_Curve_Bootstrapping_-_Risk_System/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── assignment12_dataset.csv
│
└── outputs/
```

The dataset is already included in the `data/` directory. No separate dataset upload is required.

The `outputs/` directory and other generated files are created automatically when the program runs.

## 3. Requirements

- Python 3.10 or newer
- Java 17 (required for PySpark)
- Google Colab or a local Python environment
- Internet connection for installing dependencies

## 4. Running the Project in Google Colab

Follow these steps to execute the complete assignment.

### Step 1: Open Google Colab

Visit https://colab.research.google.com/ and create a new notebook.

### Step 2: Clone the GitHub Repository

Run the following command:

```python
!git clone https://github.com/25mansatakr-commits/Sovereign_Municipal_Bond_Yield_Curve_Bootstrapping_-_Risk_System.git
```

### Step 3: Enter the Project Directory

```python
%cd /content/Sovereign_Municipal_Bond_Yield_Curve_Bootstrapping_-_Risk_System
```

### Step 4: Install Python Dependencies

```python
!pip install -r requirements.txt
```

### Step 5: Install Java 17

Java 17 is required for the PySpark processing section.

```python
!apt-get -qq update
!apt-get -qq install -y openjdk-17-jdk-headless
```

### Step 6: Configure Java Environment

```python
import os

os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
os.environ["PATH"] = os.environ["JAVA_HOME"] + "/bin:" + os.environ["PATH"]
```

### Step 7: Execute the Assignment

```python
!python main.py
```

The program will execute the assignment and generate the required outputs automatically.

**Note:** Run `main.py` as a Python script using `!python main.py`. Do not paste the entire script into a notebook cell.

## 5. Running the Project on a Local Computer

### Step 1: Clone the Repository

```bash
git clone https://github.com/25mansatakr-commits/Sovereign_Municipal_Bond_Yield_Curve_Bootstrapping_-_Risk_System.git
```

### Step 2: Open the Project Directory

```bash
cd Sovereign_Municipal_Bond_Yield_Curve_Bootstrapping_-_Risk_System
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Install and Configure Java 17

Install Java 17 and configure the `JAVA_HOME` environment variable according to your operating system.

### Step 6: Run the Program

```bash
python main.py
```

## 6. Dataset Information

The project uses the dataset:

`data/assignment12_dataset.csv`

The dataset is loaded automatically by `main.py` using its relative project path.

There is no need to upload or manually specify the dataset when running the project from the cloned repository.

## 7. Dependencies

The following Python libraries are used:

- NumPy
- Pandas
- Matplotlib
- SciPy
- Patsy
- Statsmodels
- Scikit-learn
- Numba
- h5py
- PySpark
- PyTorch
- Setuptools
- Wheel

TensorFlow and FastAI are optional components. Their sections are skipped if the respective packages are not installed.

## 8. Generated Outputs

When the program executes successfully, it generates processed datasets, analytical outputs, plots, and model-related files.

Examples of generated plots include:

- `outputs/curve_fit.png`
- `outputs/hull_white_paths.png`
- `outputs/yield_curve_3d.png`

Additional generated files include processed CSV datasets, HDF5 files, memory-mapped data, and a Python wheel package.

These files are generated automatically during execution.

## 9. Important Notes

1. Make sure the complete repository is cloned before running the program.
2. Do not remove or rename the dataset inside the `data/` directory.
3. Install the dependencies before executing `main.py`.
4. Java 17 is required for the PySpark section.
5. TensorFlow and FastAI are optional.
6. Run the program from the project directory using the provided instructions.

---

**End of README**
