                       

import os
import sys
import shutil
import inspect
import tempfile
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                                                                           
import matplotlib.pyplot as plt

os.chdir(Path(__file__).resolve().parent)                                          
Path("data").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)


def show_plot(name):
    plt.savefig(f"outputs/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved outputs/{name}.png")


dataset_path = Path("data/assignment12_dataset.csv")
if not dataset_path.exists():
    raise FileNotFoundError("Place assignment12_dataset.csv inside the data/ folder next to this script.")
data = pd.read_csv(dataset_path)
print("Dataset shape:", data.shape)
print(data["record_type"].value_counts())


from abc import ABC, abstractmethod

class DayCountConventionError(Exception):
    pass


class Bond(ABC):
    def __init__(self, name, face_value, coupon_rate=0.0, years=1):
        self.name = name
        self.face_value = float(face_value)
        self.coupon_rate = float(coupon_rate)
        self.years = float(years)

    def year_fraction(self, days, convention="ACT/365"):
        if convention == "ACT/365":
            return days / 365
        elif convention == "30/360":
            return days / 360
        else:
            raise DayCountConventionError("Unsupported convention: " + convention)

    @abstractmethod
    def price(self, market_yield):
        pass


class ZeroCouponBond(Bond):
    def price(self, market_yield):
        return self.face_value / (1 + market_yield) ** self.years


class FixedRateBond(Bond):
    def cash_flows(self):
        times = np.arange(0.5, self.years + 0.001, 0.5)
        flows = np.full(len(times), self.face_value * self.coupon_rate / 2)
        flows[-1] += self.face_value
        return times, flows

    def price(self, market_yield):
        times, flows = self.cash_flows()
        return np.sum(flows / (1 + market_yield / 2) ** (2 * times))


class CallableBond(FixedRateBond):
    def __init__(self, name, face_value, coupon_rate, years, call_price):
        super().__init__(name, face_value, coupon_rate, years)
        self.call_price = float(call_price)

    def price(self, market_yield):
        normal_price = super().price(market_yield)
        call_value = self.call_price / (1 + market_yield) ** min(self.years, 3)
        return min(normal_price, call_value)


zero_bond = ZeroCouponBond("Zero Bond", 1000, years=3)
fixed_bond = FixedRateBond("Fixed Bond", 1000, 0.05, 5)
callable_bond = CallableBond("Callable Bond", 1000, 0.06, 5, 1030)

print("Zero coupon price:", zero_bond.price(0.04))
print("Fixed rate bond price:", fixed_bond.price(0.045))
print("Callable bond price:", callable_bond.price(0.045))

try:
    print(fixed_bond.year_fraction(180, "BAD"))
except DayCountConventionError as error:
    print("Custom exception:", error)

quote_df = data[data["record_type"] == "QUOTE"].copy()
trade_df = data[data["record_type"] == "TRADE"].copy()

bond_columns = [
    "bond_id", "issuer", "bond_type", "tenor",
    "coupon_rate", "face_value", "maturity_date"
]
bond_df = quote_df[bond_columns].drop_duplicates("bond_id").copy()

quote_fields = [
    "date", "bond_id", "yield", "bid_yield",
    "ask_yield", "mid_yield", "dealer"
]
quote_table = quote_df[quote_fields].copy()

combined = (
    quote_table
    .pipe(lambda d: d.dropna(subset=["mid_yield"]))
    .merge(bond_df, on="bond_id", how="left")
    .assign(bid_ask_spread=lambda d: (d["ask_yield"] - d["bid_yield"]).abs())
)

print("Bond reference rows:", len(bond_df))
print("Dealer quote rows:", len(quote_df))
print("Illustrative trade rows:", len(trade_df))
print(combined.groupby("bond_type")["mid_yield"].mean())


curve_df = (
    quote_df.groupby(["date", "tenor"], as_index=False)["yield"]
    .mean()
)
curve_df["date"] = pd.to_datetime(curve_df["date"])
curve_df = curve_df.sort_values(["date", "tenor"])

latest_date = curve_df["date"].max()
latest_curve = curve_df[curve_df["date"] == latest_date].sort_values("tenor").copy()

bond_df.to_csv("data/bond_reference_clean.csv", index=False)
quote_df.to_csv("data/dealer_quotes_clean.csv", index=False)
trade_df.to_csv("data/global_trades_clean.csv", index=False)

print("Yield curve rows:", len(curve_df))
print("Latest curve date:", latest_date.date())
print(latest_curve.head())


import patsy
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import acf
from scipy.optimize import curve_fit
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error


def bootstrap_curve(maturities, par_yields):
    order = np.argsort(maturities)
    maturities = np.asarray(maturities)[order]
    par_yields = np.asarray(par_yields)[order]

    known_times = [0.0]
    discount_factors = [1.0]

    for maturity, rate in zip(maturities, par_yields):
        coupon_times = np.arange(0.5, maturity, 0.5)
        coupon = rate / 2
        previous = np.interp(coupon_times, known_times, discount_factors)

        if maturity < 0.5:
            final_df = 1 / (1 + rate * maturity)
        else:
            final_df = (1 - coupon * previous.sum()) / (1 + coupon)

        known_times.append(float(maturity))
        discount_factors.append(max(float(final_df), 1e-8))

    times = np.array(known_times[1:])
    dfs = np.array(discount_factors[1:])
    spot_rates = dfs ** (-1 / times) - 1
    return times, dfs, spot_rates


boot_times, dfs, spot_rates = bootstrap_curve(
    latest_curve["tenor"].values,
    latest_curve["yield"].values
)

bootstrap_df = pd.DataFrame({
    "tenor": boot_times,
    "discount_factor": dfs,
    "spot_rate": spot_rates
})
bootstrap_df.to_csv("data/bootstrapped_yield_curve.csv", index=False)
print(bootstrap_df)


def nelson_siegel(tenor, beta0, beta1, beta2, tau):
    x = np.maximum(np.asarray(tenor) / tau, 1e-8)
    part1 = (1 - np.exp(-x)) / x
    part2 = part1 - np.exp(-x)
    return beta0 + beta1 * part1 + beta2 * part2


x = latest_curve["tenor"].values
y = latest_curve["yield"].values

                                                                                   
                                                                                    
                                                            
fit_df = pd.DataFrame({"tenor": x, "y": y})
best = None
for tau in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]:
    slope = f"(1 - np.exp(-tenor/{tau})) / (tenor/{tau})"
    formula = f"y ~ I({slope}) + I({slope} - np.exp(-tenor/{tau}))"
    y_mat, X_mat = patsy.dmatrices(formula, fit_df, return_type="dataframe")
    ols = sm.OLS(y_mat, X_mat).fit()
    if best is None or ols.ssr < best[0]:
        best = (ols.ssr, tau, ols)
_, tau_best, ns_model = best
params = np.append(ns_model.params.to_numpy(), tau_best)
ns_fit = nelson_siegel(x, *params)
print("Nelson-Siegel parameters (beta0, beta1, beta2, tau):", params)

spline_data = pd.DataFrame({"tenor": x})
spline_basis = patsy.dmatrix(
    "bs(tenor, df=5, degree=3, include_intercept=False)",
    spline_data,
    return_type="dataframe"
)
spline_model = sm.OLS(y, spline_basis).fit()
spline_fit = spline_model.predict(spline_basis)
print("Spline model R-squared:", spline_model.rsquared)

                                                                              
for label, resid in [("Nelson-Siegel", y - ns_fit), ("Cubic spline", y - spline_fit)]:
    print(label, "residual Durbin-Watson:", durbin_watson(np.asarray(resid)))

ten_year = curve_df[curve_df["tenor"] == 10].sort_values("date")
time_values = np.arange(len(ten_year))
time_model = sm.OLS(
    ten_year["yield"].values,
    sm.add_constant(time_values)
).fit()

print("Durbin-Watson:", durbin_watson(time_model.resid))
print("Residual autocorrelation:", acf(
    time_model.resid, nlags=5, fft=False
))


X_train, X_test, y_train, y_test = train_test_split(
    x.reshape(-1, 1), y, test_size=0.25, random_state=42
)

for name, model in [
    ("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
    ("Lasso", make_pipeline(StandardScaler(), Lasso(alpha=0.00001, max_iter=10000)))
]:
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    print(name, "MSE:", mean_squared_error(y_test, prediction))

plt.figure(figsize=(8, 5))
plt.scatter(x, y, label="Observed par yield")
plt.plot(x, ns_fit, label="Nelson-Siegel")
plt.plot(x, spline_fit, label="Cubic spline")
plt.xlabel("Tenor (years)")
plt.ylabel("Yield")
plt.title("Latest Yield Curve Models")
plt.legend()
plt.grid()
show_plot("curve_fit")


from numba import njit, guvectorize, float64

portfolio_bonds = [
    {"name": "Bond A", "coupon": 45, "face": 1000, "yield": 0.045, "years": 3},
    {"name": "Bond B", "coupon": 55, "face": 1000, "yield": 0.050, "years": 5},
    {"name": "Bond C", "coupon": 60, "face": 1000, "yield": 0.055, "years": 7}
]

max_periods = max(bond["years"] for bond in portfolio_bonds) * 2
cash_flow_matrix = np.zeros((len(portfolio_bonds), max_periods))
time_matrix = np.zeros_like(cash_flow_matrix)

for i, bond in enumerate(portfolio_bonds):
    periods = int(bond["years"] * 2)
    cash_flow_matrix[i, :periods] = bond["coupon"] / 2
    time_matrix[i, :periods] = np.arange(1, periods + 1) / 2
    cash_flow_matrix[i, periods - 1] += bond["face"]

rates = np.array([bond["yield"] for bond in portfolio_bonds]).reshape(-1, 1)
discounts = 1 / (1 + rates / 2) ** (time_matrix * 2)
present_values = cash_flow_matrix * discounts

prices = present_values.sum(axis=1)
macaulay = (present_values * time_matrix).sum(axis=1) / prices
modified = macaulay / (1 + rates.flatten() / 2)

convexity_values = (
    cash_flow_matrix * time_matrix * (time_matrix + 0.5)
    / (1 + rates / 2) ** (time_matrix * 2 + 2)
).sum(axis=1) / prices

dv01 = modified * prices * 0.0001

risk_table = pd.DataFrame({
    "bond": [bond["name"] for bond in portfolio_bonds],
    "price": prices,
    "macaulay_duration": macaulay,
    "modified_duration": modified,
    "convexity": convexity_values,
    "DV01": dv01
})
print(risk_table)


curve_times = latest_curve["tenor"].values
curve_rates = latest_curve["yield"].values
key_tenors = [1, 2, 3, 5, 10, 20, 30]
key_results = []

def curve_price(flows, payment_times, tenors, yields):
    rates_used = np.interp(payment_times, tenors, yields)
    return np.sum(flows / (1 + rates_used) ** payment_times)

for bond in portfolio_bonds:
    payment_times = np.arange(0.5, bond["years"] + 0.001, 0.5)
    flows = np.full(len(payment_times), bond["coupon"] / 2)
    flows[-1] += bond["face"]

    base_price = curve_price(flows, payment_times, curve_times, curve_rates)
    row = {"bond": bond["name"], "base_price": base_price}

    for key in key_tenors:
        if key in curve_times:
            bumped_rates = curve_rates.copy()
            index = np.where(curve_times == key)[0][0]
            bumped_rates[index] += 0.0001
            bumped_price = curve_price(
                flows, payment_times, curve_times, bumped_rates
            )
            row[str(key) + "Y_DV01"] = base_price - bumped_price

    key_results.append(row)

key_rate_table = pd.DataFrame(key_results)
print("Key-rate DV01:")
print(key_rate_table)


array_c = np.array([[1, 2, 3], [4, 5, 6]], order="C")
array_f = np.array([[1, 2, 3], [4, 5, 6]], order="F")

print("C-order strides:", array_c.strides)
print("F-order strides:", array_f.strides)
print("Matrix multiplication:", array_c @ array_c.T)
print("NumPy square root ufunc:", np.sqrt(array_c))
print("Broadcasting result shape:", (cash_flow_matrix * rates).shape)

import timeit
from numpy.lib.stride_tricks import as_strided

big = np.random.default_rng(0).random((4000, 1000))
for label, arr in [("C-order", np.ascontiguousarray(big)), ("F-order", np.asfortranarray(big))]:
    t_rows = min(timeit.repeat(lambda: arr.sum(axis=1), number=5, repeat=5)) / 5
    t_cols = min(timeit.repeat(lambda: arr.sum(axis=0), number=5, repeat=5)) / 5
    print(f"{label}: row-sum {t_rows * 1e3:.2f} ms, column-sum {t_cols * 1e3:.2f} ms")

daily_mean = np.ascontiguousarray(curve_df.groupby("date")["yield"].mean().values, dtype=float)
if len(daily_mean) >= 5:
    stride = daily_mean.strides[0]
    rolling = as_strided(daily_mean, shape=(len(daily_mean) - 4, 5), strides=(stride, stride)).mean(axis=1)
    print("5-day rolling mean yield (strided view), first values:", rolling[:3])


@njit
def fast_price(flows, times, rate):
    total = 0.0
    for i in range(len(flows)):
        total += flows[i] / (1 + rate) ** times[i]
    return total


@guvectorize(
    [(float64[:], float64[:], float64, float64[:])],
    "(n),(n),()->()",
    nopython=True
)
def ytm_solver(flows, times, market_price, result):
    low = 0.000001
    high = 1.0

    for _ in range(100):
        middle = (low + high) / 2
        price = 0.0

        for i in range(len(flows)):
            price += flows[i] / (1 + middle) ** times[i]

        if price > market_price:
            low = middle
        else:
            high = middle

    result[0] = (low + high) / 2


sample_times = np.arange(0.5, 5.01, 0.5)
sample_flows = np.full(len(sample_times), 25.0)
sample_flows[-1] += 1000

sample_price = fast_price(sample_flows, sample_times, 0.05)
sample_ytm = ytm_solver(sample_flows, sample_times, sample_price)

print("Numba price:", sample_price)
print("Numba YTM:", sample_ytm)


import h5py

structured_curve = np.array(
    list(zip(
        curve_df["date"].astype("int64"),
        curve_df["tenor"],
        curve_df["yield"]
    )),
    dtype=[
        ("date", "i8"),
        ("tenor", "f8"),
        ("yield", "f8")
    ]
)
print(structured_curve[:5])

with h5py.File("data/fixed_income_data.h5", "w") as h5:
    curves = h5.create_group("yield_curves")
    curves.create_dataset(
        "date", data=curve_df["date"].astype("int64").values,
        compression="gzip"
    )
    curves.create_dataset(
        "tenor", data=curve_df["tenor"].values,
        compression="gzip"
    )
    curves.create_dataset(
        "yield", data=curve_df["yield"].values,
        compression="gzip"
    )

    curves.create_dataset("structured_curve", data=structured_curve, compression="gzip")

    bonds = h5.create_group("bond_reference")
    bonds.create_dataset("face_value", data=bond_df["face_value"].values)
    bonds.create_dataset("tenor", data=bond_df["tenor"].values)

    cashflows = h5.create_group("cash_flow_schedules")
    cashflows.create_dataset(
        "portfolio_cash_flows", data=cash_flow_matrix,
        compression="gzip"
    )

mapped = np.memmap(
    "data/yield_curve_memory.dat",
    dtype="float64",
    mode="w+",
    shape=(len(curve_df), 2)
)
mapped[:, 0] = curve_df["tenor"].values
mapped[:, 1] = curve_df["yield"].values
mapped.flush()

print("HDF5 and memory-mapped files saved.")


@njit
def hull_white(r0, a, sigma, theta, dt, steps, simulations):
                                                                                                     
    paths = np.zeros((simulations, steps + 1))
    paths[:, 0] = r0

    for i in range(simulations):
        for j in range(steps):
            random_value = np.random.normal()
            current_rate = paths[i, j]
            paths[i, j + 1] = (
                current_rate
                + (theta[j] - a * current_rate) * dt
                + sigma * np.sqrt(dt) * random_value
            )

    return paths


hw_a, hw_sigma, hw_dt, hw_steps = 0.1, 0.01, 1 / 12, 36
t_grid = np.arange(hw_steps) * hw_dt
ns_b0, ns_b1, ns_b2, ns_tau = params
forward = ns_b0 + ns_b1 * np.exp(-t_grid / ns_tau) + ns_b2 * (t_grid / ns_tau) * np.exp(-t_grid / ns_tau)
forward_slope = (-ns_b1 + ns_b2 * (1 - t_grid / ns_tau)) * np.exp(-t_grid / ns_tau) / ns_tau
theta_t = forward_slope + hw_a * forward + hw_sigma ** 2 / (2 * hw_a) * (1 - np.exp(-2 * hw_a * t_grid))
simulated_rates = hull_white(float(forward[0]), hw_a, hw_sigma, theta_t, hw_dt, hw_steps, 300)
print("Simulation shape:", simulated_rates.shape)

plt.figure(figsize=(8, 4))
for i in range(10):
    plt.plot(simulated_rates[i])
plt.title("Simulated Short-Rate Paths")
plt.xlabel("Month")
plt.ylabel("Interest rate")
plt.grid()
show_plot("hull_white_paths")


pivot = curve_df.pivot_table(
    index="date", columns="tenor", values="yield"
).dropna()

tenor_grid, date_grid = np.meshgrid(
    pivot.columns.values,
    np.arange(len(pivot))
)

fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(tenor_grid, date_grid, pivot.values)
ax.set_xlabel("Tenor (years)")
ax.set_ylabel("Date index")
ax.set_zlabel("Yield")
ax.set_title("Yield Curve Evolution")
show_plot("yield_curve_3d")


trade_columns = [
    "bond_id", "date", "trade_id", "quantity",
    "trade_price", "trade_yield", "trade_type",
    "market", "currency"
]
spark_trades_pd = trade_df[trade_columns].copy()

spark_bonds_pd = bond_df[
    ["bond_id", "issuer", "bond_type", "tenor",
     "coupon_rate", "face_value", "maturity_date"]
].copy()

spark_bonds_pd = spark_bonds_pd.rename(columns={
    "issuer": "ref_issuer",
    "bond_type": "ref_bond_type",
    "tenor": "ref_tenor",
    "coupon_rate": "ref_coupon_rate",
    "face_value": "ref_face_value",
    "maturity_date": "ref_maturity_date"
})

spark_trades_pd.to_csv("data/fixed_income_trades.csv", index=False)
spark_bonds_pd.to_csv("data/bond_reference.csv", index=False)


if "JAVA_HOME" not in os.environ and Path("/usr/lib/jvm/java-17-openjdk-amd64").exists():
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
HAS_JAVA = bool(os.environ.get("JAVA_HOME") or shutil.which("java"))

HAS_PYSPARK = False
if HAS_JAVA:
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql.functions import broadcast
        HAS_PYSPARK = True
    except ImportError:
        print("PySpark is not installed - install requirements.txt to run the PySpark step.")

if HAS_JAVA and HAS_PYSPARK:
    spark = (
        SparkSession.builder
        .appName("BondAnalytics")
        .master("local[*]")
        .getOrCreate()
    )

    trades_spark = spark.read.csv(
        "data/fixed_income_trades.csv",
        header=True,
        inferSchema=True
    )
    bonds_spark = spark.read.csv(
        "data/bond_reference.csv",
        header=True,
        inferSchema=True
    )

    joined = trades_spark.join(
        broadcast(bonds_spark),
        on="bond_id",
        how="inner"
    )

    joined.show(10)
    joined.groupBy("market", "currency").count().show()
    joined.groupBy("ref_bond_type").count().show()

    joined.write.mode("overwrite").parquet("data/processed_trades")
    spark.stop()
    print("PySpark processing completed.")
else:
    print("PySpark step skipped - Java 17 and PySpark are both required for Unit V.")

Path("bond_library.py").write_text("""
import numpy as np

class DayCountConventionError(Exception):
    pass

class ZeroCouponBond:
    def __init__(self, face_value, years):
        self.face_value = face_value
        self.years = years

    def price(self, rate):
        return self.face_value / (1 + rate) ** self.years

class FixedRateBond:
    def __init__(self, face_value, coupon_rate, years):
        self.face_value = face_value
        self.coupon_rate = coupon_rate
        self.years = years

    def price(self, rate):
        periods = int(self.years * 2)
        coupon = self.face_value * self.coupon_rate / 2
        times = np.arange(1, periods + 1)
        flows = np.full(periods, coupon)
        flows[-1] += self.face_value
        return sum(flows / (1 + rate / 2) ** times)
""")

Path("setup.py").write_text("""
from setuptools import setup

setup(
    name="bond-analytics-library",
    version="1.0.0",
    py_modules=["bond_library"]
)
""")

with open("bond_library.py", "a") as lib:                                                           
    lib.write("\n\n" + inspect.getsource(bootstrap_curve))
    lib.write("\n\n" + inspect.getsource(nelson_siegel))

shutil.rmtree("dist", ignore_errors=True)
wheel_cmd = [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "-w", "dist"]
if subprocess.run(wheel_cmd + ["--no-build-isolation"]).returncode != 0:
    subprocess.run(wheel_cmd, check=True)

print("Wheel files:", os.listdir("dist"))

                                                                            
wheel_file = sorted(Path("dist").glob("*.whl"))[-1]
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", tmp, str(wheel_file), "-q"], check=True)
    check = subprocess.run(
        [sys.executable, "-c", "from bond_library import bootstrap_curve, nelson_siegel; print('wheel import OK')"],
        cwd=tmp, env={**os.environ, "PYTHONPATH": tmp}, capture_output=True, text=True)
    print(check.stdout.strip() or check.stderr.strip())

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

X = curve_df[["tenor"]].values.astype("float32")
Y = curve_df[["yield"]].values.astype("float32")

dataset = TensorDataset(torch.tensor(X), torch.tensor(Y))
loader = DataLoader(dataset, batch_size=32, shuffle=True)

class YieldNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.layers(x)

model = YieldNet()
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(30):
    total_loss = 0
    for inputs, targets in loader:
        prediction = model(inputs)
        loss = loss_function(prediction, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        print("Epoch", epoch + 1, "Loss:", total_loss / len(loader))

model.eval()
with torch.no_grad():
    test_input = torch.tensor([[4.5]], dtype=torch.float32)
    print("PyTorch prediction at 4.5 years:", model(test_input).item())

torch.save(model.state_dict(), "data/yield_curve_model.pth")

try:
    import tensorflow as tf

    keras_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1)
    ])

    keras_model.compile(optimizer="adam", loss="mse")
    keras_model.fit(X, Y, epochs=10, batch_size=32, verbose=0)
    keras_model.save("data/keras_yield_model.keras")
    print("Keras model trained and saved.")
except ImportError:
    print("TensorFlow is not installed. Keras example skipped.")

                
try:
    from fastai.tabular.all import (
        TabularDataLoaders, RegressionBlock,
        tabular_learner, MSELossFlat
    )

    fastai_data = curve_df[["tenor", "yield"]].copy()
    dls = TabularDataLoaders.from_df(
        fastai_data,
        y_names="yield",
        cont_names=["tenor"],
        y_block=RegressionBlock(),
        valid_pct=0.2,
        bs=32
    )

    learner = tabular_learner(
        dls, layers=[16, 8], loss_func=MSELossFlat()
    )
    learner.fit_one_cycle(3, 1e-2)
    print("FastAI model trained.")
except ImportError:
    print("FastAI is not installed. FastAI example skipped.")

print("complete.")
print("Yield curve rows:", len(curve_df))
print("Bond reference rows:", len(bond_df))
print("Dealer quote rows:", len(quote_df))
print("Illustrative trade rows:", len(trade_df))
print("Generated files:", os.listdir("data"))