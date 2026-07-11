import pandas as pd
import psutil
import time

# Read CPU Temperature


def get_cpu_temperature():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            temp = int(f.read()) / 1000
            return round(temp, 2)
    except:
        return '0'


# Decide Workload Label


def workload_label(cpu):

    if cpu < 35:
        return "Low"

    elif cpu < 70:
        return "Medium"

    else:
        return "High"


# Collect Data

records = []

print("=" * 30)
print("Collecting CPU Data")
print("=" * 30)

samples = 50

for i in range(samples):

    cpu = psutil.cpu_percent(interval=1)

    ram = psutil.virtual_memory().percent

    temp = get_cpu_temperature()

    label = workload_label(cpu)

    print(
        f"{i+1:03d}",
        "CPU:",
        cpu,
        "%",
        "RAM:",
        ram,
        "%",
        "TEMP:",
        temp,
        "°C",
        "LABEL:",
        label
    )

    records.append([
        cpu,
        ram,
        temp,
        label
    ])


df = pd.DataFrame(
    records,
    columns=[
        "cpu_usage",
        "ram_usage",
        "cpu_temp",
        "workload"
    ]
)

df.to_csv("dataset.csv", index=False)

print("\nDataset Saved Successfully")
print(df.head())