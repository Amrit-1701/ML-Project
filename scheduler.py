import psutil
import joblib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os


def get_cpu_temperature():
    path = "/sys/class/thermal/thermal_zone0/temp"

    if os.path.exists(path):
        with open(path, "r") as f:
            return round(int(f.read()) / 1000, 2)

    return 0

# Load Trained Model

model = joblib.load("model.pkl")

# Graph Variables

time_data = []

cpu_data = []

ram_data = []

temp_data = []

freq_data = []

fig, ax = plt.subplots(figsize=(10,6))

counter = 0


# Real-Time Update Function

def update(frame):

    global counter

    cpu = psutil.cpu_percent(interval=1)

    ram = psutil.virtual_memory().percent

    temp = get_cpu_temperature()

    prediction = model.predict([[cpu,ram,temp]])[0]

    if prediction == "Low":

        frequency = 1.2

    elif prediction == "Medium":

        frequency = 2.0

    else:

        frequency = 3.0

    counter += 1

    time_data.append(counter)

    cpu_data.append(cpu)

    ram_data.append(ram)

    temp_data.append(temp)

    freq_data.append(frequency)

    print("="*50)

    print("CPU Usage       :",cpu,"%")

    print("RAM Usage       :",ram,"%")

    print("CPU Temperature :",temp,"°C")

    print("Predicted Load  :",prediction)

    print("Recommended Frequency :",frequency,"GHz")

    ax.clear()

    ax.plot(
        time_data,
        cpu_data,
        label="CPU Usage (%)",
        marker="o"
    )

    ax.plot(
        time_data,
        ram_data,
        label="RAM Usage (%)",
        marker="s"
    )

    ax.plot(
        time_data,
        temp_data,
        label="CPU Temp (°C)",
        marker="^"
    )

    ax.plot(
        time_data,
        freq_data,
        label="Recommended Frequency (GHz)",
        marker="d"
    )

    ax.set_title("ML Based CPU Frequency Scheduler")

    ax.set_xlabel("Time")

    ax.set_ylabel("Values")

    ax.legend()

    ax.grid(True)


# Start Animation

for i in range(20):
    update(i)

plt.tight_layout()
plt.savefig("cpu_graph.png")

print("Graph saved as cpu_graph.png")