import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("output.csv")
section = df.iloc[:500]

plt.figure(figsize=(10, 4))
plt.plot(section["time_s"], section["amplitude"])
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("First 500 samples of sine_440.wav signal")
plt.tight_layout()
plt.show()
