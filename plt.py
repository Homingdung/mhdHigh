import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("output/data.csv")

plt.plot(df["t"], df["helicity_c"], label="Cross Helicity")
plt.plot(df["t"], df["energy"], label="Energy")
plt.plot(df["t"], df["helicity_m"], label="magnetic Helicity")

plt.xlabel("Time")
plt.ylabel("Value")
plt.title("Helicity and Energy vs Time")
plt.legend()
#plt.grid(True)

plt.savefig("output/sp.png", dpi=300)
plt.show()

