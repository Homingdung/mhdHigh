import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("output/data.csv")

variables = ['energy', 'helicity_c', 'helicity_m']
diff = data.copy()
for v in variables:
    diff[v] = data[v] - data[v].iloc[0]

plt.figure(figsize=(10,6))
for v in variables:
    plt.plot(data['t'], diff[v], label=v)

plt.xlabel('t')
plt.ylabel('Δ Value (relative to first step)')
plt.title('Evolution of variables relative to initial step')
plt.legend()
plt.tight_layout()
plt.savefig("output/figure.png", dpi=300)
plt.show()
