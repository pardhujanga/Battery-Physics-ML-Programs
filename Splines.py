# %% Required Modules
from scipy.interpolate import UnivariateSpline
import matplotlib.pyplot as plt
import numpy as np
import pickle


# %% Loading the data file
with open(r"C:\Users\pardh\Documents\Python Codes\TaiSan\all_batches.pkl", 'rb') as fp:
    allbat = pickle.load(fp)

# %% This gives us the discharge capacity in the 10th cycle and 100th cycle
Q_10 = allbat['b1c41']['cycles']['10']['Qd']
Q_100 = allbat['b1c41']['cycles']['400']['Qd']
        
# This gives us the voltage in the 10th and 100th cycle
V_10 = allbat['b1c41']['cycles']['10']['V']
V_100 = allbat['b1c41']['cycles']['400']['V']

# to find the last value higher than 3.5 and remove them
# Also to remove any from below 2.01 (to account for the noise at the end)
for i in range(len(V_10)-1, -1, -1):  # Start from end
    if V_10[i] > 3.5:
        upper_10 = i
        break

for i in range(len(V_100)-1, -1, -1):  # Start from end
    if V_100[i] > 3.5:
        upper_100 = i
        break

for i in range(int(np.floor(len(V_10)/2)),len(V_10)):  # Start from end
    if V_10[i] < 2.01:
        lower_10 = i
        break

for i in range(int(np.floor(len(V_10)/2)),len(V_100)):  # Start from end
    if V_100[i] < 2.01:
        lower_100 = i
        break


cV_10 = V_10[upper_10+1:lower_10]
cV_100 = V_100[upper_100+1:lower_100]
cQ_10 = Q_10[upper_10+1:lower_10]
cQ_100 = Q_100[upper_100+1:lower_100]

cV_10 = cV_10[::-1]
cV_10_m = np.maximum.accumulate(cV_10)
cV_100 = cV_100[::-1]
cV_100_m = np.maximum.accumulate(cV_100)
cQ_10 = cQ_10[::-1]
cQ_100 = cQ_100[::-1]


# Create spline fit: capacity as a function of voltage

# Evaluate at 1000 voltage points between 3.5 and 2.0 V
V_common = np.linspace(2.0, 3.5, 1000)

spline = UnivariateSpline(cV_10_m, cQ_10, s=0.001)
sQ_10 = spline(V_common) 

spline = UnivariateSpline(cV_100_m, cQ_100, s=0.001)
sQ_100 = spline(V_common) 

# getting to the variance
delQ = sQ_100 - sQ_10
avg_delQ = np.sum(delQ)/len(delQ)

Variance = np.log10(np.abs(np.sum(np.square(delQ - avg_delQ))/(len(delQ)-1)))
print(Variance)


# %% Plot to check
plt.plot(sQ_100, V_common, label="Spline Fit", linestyle='--')
plt.plot(sQ_10, V_common, label="Spline Fit", linestyle='--')
plt.xlabel("Voltage (V)")
plt.ylabel("Capacity (Ah)")
plt.legend()
plt.show()

# %%
plt.plot(delQ, V_common, label="Spline Fit", linestyle='--')
plt.xlabel("Voltage (V)")
plt.ylabel("Capacity (Ah)")
plt.legend()
plt.show()

# %%
plt.plot(allbat['b1c41']['summary']['cycle'], allbat['b1c41']['summary']['QD'])

# %%
