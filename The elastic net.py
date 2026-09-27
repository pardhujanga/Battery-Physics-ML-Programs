# %% Required Modules
from scipy.interpolate import UnivariateSpline
import matplotlib.pyplot as plt
import numpy as np
import pickle
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_regression
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# %% Loading the data file
with open(r"C:\Users\pardh\Documents\Python Codes\TaiSan\all_batches.pkl", 'rb') as fp:
    allbat = pickle.load(fp)

# %% Cross check these
test_ind = np.hstack((np.arange(0,82,2),81))
train_ind = np.arange(1,81,2)
secondary_test_ind = np.arange(82,122)

batteries = list(allbat.keys()) # As these refer to the battery ID we gave them

# %%
list(allbat['b1c40'].keys())

# %% Function to produce the deltaQ of the data using splines
def deltaQ(battery):
    # This gives us the discharge capacity in the 10th cycle and 100th cycle
    Q_10 = allbat[battery]['cycles']['10']['Qd']
    Q_100 = allbat[battery]['cycles']['100']['Qd']
        
    # This gives us the voltage in the 10th and 100th cycle
    V_10 = allbat[battery]['cycles']['10']['V']
    V_100 = allbat[battery]['cycles']['100']['V']

    # To find the last value higher than 3.5 and remove them
    # Also to remove any from below 2.01 (to account for the noise at the end)
    for i in range(len(V_10)-1, -1, -1):  # Start from end
        if V_10[i] > 3.5:
            upper_10 = i
            break

    for i in range(len(V_100)-1, -1, -1):  # Start from end
        if V_100[i] > 3.5:
            upper_100 = i
            break

    for i in range(int(np.floor(len(V_10)/2)),len(V_10)):  # Start from middle
        if V_10[i] < 2.01:
            lower_10 = i
            break

    for i in range(int(np.floor(len(V_100)/2)),len(V_100)):  # Start from middle
        if V_100[i] < 2.01:
            lower_100 = i
            break

    cV_10 = V_10[upper_10 +1 : lower_10]
    cV_100 = V_100[upper_100 +1 : lower_100]
    cQ_10 = Q_10[upper_10 +1 : lower_10]
    cQ_100 = Q_100[upper_100 +1 : lower_100]

    cV_10 = cV_10[::-1]
    cV_10_m = np.maximum.accumulate(cV_10)
    cV_100 = cV_100[::-1]
    cV_100_m = np.maximum.accumulate(cV_100)
    cQ_10 = cQ_10[::-1]
    cQ_100 = cQ_100[::-1]


    #Create spline fit: capacity as a function of voltage

    # Evaluate at 1000 voltage points between 3.5 and 2.0 V
    V_common = np.linspace(2.0, 3.5, 1000)

    spline = UnivariateSpline(cV_10_m, cQ_10, s=0.0004)
    sQ_10 = spline(V_common) 

    spline = UnivariateSpline(cV_100_m, cQ_100, s=0.0004)
    sQ_100 = spline(V_common) 

    # Getting to the delQ(V) between the the 10th and the 100th cycle
    delQ = sQ_100 - sQ_10
    return delQ


# %% Defining the variance of deltaQ
def Var(delQ):
    avg_delQ = np.sum(delQ)/len(delQ)

    Variance = np.log10(np.abs(np.sum(np.square(delQ - avg_delQ))/(len(delQ)-1)))

    return Variance

# %% Defining the minimum of deltaQ
def MinQ(delQ):
    return np.log10(np.abs(np.min(delQ))) # need the absolute to make it positive

# %% Defining the skewness of deltaQ
def Skew(delQ):
    avg_delQ = np.sum(delQ)/len(delQ)

    deviationQ = delQ - avg_delQ
    X = np.sqrt(np.sum(np.square(deviationQ)))
    X_3 = X*X*X

    skewness = np.log10(np.abs(np.sum(deviationQ*deviationQ*deviationQ)/(X_3))/len(deviationQ))

    return skewness

# %% Defining the kertosis of delta Q
def Kert(delQ):
    avg_delQ = np.sum(delQ)/len(delQ)

    DQ = delQ - avg_delQ # deviation of each entry from the observed average

    kertosis = np.log10(len(delQ)*np.abs(np.sum(DQ*DQ*DQ*DQ)/np.square(np.sum(DQ*DQ))))

    return kertosis


# %% Defining input feature matrix as X and the output cycle lifes as Y
Variance = []
Skewness = []
MinimumQ = []
Kertosis = []
dC_2 = []
diff_dC_2 = []
X = []
Y = [] # Output vector which is the cycle life
for battery in batteries:
    Variance.append(Var(deltaQ(battery)))
    Skewness.append(Skew(deltaQ(battery)))
    MinimumQ.append(MinQ(deltaQ(battery)))
    Kertosis.append(Kert(deltaQ(battery)))
    dC_2.append(allbat[battery]['summary']['QD'][1]) # the discharge capacity for the second cycle
    diff_dC_2.append(np.max(allbat[battery]['summary']['QD'])-allbat[battery]['summary']['QD'][1])
    Y.append(allbat[battery]['cycle_life'])

X = [Variance, Skewness, MinimumQ, Kertosis, dC_2, diff_dC_2] # feature matrix

# %%
print(np.shape(X))

nan_indices = np.argwhere(np.isnan(X))

print("Indices of NaNs:", nan_indices)

# %% makes the lists into arrays and removes the right entries
for i in range(6):
    X[i].pop(76)
    X[i].pop(36)

Y.pop(76)
Y.pop(36)

npX = np.array(X)
npY = np.array(Y)


# %% sanity check
nan_indices = np.argwhere(np.isnan(npX))

print("Indices of NaNs:", nan_indices)


# %% selecting training data and testing data
train_X = npX[:,train_ind] # the form [:,train_index] is needed for the multi dimensional arrays
train_Y = npY[train_ind]
train_Y = np.array(train_Y).ravel() # to get the right dimensions for Y. train_Y by itself is not a (1,) array

test_X = npX[:,test_ind]
test_Y = npY[test_ind]
test_Y = np.array(test_Y).ravel()

stest_X = npX[:,secondary_test_ind]
stest_Y = npY[secondary_test_ind]
stest_Y = np.array(stest_Y).ravel()


# %% sanity check
print(train_Y)

# %% reX = train_X.reshape(-1,1) necessary when the X is a 1D matrix(vector)
reX = np.transpose(train_X)
model_cv = ElasticNetCV(l1_ratio=[0.22,0.44,0.65,0.87,0.95], alphas=[0.08,0.09,0.1,0.11,0.12], cv=5) # can change the ratios to check diff regimes
model_cv.fit(reX, train_Y)

print(f"Best alpha: {model_cv.alpha_}")
print(f"Best l1_ratio: {model_cv.l1_ratio_}")


# %% making the model
# Initiate ElasticNet
model = ElasticNet(alpha=0.1, l1_ratio=0.87)  # alpha = λ, l1_ratio = λ₁ / (λ₁ + λ₂)

# Fit model
model.fit(reX, train_Y)

#retX = test_X.reshape(-1,1) when X is 1D
retX = np.transpose(test_X)
restX = np.transpose(stest_X)

# Predict
ver_Y = model.predict(reX) # to check how well the training was done
pred_Y = model.predict(retX) # primary test
spred_Y = model.predict(restX) # secondary test

# %%
model.n_iter_


# %%
plt.scatter(pred_Y,test_Y)

# Diagonal line (y = x)
min_val = 0
max_val = 2500
plt.plot([0, max_val], [0, max_val], 'r--', label='Ideal (y = x)')

# Axes and labels
plt.xlabel('Predicted Values')
plt.ylabel('True Values')
plt.title('Prediction vs True Values for Battery Cycle life')
plt.grid(True)
plt.legend()

# Force identical axes limits and ticks for perfect alignment
plt.xlim(min_val, max_val)
plt.ylim(min_val, max_val)
plt.gca().set_aspect('equal', adjustable='box')

# Force same number of ticks on both axes
ticks = np.linspace(min_val, max_val, 6)  # 6 evenly spaced ticks
plt.xticks(ticks)
plt.yticks(ticks)

plt.tight_layout()
plt.show()

plt.show()


# %% Error percentage and root mean square error
mape = np.mean(np.abs((test_Y - pred_Y) / test_Y)) * 100
rmse = np.sqrt(np.mean(np.square(test_Y - pred_Y)))
print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
print(f"RMSE : {rmse:.2f} cycles")


# %%
plt.hist(train_Y, bins=50, alpha=0.5, label='train')
plt.hist(test_Y, bins=50, alpha=0.5, label='test')
plt.hist(stest_Y, bins=50, alpha=0.5, label='secondary test')
plt.legend()
plt.show()

# %%
print(np.mean(train_Y),np.mean(test_Y),np.mean(stest_Y))


# %%
