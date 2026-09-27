# %% Required Modules
from scipy.interpolate import UnivariateSpline
#import matplotlib.pyplot as plt
import numpy as np
import pickle
from scipy import stats
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, RepeatedKFold
from sklearn.metrics import make_scorer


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

# %%
list(allbat['b1c40']['cycles']['100'].keys())
# %%
list(allbat['b1c40']['summary'].keys())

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
#def Skew(delQ):
    avg_delQ = np.sum(delQ)/len(delQ)

    deviationQ = delQ - avg_delQ
    X = np.sqrt(np.sum(np.square(deviationQ)))
    X_3 = X*X*X

    skewness = np.log10(np.abs(np.sum(deviationQ*deviationQ*deviationQ)/(X_3))/len(deviationQ))

    return skewness

# %% Defining the kertosis of delta Q
#def Kert(delQ):
    avg_delQ = np.sum(delQ)/len(delQ)

    DQ = delQ - avg_delQ # deviation of each entry from the observed average

    kertosis = np.log10(len(delQ)*np.abs(np.sum(DQ*DQ*DQ*DQ)/np.square(np.sum(DQ*DQ))))

    return kertosis

# %% defining the slope and intercept of the linear fit between cycle 2 and cycle 100 of the capacity fade curves
def linfit(battery):
    x = battery['summary']['QD'][2:100]
    y = battery['summary']['cycle'][2:100]
    slope, intercept, r, p, std_err = stats.linregress(x, y)

    return [slope,intercept]

# %% defining the intergal of temperature with time
def temp(battery):
    ttemp = 0
    for i in np.arange(2,100):
        x = allbat[battery]['cycles'][str(i)]['T']
        y = allbat[battery]['cycles'][str(i)]['t']
        for j in np.arange(len(x)-1):
            ttemp += (x[j] + x[j+1])*(y[j+1] - y[j])/2

    return ttemp

# %% Defining input feature matrix as X and the output cycle lifes as Y
# commented out things are only for the discharge model
Variance = [] 
#Skewness = [] 
MinimumQ = []
#Kertosis = []
dC_2 = []
#diff_dC_2 = []
Slope = []
Intercept = []
Chargetime = []
Temp = []
MinIR = []
delIR = []
X = []
Y = [] # Output vector which is the cycle life
for battery in batteries:
    Variance.append(Var(deltaQ(battery)))
    #Skewness.append(Skew(deltaQ(battery)))
    MinimumQ.append(MinQ(deltaQ(battery)))
    #Kertosis.append(Kert(deltaQ(battery)))
    dC_2.append(allbat[battery]['summary']['QD'][1]) # the discharge capacity for the second cycle
    #diff_dC_2.append(np.max(allbat[battery]['summary']['QD'])-allbat[battery]['summary']['QD'][1])
    Slope.append(linfit(allbat[battery])[0])
    Intercept.append(linfit(allbat[battery])[1])
    Chargetime.append(np.mean(allbat[battery]['summary']['chargetime'][2:6])) # avg of chargetime between the 1st 5 cycles
    Temp.append(temp(battery)) # integral of temp from cycle 2 to 100
    MinIR.append(np.min(allbat[battery]['summary']['IR'][2:100])) # minimum internal resistance between cycle 2 and 100
    delIR.append(allbat[battery]['summary']['IR'][100] - allbat[battery]['summary']['IR'][2]) # diff between internal resistance of cycle 100 and cycle 2
    Y.append(allbat[battery]['cycle_life'])

#X = [Variance, Skewness, MinimumQ, Kertosis, dC_2, diff_dC_2] # feature matrix for discharge model
X = [Variance, MinimumQ, dC_2, Slope, Intercept, Chargetime, Temp, MinIR, delIR]


# %%
print(np.array(delIR[1]).dtype)

# %% checking for NaNs to ensure the machine learning can be run
print(np.shape(X))

nan_indices = np.argwhere(np.isnan(X))

print("Indices of NaNs:", nan_indices)

# %% makes the lists into arrays and removes the right entries
for i in range(9): # need to give the right number for the apporpriate model
    X[i].pop(76)
    X[i].pop(36)

Y.pop(76)
Y.pop(36)

npX = np.array(X)
npY = np.array(Y)


# %% sanity check
nan_indices = np.argwhere(np.isnan(X))

print("Indices of NaNs:", nan_indices)


# %% selecting training data and testing data
train_X = npX[:,train_ind] # the form [:,train_index] is needed for the multi dimensional arrays
train_Y = npY[train_ind]
train_Y = np.array(train_Y).ravel() # to get the right dimensions for Y. train_Y by itself is not a (1,) array
ltrY = np.log(train_Y)

test_X = npX[:,test_ind]
test_Y = npY[test_ind]
test_Y = np.array(test_Y).ravel()
ltY = np.log(test_Y)

stest_X = npX[:,secondary_test_ind]
stest_Y = npY[secondary_test_ind]
stest_Y = np.array(stest_Y).ravel()
lstY = np.log(stest_Y)


# %% sanity check
print(train_Y)

# %% Model selection and model training

def mape(y_true, y_pred, eps=0.0):
    # Match the paper: set eps = 0.0 if they did *no* guard, or a small value if they did.
    denom = np.abs(y_true) + eps
    return np.mean(np.abs((y_true - y_pred) / denom))

mape_scorer = make_scorer(mape, greater_is_better=False)  # negative because GridSearch maximises

pipe = Pipeline([
    ('scaler', StandardScaler(with_mean=True, with_std=True)),
    ('model', ElasticNet(max_iter=100_000, tol=1e-5, fit_intercept=True))
])

# Map paper’s λ (strength) grid → 'model__alpha'; paper’s α (mix) → 'model__l1_ratio'
param_grid = {
    'model__alpha': np.logspace(-3, -1, 100),     # adjust to paper’s λ range
    'model__l1_ratio': np.linspace(0.0, 1.0, 100)
}

cv = RepeatedKFold(n_splits=4, n_repeats=50, random_state=42)  # match their Monte Carlo count

gs = GridSearchCV(
    pipe,
    param_grid = param_grid,
    scoring = mape_scorer,  # crucial: tune on MAPE if that’s what they did
    cv=cv,
    n_jobs=-1,
    refit=True,
    verbose=0
)

reX = np.transpose(train_X)
retX = np.transpose(test_X)
restX = np.transpose(stest_X)

gs.fit(reX, ltrY)
best = gs.best_estimator_
lyhat_train = best.predict(reX)
lyhat_test = best.predict(retX)
lyhat_sec  = best.predict(restX)

yhat_train = np.exp(lyhat_train)
yhat_test = np.exp(lyhat_test)
yhat_sec = np.exp(lyhat_sec)


def rmse(y, yhat): return np.sqrt(np.mean((y - yhat)**2))

print("Chosen alpha :", best.named_steps['model'].alpha)
print("Chosen l1_ratio :", best.named_steps['model'].l1_ratio)
print("Train  RMSE:", rmse(train_Y, yhat_train), "MAPE:", mape(train_Y, yhat_train))
print("Test   RMSE:", rmse(test_Y,  yhat_test),  "MAPE:", mape(test_Y,  yhat_test))
print("Sec    RMSE:", rmse(stest_Y,   yhat_sec),   "MAPE:", mape(stest_Y,   yhat_sec))

# %%
# %%
import matplotlib.pyplot as plt
plt.scatter(yhat_sec,stest_Y)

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

# %%
