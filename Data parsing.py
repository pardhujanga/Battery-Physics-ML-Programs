# %% Required Modules
import h5py
import scipy.io
import matplotlib.pyplot as plt
import numpy as np
import pickle

# %% Loading the file
# the 'r' before the file path is to ensure the string is read as a raw string.
matFilename = r"C:\Users\pardh\Dropbox\My PC (LAPTOP-I599KVKH)\Downloads\2018-04-12_batchdata_updated_struct_errorcorrect.mat"
f = h5py.File(matFilename)

# %% Listing the keys of the file
list(f.keys())

# %% defining the useful data from the raw file seperately
batch = f['batch']
list(batch.keys())

# %% Repackaging the data into new 
num_cells = batch['summary'].shape[0]  
bat_dict = {}
for i in range(num_cells): # to reorganise the raw summary data into a dictionary
    cl = f[batch['cycle_life'][i,0]][()]
    policy = f[batch['policy_readable'][i,0]][()].tobytes()[::2].decode()
    summary_IR = np.hstack(f[batch['summary'][i,0]]['IR'][0,:].tolist())
    summary_QC = np.hstack(f[batch['summary'][i,0]]['QCharge'][0,:].tolist())
    summary_QD = np.hstack(f[batch['summary'][i,0]]['QDischarge'][0,:].tolist())
    summary_TA = np.hstack(f[batch['summary'][i,0]]['Tavg'][0,:].tolist())
    summary_TM = np.hstack(f[batch['summary'][i,0]]['Tmin'][0,:].tolist())
    summary_TX = np.hstack(f[batch['summary'][i,0]]['Tmax'][0,:].tolist())
    summary_CT = np.hstack(f[batch['summary'][i,0]]['chargetime'][0,:].tolist())
    summary_CY = np.hstack(f[batch['summary'][i,0]]['cycle'][0,:].tolist())
    summary = {'IR': summary_IR, 'QC': summary_QC, 'QD': summary_QD, 'Tavg':
                summary_TA, 'Tmin': summary_TM, 'Tmax': summary_TX, 'chargetime': summary_CT,
                'cycle': summary_CY}
    cycles = f[batch['cycles'][i,0]]
    cycle_dict = {} 
    for j in range(cycles['I'].shape[0]): # to summarize the cycle data into a dictionary
        I = np.hstack((f[cycles['I'][j,0]][()]))
        Qc = np.hstack((f[cycles['Qc'][j,0]][()]))
        Qd = np.hstack((f[cycles['Qd'][j,0]][()]))
        Qdlin = np.hstack((f[cycles['Qdlin'][j,0]][()]))
        T = np.hstack((f[cycles['T'][j,0]][()]))
        Tdlin = np.hstack((f[cycles['Tdlin'][j,0]][()]))
        V = np.hstack((f[cycles['V'][j,0]][()]))
        dQdV = np.hstack((f[cycles['discharge_dQdV'][j,0]][()]))
        t = np.hstack((f[cycles['t'][j,0]][()]))
        cd = {'I': I, 'Qc': Qc, 'Qd': Qd, 'Qdlin': Qdlin, 'T': T, 'Tdlin': Tdlin, 'V':V, 'dQdV': dQdV, 't':t}
        cycle_dict[str(j)] = cd

        
    cell_dict = {'cycle_life': cl, 'charge_policy':policy, 'summary': summary, 'cycles': cycle_dict} #defines the cell dict to contain all the relevant data of battery
    key = 'b3c' + str(i) #defining the name of the battery
    bat_dict[key]=   cell_dict # adds the battery data to the batch dictionary

# %% To show the keys of the dictionary. These refer to the batch and the battery number.
# The values of each key are further keys, as listed in cell_dict. Within them, summary 
# and cycles have further keys within them. This nested dictionary terminates at this level for summary,
# but goes on for one more level for cycles (refering to cycle number and the relevant quantity)
bat_dict.keys()

# %% This is just to demonstrate how to access each quantity in the nested dictionary
plt.plot(bat_dict['b3c43']['summary']['cycle'], bat_dict['b3c43']['summary']['QD'])

# %% Another example to check if the code for cycles worked
plt.plot(bat_dict['b3c43']['cycles']['10']['Qc'], bat_dict['b3c43']['cycles']['10']['V'])

# %% This creates a file to store the newly reorganised data using the 'pickle' module
with open('batch3.pkl','wb') as fp:
        pickle.dump(bat_dict,fp)


