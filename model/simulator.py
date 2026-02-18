import numpy as np
import pandas as pd
import json
import os
import time

from scipy.stats import lognorm
from numba import njit, prange
from numba import set_num_threads

import comp_kernel
import loadrate

# set the number of cores for parallel computing
set_num_threads(4)

def prep(folder):
    # read the parameter files
    parameters = json.load(open(folder + 'parameters.json'))
    param_r, param_e = parameters['region'], parameters['elastic']

    dx, dy, nx, my = param_r['dx'], param_r['dy'], param_r['nx'], param_r['my']
    xper, yper, sourcenum = param_r['xper'], param_r['yper'], param_r['sourcenum']
    W, hh, mu_d, mudomu = param_r['W'], param_r['hh'], param_r['mu_d'], param_r['mudomu']
    if W != 0:
        G, D = mu_d/mudomu, 1-mudomu
    else:
        G, D = mu_d, 0

    Kjk = comp_kernel.compute(W, hh, G, D, xper, yper, nx, my, dx, dy, sourcenum)

    # calculate the loading rate
    Vpl = param_e['V_pl']
    loading = 'bs+'
    taudot = loadrate.loadrate(Vpl, loading, hh, W, mu_d, G, my, nx, Kjk)

    # peak strength 
    tau_p0 = param_e['tau_p0']
    tau_p = np.ones((my, nx)) * tau_p0

    # initialize stress
    mu_dist = np.log(tau_p0)
    np.random.seed(1)
    sigma_dist = param_e['sigma_dist']
    tau = 0.25 * lognorm(s=sigma_dist, scale=np.exp(mu_dist)).rvs((my, nx))

    # update and save the parameters
    param_e['Kii'] = Kjk[0, 0]
    param_r['G'], param_r['D'], param_r['Axy'] = G, D, dx * dy
    parameters['elastic'], parameters['region'] = param_e, param_r
    with open(folder + 'parameters.json', 'w') as json_file:
        json.dump(parameters, json_file, indent=4)

    return Kjk, taudot, tau_p, tau

@njit(parallel=True)
def update_step(tau, tau_s, taudot, indx, slip, Vslip, K_sym_flat, my, nx):
    min_val = 1e300
    jj = 0
    kk = 0

    min_vals = np.zeros(my)
    idxs = np.zeros((my, 2), dtype=np.int64)

    for j in prange(my):

        local_min = 1e300
        local_j, local_k = 0, 0
        for k in range(nx):
            denom = taudot[j, k]
            if denom == 0.0:
                continue
            val = (tau_s[j, k] - tau[j, k]) / denom
            if val < local_min:
                local_min = val
                local_j, local_k = j, k
        
        min_vals[j] = local_min
        idxs[j, 0], idxs[j, 1] = local_j, local_k

    min_val = 1e300
    for j in range(my):
        if min_vals[j] < min_val:
            min_val = min_vals[j]
            jj, kk = idxs[j, 0], idxs[j, 1]

    dtnext = min_val

    slip += Vslip * indx * dtnext
    tau += dtnext * taudot

    offset_y = my - jj - 1
    offset_x = nx - kk - 1
    if indx[jj, kk] == 0:
        indx[jj, kk] = 1
        for j in prange(my):
            for k in range(nx):
                idx = (offset_y + j) * (2*nx - 1) + offset_x + k
                taudot[j, k] += Vslip * K_sym_flat[idx]
    else:        
        indx[jj, kk] = 0
        for j in prange(my):
            for k in range(nx):
                idx = (offset_y + j) * (2*nx - 1) + offset_x + k
                taudot[j, k] -= Vslip * K_sym_flat[idx]

    return dtnext, jj, kk, tau, taudot, indx, slip

if __name__ == "__main__":

    istep_record = 200000

    folder = '../results/demo/'
    if not os.path.exists(folder + 'events/'):
        os.makedirs(folder + 'events/')
    
    # prepare the kernel function and stress
    start = time.time()
    Kjk, taudot, tau_p, tau = prep(folder)
    K_vert = np.concatenate((Kjk[::-1, :], Kjk[1:, :]), axis=0)
    K_sym = np.concatenate((K_vert[:, ::-1], K_vert[:, 1:]), axis=1)
    K_sym_flat = K_sym.ravel(order='C')
    end = time.time()
    print(f"time for preparation:{end-start :.4f} seconds")

    parameters = json.load(open(folder + 'parameters.json'))
    param_r = parameters['region']
    param_e = parameters['elastic']

    eps_D, Vslip = param_e['eps_D'], param_e['Vslip']
    dx, dy, my, nx = param_r['dx'], param_r['dy'], param_r['my'], param_r['nx']
    Axy = dx * dy

    tau_d = (1 - eps_D) * tau_p
    tau_s = tau_p

    indx = np.zeros((my, nx), dtype=np.int64)
    event_index = np.zeros((my, nx), dtype=np.int64)

    # initiation inside the simulation
    tim = 0.0
    slip_number = 0
    istep = 0
    iev = -1
    potrate = 0.0
    total_potency = 0.0
    max_x = 0

    # initiation about plotting the slip profile
    slip = np.zeros((my, nx))

    # final output files
    # events: 0: start step, 1: total potency, 2: duration, 3: area, 4: max x
    # outfile: 0: time, 1: potency rate, 2: jj, 3:kk
    events_np = np.zeros((500000, 5))
    outfile_np = np.zeros((istep_record, 4))

    # time to record the beginning time
    flag_end_event = False
    start_time_of_pre_event = 0.0

    start = time.time()
    while istep < istep_record:

        if slip_number == 0:
            iev += 1
            events_np[iev, 0] = istep
            if iev > 0:
                events_np[iev - 1, 1] = total_potency
                events_np[iev - 1, 2] = tim - start_time_of_pre_event
                events_np[iev - 1, 3] = np.sum(event_index)
                events_np[iev - 1, 4] = max_x

            tau_s = tau_p.copy()
            total_potency = 0.0
            max_x = 0
            event_index.fill(0)
            flag_end_event = True
        else:
            flag_end_event = False

        dtnext, jj, kk, tau, taudot, indx, slip = update_step(tau, tau_s, taudot, indx, slip, Vslip, K_sym_flat, my, nx)
        
        tim += dtnext
        total_potency += potrate * dtnext

        outfile_np[istep, 0] = tim
        outfile_np[istep, 1] = potrate
        outfile_np[istep, 2] = jj
        outfile_np[istep, 3] = kk

        if indx[jj, kk] == 1:
            tau_s[jj, kk] = 0.0
            slip_number += 1
            potrate += Vslip * Axy
            event_index[jj, kk] = 1
            if kk > max_x:
                max_x = kk
        else:
            tau_s[jj, kk] = tau_d[jj, kk]
            slip_number -= 1
            potrate -= Vslip * Axy

        if flag_end_event:
            start_time_of_pre_event = tim
        
        istep += 1
    
    end = time.time()
    print(f"time for the loop:{end-start :.4f} seconds")

    events = pd.DataFrame(events_np[:iev+1, :], columns=['start_step', 'Potency', 'Duration', 'Area', 'max_x'])
    out_file = pd.DataFrame(outfile_np, columns=['time', 'potency_rate', 'jj', 'kk'])

    events['steps'] = events['start_step'].shift(-1) - events['start_step']
    events = events[:-1]
    events.reset_index(inplace=True)

    events.to_csv(folder + 'events.csv', index=False)
    out_file.to_csv(folder + 'out_file.csv', index=False)

