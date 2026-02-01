import math
import json
import pickle
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pathlib import Path
from copy import deepcopy

RUNCONFIG = {}
RESULTPATH = "results/"
DATAFRAMES_PATH = "dataframes/"
DD_PATH = "dd_results/"
PLOTS_PATH = "../all_plots/"

matplotlib.rcParams.update({
    "text.usetex": True,


    "text.latex.preamble": r"""
        \usepackage{lmodern}
        \usepackage{amsmath}
        \usepackage{amssymb}
    """,
    "font.family": "serif",
    "font.size": 10,

    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.format": "pdf",

    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "figure.autolayout": True,
})

def plot_10_runs(df):
    if RUNCONFIG['method'] == "Label_Flip":
        colors = {True: 'green', False: 'red'}
        plt.figure(figsize=(10,6))
        first_runs = df['Run'].unique()[:10]
        for run in first_runs:
            df_run = df[df['Run'] == run]
            plt.scatter(
                df_run['Accuracy'], 
                df_run['Difference'], 
                c=df_run['Ground Truth'].map(colors),
                alpha=0.7,
                edgecolor='k',
                label=f'Run {run}'
            )
        plt.xlabel("Accuracy")
        plt.ylabel("Difference")
        # threshold: 60th percentile + 0.5 * std of Difference
        first_df = df[df['Run'].isin(first_runs)]
        std_diff = df['Difference'].std()
        threshold_diff = df['Difference'].quantile(0.6) + 0.5 * std_diff
        ax = plt.gca()
        ax.axhline(threshold_diff, color='purple', linestyle='--', linewidth=1.5,
               label=f'60th pct + 0.5 std = {threshold_diff:.4f}')
        
        healthy_patch = mpatches.Patch(color='green', label='Healthy')
        infected_patch = mpatches.Patch(color='red', label='Infected')
        thr_line = Line2D([0], [0], color='purple', linestyle='--', linewidth=1.5, label='Threshold')
        
        infected_min_diff = first_df[first_df['Ground Truth'] == False]['Difference'].min()
        healthy_max_diff  = first_df[first_df['Ground Truth'] == True]['Difference'].max()

        ax = plt.gca()
        ax.axhspan(
            infected_min_diff,
            healthy_max_diff,
            color='orange',
            alpha=0.25,
        )
        overlap_patch = mpatches.Patch(color='orange', alpha=0.25, label='Overlap Region')
        handles, labels = ax.get_legend_handles_labels()
        handles.append(overlap_patch)
        labels.append('Overlap region')

        ax.legend(handles=[healthy_patch, infected_patch, thr_line, overlap_patch], loc='upper right')

    elif RUNCONFIG['method'] == "Zero_Backdoor":
        colors = {True: 'green', False: 'red'}

        plt.figure(figsize=(10,6))
        first_runs = df['Run'].unique()[:10]
        for run in first_runs:
            df_run = df[df['Run'] == run]
            plt.scatter(
                df_run['Loss'],     
                df_run['Difference'], 
                c=df_run['Ground Truth'].map(colors),
                alpha=0.7,
                edgecolor='k',
                label=f'Run {run}'
            )

        healthy_patch = mpatches.Patch(color='green', label='Healthy')
        infected_patch = mpatches.Patch(color='red', label='Infected')

        # Show only the 70% quantile on Loss axis and a std deviation band around it
        ax = plt.gca()
        first_df = df[df['Run'].isin(first_runs)]
        q70 = df['Loss'].quantile(0.7)
        std_loss = df['Loss'].std()
        thr_line = Line2D([0], [0], color='purple', linestyle='--', linewidth=1.5, label='Threshold')
        ax.axvline(x=q70-1.2*std_loss, color='purple', linestyle='--', linewidth=1.5,
               label=f'70th pct = {q70:.4f}')

        plt.xlabel("Loss")           
        plt.ylabel("Difference")

        infected_max_loss = first_df[first_df['Ground Truth'] == False]['Loss'].max()
        healthy_min_loss  = first_df[first_df['Ground Truth'] == True]['Loss'].min()

        ax = plt.gca()

        ax.axvspan(
            healthy_min_loss,
            infected_max_loss,
            color='orange',
            alpha=0.25,
            label='Overlap Region'
        )

        overlap_patch = mpatches.Patch(color='orange', alpha=0.25, label='Overlap Region')
        handles, labels = ax.get_legend_handles_labels()
        handles.append(overlap_patch)
        labels.append('Overlap region')

        ax.legend(handles=[healthy_patch, infected_patch, thr_line, overlap_patch], loc='upper right')
    else:
        print("The method is not supported for plotting.")

    plt.savefig(f"{PLOTS_PATH}10_runs_{RUNCONFIG['identifier']}_{RUNCONFIG['method']}.pdf", bbox_inches="tight")        

def one_plot_all_run(df):
    if RUNCONFIG['method'] == "Label_Flip":
        colors = {True: 'green', False: 'red'}
        plt.figure(figsize=(10,6))
        plt.scatter(df['Accuracy'], df['Difference'], c=df['Ground Truth'].map(colors),
                    alpha=0.7, edgecolor='k')
        plt.xlabel("Accuracy")
        plt.ylabel("Difference")
        # threshold: 60th percentile + 0.5 * std of Difference
        std_diff = df['Difference'].std()
        threshold_diff = df['Difference'].quantile(0.6) + 0.5 * std_diff
        ax = plt.gca()
        ax.axhline(threshold_diff, color='purple', linestyle='--', linewidth=1.5,
               label='Threshold')

        healthy_patch = mpatches.Patch(color='green', label='Healthy')
        infected_patch = mpatches.Patch(color='red', label='Infected')
        thr_line = Line2D([0], [0], color='purple', linestyle='--', linewidth=1.5, label='Threshold')
        
        infected_min_diff = df[df['Ground Truth'] == False]['Difference'].min()
        healthy_max_diff  = df[df['Ground Truth'] == True]['Difference'].max()

        ax = plt.gca()
        ax.axhspan(
            infected_min_diff,
            healthy_max_diff,
            color='orange',
            alpha=0.25,
        )
        overlap_patch = mpatches.Patch(color='orange', alpha=0.25, label='Overlap Region')
        handles, labels = ax.get_legend_handles_labels()
        handles.append(overlap_patch)
        labels.append('Overlap region')

        ax.legend(handles=[healthy_patch, infected_patch, thr_line, overlap_patch], loc='upper right')

    elif RUNCONFIG['method'] == "Zero_Backdoor":
        colors = {True: 'green', False: 'red'}

        plt.figure(figsize=(10,6))

        for run in df['Run'].unique():
            df_run = df[df['Run'] == run]
            plt.scatter(
                df_run['Loss'],     
                df_run['Difference'], 
                c=df_run['Ground Truth'].map(colors),
                alpha=0.7,
                edgecolor='k',
                label=f'Run {run}'
            )

        healthy_patch = mpatches.Patch(color='green', label='Healthy')
        infected_patch = mpatches.Patch(color='red', label='Infected')

        # Show only the 70% quantile on Loss axis and a std deviation band around it
        ax = plt.gca()
        q70 = df['Loss'].quantile(0.7)
        std_loss = df['Loss'].std()
        thr_line = Line2D([0], [0], color='purple', linestyle='--', linewidth=1.5, label='Threshold')
        ax.axvline(x=q70-1.2*std_loss, color='purple', linestyle='--', linewidth=1.5,
               label=f'70th pct = {q70:.4f}')

        plt.xlabel("Loss")           
        plt.ylabel("Difference")

        infected_max_loss = df[df['Ground Truth'] == False]['Loss'].max()
        healthy_min_loss  = df[df['Ground Truth'] == True]['Loss'].min()

        ax = plt.gca()

        ax.axvspan(
            healthy_min_loss,
            infected_max_loss,
            color='orange',
            alpha=0.25,
            label='Overlap Region'
        )

        overlap_patch = mpatches.Patch(color='orange', alpha=0.25, label='Overlap Region')
        handles, labels = ax.get_legend_handles_labels()
        handles.append(overlap_patch)
        labels.append('Overlap region')

        ax.legend(handles=[healthy_patch, infected_patch, thr_line, overlap_patch], loc='upper right')
    else:
        print("The method is not supported for plotting.")

    plt.savefig(f"{PLOTS_PATH}all_runs_{RUNCONFIG['identifier']}_{RUNCONFIG['method']}.pdf", bbox_inches="tight")

def plot(df, run_id):
    if RUNCONFIG['method'] == "Label_Flip":
        
        colors = {True: 'green', False: 'red'}
        plt.figure(figsize=(10,6))
        plt.scatter(df['Accuracy'], df['Difference'], c=df['Ground Truth'].map(colors),
                    alpha=0.7, edgecolor='k')
        plt.xlabel("Accuracy")
        plt.ylabel("Difference")
        # threshold: 60th percentile + 0.5 * std of Difference
        std_diff = df['Difference'].std()
        threshold_diff = df['Difference'].quantile(0.6) + 0.5 * std_diff
        ax = plt.gca()
        ax.axhline(threshold_diff, color='purple', linestyle='--', linewidth=1.5,
               label=f'60th pct + 0.5 std = {threshold_diff:.4f}')

        healthy_patch = mpatches.Patch(color='green', label='Healthy')
        infected_patch = mpatches.Patch(color='red', label='Infected')
        thr_line = Line2D([0], [0], color='purple', linestyle='--', linewidth=1.5, label='Threshold')

        infected_min_diff = df[df['Ground Truth'] == False]['Difference'].min()
        healthy_max_diff  = df[df['Ground Truth'] == True]['Difference'].max()

        ax = plt.gca()
        ax.axhspan(
            infected_min_diff,
            healthy_max_diff,
            color='orange',
            alpha=0.25,
        )
        overlap_patch = mpatches.Patch(color='orange', alpha=0.25, label='Overlap Region')
        handles, labels = ax.get_legend_handles_labels()
        handles.append(overlap_patch)
        labels.append('Overlap region')

        ax.legend(handles=[healthy_patch, infected_patch, thr_line, overlap_patch], loc='upper right')
        
        #plot just to show conf sum does not work (plot will show conf sum)
        '''
        colors = {True: 'green', False: 'red'}
        plt.figure(figsize=(10,6))
        df["cm_selected_sum"] = df["Confusion Matrix"].apply(lambda cm: cm[5,6] + cm[6,5] + cm[7,8] + cm[8,7])
        plt.scatter(df['cm_selected_sum'], df['Difference'], c=df['Ground Truth'].map(colors),
                    alpha=0.7, edgecolor='k')
        plt.xlabel("Confusion Matrix Selected Sum")
        plt.ylabel("Difference")
        std_diff = df['Difference'].std()
        threshold_diff = df['Difference'].quantile(0.6) + 0.5 * std_diff
        ax = plt.gca()
        ax.axhline(threshold_diff, color='purple', linestyle='--', linewidth=1.5,
               label='Threshold')
        healthy_patch = mpatches.Patch(color='green', label='Healthy')
        infected_patch = mpatches.Patch(color='red', label='Infected')
        thr_line = Line2D([0], [0], color='purple', linestyle='--', linewidth=1.5, label='Threshold')
        plt.legend(handles=[healthy_patch, infected_patch, thr_line], loc='upper right')
        plt.savefig(f"{PLOTS_PATH}{identifier}_{RUNCONFIG['method']}_run{run_id}_confsum.pdf", bbox_inches="tight")
        '''
    elif RUNCONFIG['method'] == "Zero_Backdoor":
        colors = {True: 'green', False: 'red'}

        plt.figure(figsize=(10,6))
        plt.xlabel("Loss")  
        plt.ylabel("Difference")

        for run in df['Run'].unique():
            df_run = df[df['Run'] == run]
            plt.scatter(
                df_run['Loss'],
                df_run['Difference'], 
                c=df_run['Ground Truth'].map(colors),
                alpha=0.7,
                edgecolor='k',
                label=f'Run {run}'
            )
        healthy_patch = mpatches.Patch(color='green', label='Healthy')
        infected_patch = mpatches.Patch(color='red', label='Infected')

        # Show only the 70% quantile on Loss axis and a std deviation band around it
        ax = plt.gca()
        q70 = df['Loss'].quantile(0.7)
        std_loss = df['Loss'].std()

        thr_line = Line2D([0], [0], color='purple', linestyle='--', linewidth=1.5, label='Threshold')
        ax.axvline(x=q70-1.2*std_loss, color='purple', linestyle='--', linewidth=1.5,
               label=f'70th pct = {q70:.4f}')
        
        infected_max_loss = df[df['Ground Truth'] == False]['Loss'].max()
        healthy_min_loss  = df[df['Ground Truth'] == True]['Loss'].min()

        ax = plt.gca()
        ax.axvspan(
            healthy_min_loss,
            infected_max_loss,
            color='orange',
            alpha=0.25,)
        overlap_patch = mpatches.Patch(color='orange', alpha=0.25, label='Overlap Region')
        handles, labels = ax.get_legend_handles_labels()
        handles.append(overlap_patch)
        labels.append('Overlap region')
        ax.legend(handles=[healthy_patch, infected_patch, thr_line, overlap_patch], loc='upper right')

    else:
        print("The method is not supported for plotting.")

    plt.savefig(f"{PLOTS_PATH}{identifier}_{RUNCONFIG['method']}_run{run_id}.pdf", bbox_inches="tight")

def generate_df_results():
    df_results = pd.DataFrame(columns=["Run", "Ground Truth", "DD Output", "Difference", "Confusion Matrix", "DD Output Plain", "Difference Plain", "Confusion Matrix Plain"])
    return df_results


def find_all_jsons():
    jsons = list(Path(RESULTPATH).glob(f"*.json"))
    inp = -1
    while inp < 0 or inp > len(jsons):
        for i, v in enumerate(jsons):
            print(i, v)
        inp = input(f"Which JSON should be tested?")
        inp = int(inp)

    filename_json = jsons[inp]
    identifier = filename_json.stem

    return identifier, filename_json

def import_runconfig(filename):
    with open(filename, "r") as f:
        global RUNCONFIG
        RUNCONFIG = json.load(f)

    # These values are not part of the hash nor json, since they can be computed on the go
    RUNCONFIG['infected_clients'] = math.floor(RUNCONFIG['num_clients']**RUNCONFIG['theta'])
    RUNCONFIG['healthy_clients'] = RUNCONFIG['num_clients'] - RUNCONFIG['infected_clients']
    RUNCONFIG['num_servers_needed_for_dd'] = math.ceil((max(RUNCONFIG['theta'], 1-RUNCONFIG['theta'])/(math.log(2)**2))*(RUNCONFIG['num_clients']**RUNCONFIG['theta'])*(math.log(RUNCONFIG['num_clients'])))
    
    if RUNCONFIG['num_servers']*RUNCONFIG['clients_per_server'] < RUNCONFIG['num_clients']:
        raise ArithmeticError("ArithmeticError: The number of servers is to small, some clients will not get a server to connect with.")

    if RUNCONFIG['num_servers_needed_for_dd'] > RUNCONFIG['num_servers']:
        print(f"Pay attention: The number of servers is to small, {RUNCONFIG['num_servers_needed_for_dd']} servers are needed for the DD algorithm, but only {RUNCONFIG['num_servers']} are available.")

def import_dataframe(filename):
    with open(filename,"rb") as f:
        [df_res, cps, healthy] = pickle.load(f)
    return df_res, cps, healthy  

#DD algorithm for returning infected clients
def dd_algo(servers, clients_and_servers): #all have to be 1d (boolean) arrays
    clients_and_servers_dd = deepcopy(clients_and_servers)
    clients_dd_truth = [2]*RUNCONFIG['num_clients'] #2 means unknown/not checked yet, 0 means healthy, 1 means infected | 
    #all healthy servers lead to healthy clients
    for c in range(RUNCONFIG['num_clients']):
        for s in range(RUNCONFIG['num_servers']):
            candidate = clients_and_servers[RUNCONFIG['clients_per_server']*s:(RUNCONFIG['clients_per_server']*(s+1))]
            if c in candidate and servers[s]:
                clients_dd_truth[c] = 0

    #pop healthy clients from list: change them to -1
    for i in range(len(clients_and_servers_dd)):
        if clients_dd_truth[clients_and_servers[i]] == 0:
            clients_and_servers_dd[i] = -1

    #mark all clients which belong to a positive server with cardinality 1 as infected
    for s in range(RUNCONFIG['num_servers']):
        counter = 0
        for c in range(RUNCONFIG['clients_per_server']):
            if clients_and_servers_dd[RUNCONFIG['clients_per_server']*s + c] == -1:
                counter += 1
        #only if exactly one clients is left, we mark it as infected, zero clinets would not count (if the server was marked as infected but all clients are healthy)
        if counter == RUNCONFIG['clients_per_server'] - 1:
            for c in range(RUNCONFIG['clients_per_server']):
                if clients_and_servers_dd[RUNCONFIG['clients_per_server']*s + c] != -1:
                    infected = clients_and_servers_dd[RUNCONFIG['clients_per_server']*s + c]
                    clients_dd_truth[infected] = 1

    clients_dd_truth_extended = deepcopy(clients_dd_truth)              
    #all remaining unknown clinets are marked as uninfected
    for c in range(RUNCONFIG['num_clients']):
        if clients_dd_truth[c] == 0:
            clients_dd_truth[c] = True
        elif clients_dd_truth[c] == 1:
            clients_dd_truth[c] = False
        elif clients_dd_truth[c] == 2:
            clients_dd_truth[c] = True
        else:
            raise ValueError("ValueError: clients_dd_truth has an unexpected value.")

    return clients_dd_truth, clients_dd_truth_extended #bool array, extended array with 0, 1, 2

def servers_ground_truth(infected_clients, clients_to_server):
    servers = [True]*RUNCONFIG['num_servers']
    for s in range(RUNCONFIG['num_servers']):
        for c in range(RUNCONFIG['clients_per_server']):
            if not infected_clients[clients_to_server[RUNCONFIG['clients_per_server']*s + c]]:
                servers[s] = False
    return servers

def conf_matr_dd(ground_truth, dd_output):
    # [
    #   [TN, FP],
    #   [FN, TP]
    # ]
    
    conf_matr = [[0, 0], [0, 0]]

    for gt, pred in zip(ground_truth, dd_output):

        if gt and pred:
            # true healthy, predicted healthy
            conf_matr[0][0] += 1    

        elif gt and not pred:
            # true healthy, predicted infected
            conf_matr[0][1] += 1     

        elif not gt and pred:
            # true infected, predicted healthy
            conf_matr[1][0] += 1    

        elif not gt and not pred:
            # true infected, predicted infected
            conf_matr[1][1] += 1  

        else:
            raise ValueError

    return conf_matr         

def choose_splitting(dataframe):
    array = [False]*RUNCONFIG['num_servers']

    if RUNCONFIG['method'] == 'Label_Flip':
        # threshold = 60th percentile + 0.5 * std
        threshold_diff = dataframe['Difference'].quantile(0.6) + 0.5 * dataframe['Difference'].std()
        for s in range(RUNCONFIG['num_servers']):
            df = dataframe.set_index("Server ID")
            row = df.loc[s]
            difference = row["Difference"]
            if difference < threshold_diff:
                array[s] = True
    elif RUNCONFIG['method'] == 'Zero_Backdoor':
        # threshold: 70th percentile minus 1.2 * std of Loss
        q70 = dataframe['Loss'].quantile(0.7)
        std_loss = dataframe['Loss'].std()
        threshold = q70 - 1.2 * std_loss
        for s in range(RUNCONFIG['num_servers']):
            df = dataframe.set_index("Server ID")
            row = df.loc[s]
            loss = row["Loss"]
            if loss > threshold:
                array[s] = True
    return array            

def return_ground_truth(dataframe, run_id):
    return dataframe.loc[dataframe["Run"] == run_id, "Ground Truth"].to_numpy()

def diff(infected_clients_truth, infected_clients_check):
    diff = 0
    for i in range(len(infected_clients_truth)):
        if infected_clients_truth[i] != infected_clients_check[i]:
            diff += 1
    return diff

if __name__ == "__main__":
    identifier, filename_json = find_all_jsons()
    filename_dataframe = f"{DATAFRAMES_PATH}df_{identifier}.pkl"
    import_runconfig(filename_json)
    print(RUNCONFIG)
    df, cps, healthy = import_dataframe(filename_dataframe)
    df_res = generate_df_results()
    print(f"Method: {RUNCONFIG['method']}")
    # split dataframe by run
    dfs_by_run = {
        run_id: run_df.reset_index(drop=True)
        for run_id, run_df in df.groupby("Run")
    }

    # iterate correctly over run_id and dataframe
    for run_id, run_df in dfs_by_run.items():
        input_dd = choose_splitting(run_df)
        dd_output, dd_output_extended = dd_algo(input_dd, cps[run_id])
        ground_truth = healthy[run_id]
        print(f"Ground Truth: {ground_truth}")
        print(f"Run ID: {run_id}")
        print(f"Output DD extended: {dd_output_extended}")
        difference = diff(ground_truth, dd_output)
        print(f"Difference DD: {difference}")
        conf = conf_matr_dd(ground_truth, dd_output)
        print(f"Confusion Matrix DD: {conf}")
        #plain dd for comparison
        dd_output_plain, dd_output_extended_plain = dd_algo(servers_ground_truth(healthy[run_id], cps[run_id]), cps[run_id])
        print(f"Output DD extended plain: {dd_output_extended_plain}")
        difference_plain = diff(ground_truth, dd_output_plain)
        print(f"Difference DD plain: {difference_plain}")
        conf_plain = conf_matr_dd(ground_truth, dd_output_plain)
        print(f"Confusion Matrix DD plain: {conf_plain}")
        full_result = [run_id, ground_truth, dd_output_extended, difference, conf, dd_output_extended_plain, difference_plain, conf_plain]
        df_res.loc[len(df_res)] = full_result
        plot(run_df, run_id)

    print(df_res)

    #if all runs from one hash should be printed into one plot (can be crowded)
    #one_plot_all_run(df)
    plot_10_runs(df)

    with open(f"{DD_PATH}{identifier}.pkl", "wb") as f:
        pickle.dump(df_res, f)

    try:
        df_res.to_csv(f"{DD_PATH}{identifier}.csv", index=False)
    except Exception as e:
        print(f"Failed to write CSV {DD_PATH}{identifier}.csv: {e}")
    