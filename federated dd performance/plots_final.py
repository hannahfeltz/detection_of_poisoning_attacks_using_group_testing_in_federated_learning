import numpy as np
import math
import json
import copy
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

METHOD =  "num_server" 
RESULTPATH = "results/"
DATAFRAMES_PATH = "dataframes/"
PLOTS_PATH = "../all_plots/"
DD_PATH = "dd_results/"

plt.rcParams.update({
    "pgf.texsystem": "pdflatex",  # or lualatex/xelatex
    "pgf.rcfonts": False,         # ← CRITICAL
    "font.family": "serif",       # generic only
    "text.usetex": False,
})

METHOD = "num_server"   # "cps"
RESULTPATH = "results/"
#list of identifieres is added manually here
# label flip Clients = 100
#IDENTIFIER = ["eb44fba11f50ae3d", "591f1625d7a557f5", "c5cba3532d39b37f", "1560998e490f23f5", "2d82dbae6045d2d5", "c47a86cfce98fdb4", "1e5decde36b3bdf3", "21ce081df3beed83", "d13793f22970d14c"]
#zero backdoor Clients = 100
IDENTIFIER = ["492a84c9d2378bee", "0852dc09c2740e3c", "ea8bf016bea800df", "7d64b2b5033ac6a1", "7fe0778fbf7f3114", "16961dcd18b4abfa", "f3d09b4128f8bcc7", "4fc4b17a0c09a78e", "86d006b93f531a56"] 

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
    
def load_all_runconfigs(identifiers=None):
    ids = identifiers if identifiers is not None else IDENTIFIER
    rc_map = {}
    for ident in ids:
        path = Path(f"{RESULTPATH}{ident}.json")
        if not path.is_file():
            print(f"Missing runconfig JSON for {ident} at {path}")
            continue
        with open(path, 'r') as f:
            try:
                rc = json.load(f)
            except Exception as e:
                print(f"Failed to load runconfig {path}: {e}")
                continue
        rc_map[ident] = rc
    return rc_map

def plot_metric_by_config(values, y_label='Value', title=None, savefile=None, identifiers=None):

    rc_map = load_all_runconfigs(identifiers)
    ids = identifiers if identifiers is not None else IDENTIFIER

    # Normalize values to dict by identifier
    if isinstance(values, dict):
        val_map = values
    else:
        # assume list-like and align with ids
        if len(values) != len(ids):
            raise ValueError("Length of values does not match number of identifiers")
        val_map = {ident: val for ident, val in zip(ids, values)}

    # Choose x key based on METHOD
    if METHOD == 'num_server':
        x_key = 'num_servers'
        xlabel = 'Number of servers'
    else:
        x_key = 'clients_per_server'
        xlabel = 'Clients per server'

    x = []
    y = []
    labels = []
    for ident in ids:
        rc = rc_map.get(ident)
        if rc is None:
            print(f"Skipping {ident}: no runconfig")
            continue
        if x_key not in rc:
            print(f"Skipping {ident}: runconfig missing '{x_key}'")
            continue
        x_val = rc[x_key]
        y_val = val_map.get(ident)
        if y_val is None:
            print(f"Skipping {ident}: no value provided")
            continue
        x.append(x_val)
        y.append(y_val)
        labels.append(ident)

    if not x:
        print("No points to plot")
        return

    # Create plot
    plt.figure(figsize=(12,6))
    plt.plot(x, y, marker='o', linestyle='-', color='tab:blue')
    # annotations removed: no labels next to datapoints
    plt.xlabel(xlabel)
    plt.ylabel(y_label)
    plt.title(title if title else f"{y_label} vs {xlabel}")
    plt.grid(alpha=0.3)

    # Save or show
    Path(PLOTS_PATH).mkdir(parents=True, exist_ok=True)
    out = savefile if savefile else f"{PLOTS_PATH}{y_label.replace(' ', '_')}_vs_{x_key}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    print(f"Saved plot to {out}")
       

    if RUNCONFIG['num_servers_needed_for_dd'] > RUNCONFIG['num_servers']:
        print(f"Pay attention: The number of servers is to small, {RUNCONFIG['num_servers_needed_for_dd']} servers are needed for the DD algorithm, but only {RUNCONFIG['num_servers']} are available.")


def check_jsons():
    for identifier in IDENTIFIER:
        json_path = Path(RESULTPATH + identifier + ".json")
        if not json_path.is_file():
            print(f"Missing JSON file for identifier {identifier} at {json_path}")
            exit(1)
        else:
            print(f"Found JSON file for identifier {identifier}")
    if METHOD == "num_server":
        RUNCONFIGS = []
        for identifier in IDENTIFIER:
            import_runconfig(RESULTPATH + identifier + ".json")
            RUNCONFIGS.append((identifier, copy.deepcopy(RUNCONFIG)))

        # Check if all RUNCONFIGS are the same except for 'num_servers'
        if not RUNCONFIGS:
            print("No RUNCONFIGs found to compare.")
            return

        # Collect all keys present
        all_keys = set().union(*(rc.keys() for _, rc in RUNCONFIGS))

        # Report if keys differ between RUNCONFIGs
        key_sets = [set(rc.keys()) for _, rc in RUNCONFIGS]
        if not all(ks == key_sets[0] for ks in key_sets[1:]):
            print("RUNCONFIG files have differing keys:")
            for ident, rc in RUNCONFIGS:
                print(f"  {ident}: {sorted(rc.keys())}")

        # Compare values for each key except 'num_servers'
        differing = {}
        for key in sorted(all_keys):
            if key == 'num_servers':
                continue
            values = [(ident, rc.get(key)) for ident, rc in RUNCONFIGS]
            first_val = values[0][1]
            if not all(v == first_val for _, v in values[1:]):
                differing[key] = values

        if differing:
            print("Found differences in RUNCONFIGs (excluding 'num_servers'):")
            for key, vals in differing.items():
                print(f"Key: {key}")
                for ident, val in vals:
                    print(f"  {ident}: {val}")
        else:
            print("All RUNCONFIG entries are identical except for 'num_servers'.")
        
    elif METHOD == "cps":
        RUNCONFIGS = []
        for identifier in IDENTIFIER:
            import_runconfig(RESULTPATH + identifier + ".json")
            RUNCONFIGS.append((identifier, copy.deepcopy(RUNCONFIG)))

        # Check if all RUNCONFIGS are the same except for 'num_servers'
        if not RUNCONFIGS:
            print("No RUNCONFIGs found to compare.")
            return

        # Collect all keys present
        all_keys = set().union(*(rc.keys() for _, rc in RUNCONFIGS))

        # Report if keys differ between RUNCONFIGs
        key_sets = [set(rc.keys()) for _, rc in RUNCONFIGS]
        if not all(ks == key_sets[0] for ks in key_sets[1:]):
            print("RUNCONFIG files have differing keys:")
            for ident, rc in RUNCONFIGS:
                print(f"  {ident}: {sorted(rc.keys())}")

        # Compare values for each key except 'num_servers'
        differing = {}
        for key in sorted(all_keys):
            if key == 'clients_per_server':
                continue
            values = [(ident, rc.get(key)) for ident, rc in RUNCONFIGS]
            first_val = values[0][1]
            if not all(v == first_val for _, v in values[1:]):
                differing[key] = values

        if differing:
            print("Found differences in RUNCONFIGs (excluding 'cps'):")
            for key, vals in differing.items():
                print(f"Key: {key}")
                for ident, val in vals:
                    print(f"  {ident}: {val}")
        else:
            print("All RUNCONFIG entries are identical except for 'cps'.")
        
    else:
        print(f"Unknown method: {METHOD}")
        exit(1)     

def evaluate_dd():
    success_rate = []
    overlap_rate = []
    success_rate_plain = []
    overlap_rate_plain = []
    loaded = {}

    for identifier in IDENTIFIER:
        pkl_path = Path(f"{DD_PATH}{identifier}.pkl")
        if not pkl_path.is_file():
            print(f"Missing pickle for identifier {identifier} at {pkl_path}")
            continue
        with open(pkl_path, "rb") as f:
            try:
                df_res = pickle.load(f)
            except Exception as e:
                print(f"Failed to load {pkl_path}: {e}")
                continue
        loaded[identifier] = df_res
        print(f"Loaded {identifier}: {len(df_res)} rows")

        success_rate_local = compute_success(df_res)
        success_rate.append(success_rate_local)
        overlap_rate_local = compute_overlap(df_res)
        overlap_rate.append(overlap_rate_local)
        success_rate_plain_local = compute_success_plain(df_res)
        success_rate_plain.append(success_rate_plain_local)
        overlap_rate_plain_local = compute_overlap_plain(df_res)
        overlap_rate_plain.append(overlap_rate_plain_local)

    return success_rate, overlap_rate, success_rate_plain, overlap_rate_plain, loaded

def compute_overlap_plain(df):
    if 'Confusion Matrix Plain' in df.columns:
        col_name = 'Confusion Matrix Plain'
    else:
        return float('nan')

    col_list = df[col_name].tolist()
    if len(col_list) == 0:
        return float('nan')

    total_overlap = 0
    total_sum = 0
    for cm in col_list:
        over = cm[1][1]
        total_overlap += over
        total_sum += (cm[1][0] + cm[1][1])

    if total_sum == 0:
        return float('nan')

    overlap = total_overlap / total_sum
    return overlap

def compute_overlap(df):
    col_name = 'Confusion Matrix'
    if col_name not in df.columns:
        return float('nan')

    col_list = df[col_name].tolist()
    if len(col_list) == 0:
        return float('nan')

    total_overlap = 0
    total_sum = 0
    for cm in col_list:
        over = cm[1][1]
        total_overlap += over
        total_sum += (cm[1][0] + cm[1][1])

    if total_sum == 0:
        return float('nan')

    overlap = total_overlap / total_sum
    return overlap

def compute_success_plain(df):
    if 'Difference Plain' in df.columns:
        col_name = 'Difference Plain'
    else:
        return float('nan')

    col_list = df[col_name].tolist()
    if len(col_list) == 0:
        return float('nan')

    success = sum(1 for diff in col_list if diff == 0)
    success = success / len(col_list)
    return success

def compute_success(df):
    success = 0
    col_list = df['Difference'].tolist()
    for i in range(len(col_list)):
        diff = col_list[i]
        if diff == 0:
            success += 1

    success = success / len(col_list)
    return success

def plot_number_of_servers(success_rate, overlap_rate, success_rate_plain, overlap_rate_plain, timestamp=None, identifiers=None):
    rc_map = load_all_runconfigs(identifiers)
    ids = identifiers if identifiers is not None else IDENTIFIER

    points = []  # (num_servers, success, overlap, success_plain, overlap_plain, ident)
    for i, ident in enumerate(ids):
        rc = rc_map.get(ident)
        if rc is None:
            continue
        ns = rc.get('num_servers')
        if ns is None:
            continue
        s = success_rate[i] if i < len(success_rate) else float('nan')
        o = overlap_rate[i] if i < len(overlap_rate) else float('nan')
        sp = success_rate_plain[i] if i < len(success_rate_plain) else float('nan')
        op = overlap_rate_plain[i] if i < len(overlap_rate_plain) else float('nan')
        points.append((ns, float(s), float(o), float(sp), float(op), ident))

    if not points:
        print("No data to plot for number of servers")
        return

    # sort by number of servers
    points.sort(key=lambda t: t[0])
    x = [p[0] for p in points]
    y1 = [p[1] for p in points]
    y2 = [p[2] for p in points]
    y3 = [p[3] for p in points]
    y4 = [p[4] for p in points]

    # Create a figure and place the main axes centered with reduced borders
    fig = plt.figure(figsize=(12,7))
    # axes positioned to leave small, symmetric margins
    left, bottom_main, width, height_main = 0.12, 0.18, 0.76, 0.75
    ax = fig.add_axes([left, bottom_main, width, height_main])
    ax.plot(x, y1, marker='o', linestyle='-', color='tab:blue', label='Success Rate')
    ax.plot(x, y2, marker='s', linestyle='--', color='tab:orange', label='Overlap Rate')
    ax.plot(x, y3, marker='o', linestyle='-.', color='tab:green', label='Success Rate Plain')
    ax.plot(x, y4, marker='^', linestyle=':', color='tab:red', label='Overlap Rate Plain')
    # annotations removed: no labels next to datapoints
    ax.set_xlabel('Number of servers')
    ax.set_ylabel('')
    ax.set_title('Success and Overlap vs Number of Servers')
    ax.grid(alpha=0.3)
    # legend for the two main lines
    ax.legend(loc='best')

    Path(PLOTS_PATH).mkdir(parents=True, exist_ok=True)
    ts = f"_{timestamp}" if timestamp else ""
    out = f"{PLOTS_PATH}success_overlap_num_servers{ts}"

    plt.savefig(out + ".pgf", format="pgf")
    print(f"Saved combined plot to {out}")


def plot_cps(success_rate, overlap_rate, success_rate_plain, overlap_rate_plain, timestamp=None, identifiers=None):
    rc_map = load_all_runconfigs(identifiers)
    ids = identifiers if identifiers is not None else IDENTIFIER

    points = []  # (clients_per_server, success, overlap, success_plain, overlap_plain, ident)
    for i, ident in enumerate(ids):
        rc = rc_map.get(ident)
        if rc is None:
            continue
        cps = rc.get('clients_per_server')
        if cps is None:
            continue
        s = success_rate[i] if i < len(success_rate) else float('nan')
        o = overlap_rate[i] if i < len(overlap_rate) else float('nan')
        sp = success_rate_plain[i] if i < len(success_rate_plain) else float('nan')
        op = overlap_rate_plain[i] if i < len(overlap_rate_plain) else float('nan')
        points.append((cps, float(s), float(o), float(sp), float(op), ident))

    if not points:
        print("No data to plot for clients_per_server")
        return

    # sort by clients_per_server
    points.sort(key=lambda t: t[0])
    x = [p[0] for p in points]
    y1 = [p[1] for p in points]
    y2 = [p[2] for p in points]
    y3 = [p[3] for p in points]
    y4 = [p[4] for p in points]

    fig = plt.figure(figsize=(12,7))
    left, bottom_main, width, height_main = 0.12, 0.12, 0.76, 0.80
    ax = fig.add_axes([left, bottom_main, width, height_main])
    ax.plot(x, y1, marker='o', linestyle='-', color='tab:blue', label='Success Rate')
    ax.plot(x, y2, marker='s', linestyle='--', color='tab:orange', label='Overlap Rate')
    ax.plot(x, y3, marker='o', linestyle='-.', color='tab:green', label='Success Rate Plain')
    ax.plot(x, y4, marker='^', linestyle=':', color='tab:red', label='Overlap Rate Plain')
    ax.set_xlabel('Clients per server')
    ax.set_ylabel('')
    ax.set_title('Success and Overlap vs Clients per Server')
    ax.grid(alpha=0.3)
    ax.legend(loc='best')

    Path(PLOTS_PATH).mkdir(parents=True, exist_ok=True)
    ts = f"_{timestamp}" if timestamp else ""
    out = f"{PLOTS_PATH}success_overlap_cps{ts}.pgf"
    plt.savefig(out, format="pgf")
    print(f"Saved combined plot to {out}")


if __name__ == "__main__":
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    print(f"Timestamp for this run: {timestamp}")
    check_jsons()
    success_rate, overlap_rate, success_rate_plain, overlap_rate_plain, loaded = evaluate_dd()
    print(f"Success Rates: {success_rate}")
    print(f"Overlap Rates: {overlap_rate}")
    print(f"Success Rates Plain: {success_rate_plain}")
    print(f"Overlap Rates Plain: {overlap_rate_plain}")
    print(f"Loaded DataFrames: {list(loaded.keys())}")
    if METHOD == "num_server":
       plot_number_of_servers(success_rate, overlap_rate, success_rate_plain, overlap_rate_plain, timestamp)
    elif METHOD == "cps":
        plot_cps(success_rate, overlap_rate, success_rate_plain, overlap_rate_plain, timestamp)