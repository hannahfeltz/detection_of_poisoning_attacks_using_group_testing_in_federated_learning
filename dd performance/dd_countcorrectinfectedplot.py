import pandas as pd
import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt


PLOTS_PATH = "../all_plots/"

plt.rcParams.update({
    "pgf.texsystem": "pdflatex",  # or lualatex/xelatex
    "pgf.rcfonts": False,         # ← CRITICAL
    "font.family": "serif",       # generic only
    "text.usetex": False,
})

#file_data0 = "CL1000INFCL5HEALCL995THETA0.25SERforDD61_ALL_CPS50.csv"
#file_data1 = "CL1000INFCL5HEALCL995THETA0.25SERforDD61_ALL_CPS100.csv"
#file_data2 = "CL1000INFCL5HEALCL995THETA0.25SERforDD61_ALL_CPS150.csv"
file_data = "CL100INFCL3HEALCL97THETA0.25SERforDD23_ALL_CPS.csv"

def load_and_melt(filename):
    """Load a CPS file, clean column names, and melt it into long format."""
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print(f"File {filename} cannot be found.")
        exit()

    # Clean column names: remove 'CPS=' and convert numeric CPS labels to integers
    cleaned_cols = []
    for col in df.columns:
        if col == "NUM_SERVERS":
            cleaned_cols.append(col)
        else:
            cleaned_cols.append(int(col.replace("CPS=", "")))
    df.columns = cleaned_cols

    # Melt to long format
    df_melt = df.melt(
        id_vars='NUM_SERVERS',
        var_name='CPS',
        value_name='Accuracy'
    )
    
    return df_melt

#df_melted0 = load_and_melt(file_data0)
#df_melted1 = load_and_melt(file_data1)
#df_melted2 = load_and_melt(file_data2)
df_melted = load_and_melt(file_data)

# Combine both into one dataframe
#df_melted = pd.concat([df_melted0, df_melted1, df_melted2], ignore_index=True)

print(df_melted.head())

def plot_selected_servers(df, selected_servers, highlight_cps=129):
    """
    Plots CPS vs Accuracy for selected NUM_SERVERS entries.
    
    df: DataFrame with columns ['NUM_SERVERS', 'CPS', 'Accuracy']
    selected_servers: list of NUM_SERVERS to plot (e.g., [0, 5, 10])
    highlight_cps: x-position to draw a vertical highlight line
    """

    plt.figure(figsize=(10, 6))

    # Loop through selected NUM_SERVERS
    for server in selected_servers:
        sub = df[df["NUM_SERVERS"] == server]

        if sub.empty:
            print(f"Warning: NUM_SERVERS {server} not found in dataframe.")
            continue

        plt.plot(sub["CPS"], sub["Accuracy"]/100, label=f"Server {server}", linewidth=2)

    # Highlight CPS = 129
    plt.axvline(x=highlight_cps, color='red', linestyle='--', linewidth=2, label=f'CPS = {highlight_cps}')

    # Labels and grid
    plt.xlabel("CPS", fontsize=12)
    plt.ylabel("Overlap", fontsize=12)
    #plt.title("Accuracy vs CPS for Selected Servers", fontsize=14)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}100CPS.pgf", format="pgf")

selected_servers = [23, 25, 30, 35, 40]   # choose whatever you want
plot_selected_servers(df_melted, selected_servers, highlight_cps=20)    