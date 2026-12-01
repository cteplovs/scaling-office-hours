# Scaling on one machine

These are marimo notebooks for office-hour sessions on processing data that is large relative to the machine, using one computer rather than a cluster.


| Week | Notebook                              | Topic                                                                           |
| ---- | ------------------------------------- | ------------------------------------------------------------------------------- |
| 1    | `week1_measure_before_you_scale.py`   | Measuring time and memory; dtypes, `category`, Parquet and chunked reading      |
| 2    | `week2_query_engines.py`              | DuckDB and Polars on a year of NYC taxi trips; query plans and pushdown         |
| 3    | `week3_approximate_answers.py`        | Reservoir sampling, HyperLogLog and Count-Min sketches on Gutenberg books       |
| 4    | `week4_parallelism_and_its_limits.py` | Worker processes, Amdahl's law, the COST argument, and when a cluster is needed |


Each notebook declares its dependencies inline and downloads its data when it first runs, so no data is stored in this repository. You can run the notebooks on Vocareum or in VS Code on your own computer.

## On Vocareum

1. Open the lab for any SIADS 516 assignment. The lab can take about five minutes to start.  If you feel that's too long of a wait, please share your concerns with umsimadshelp@umich.edu.
2. In JupyterLab, open a terminal (File → New → Terminal) and run the following commands. They put everything they create in `/tmp`, because neither the usual cache directory nor the folder the terminal starts in can be written to in a Vocareum lab.
   ```
    export UV_CACHE_DIR=/tmp/uv-cache XDG_CACHE_HOME=/tmp/.cache XDG_DATA_HOME=/tmp/.local/share XDG_CONFIG_HOME=/tmp/.config
    git clone https://github.com/cteplovs/scaling-office-hours.git /tmp/soh
    cd /tmp/soh
    uvx marimo edit --sandbox . --headless --port 2718 --base-url /proxy/absolute/2718 --no-token --allow-origins '*'
   ```
3. marimo is reached through JupyterLab's own address, which starts with `https://vocproxy-`, not through the `labs.vocareum.com` address of the Vocareum page. To find it, right-click any file in JupyterLab's file browser and choose **Open in New Browser Tab**. The new tab's address will start with something like `https://vocproxy-1-98.us-west-2.vocareum.com`; keep that part, replace everything after it with `/proxy/absolute/2718/`, and press Enter. marimo will show the four notebooks, and the first one you open will take a minute or two while its packages are installed.
4. Opening a notebook does not run its cells, so once it has loaded, run all of them with the run button (▶) at the bottom right of the page.

Leave the terminal running while you work. Everything in `/tmp` is deleted when the lab stops, so you will need to repeat step 2 each time you start it, and you should download any notebook you have changed before you close the lab. The lab has 4 CPUs and 16 GiB of memory, which is close to the limit for the larger comparisons in week 2; if a cell runs out of memory, lower the data-size slider.

## In VS Code on your own computer

1. In VS Code, install the extension named marimo (published by marimo-team) from the Extensions view.
2. Clone this repository: open the Command Palette (Ctrl+Shift+P, or Cmd+Shift+P on a Mac), run **Git: Clone**, and paste `https://github.com/cteplovs/scaling-office-hours.git`. You can instead download the repository as a ZIP file from GitHub and open the unzipped folder.
3. Open the Command Palette again, run **marimo: Open as marimo notebook**, and choose one of the notebooks.
4. When VS Code prompts you to select a Python environment, choose **marimo sandbox**. The extension will then use uv, which it includes, to install the packages that the notebook lists at the top.
5. Run all of the notebook's cells with **Run All** in the toolbar at the top of the notebook.

If you already have [uv](https://docs.astral.sh/uv/) installed, you can also run a notebook from a terminal in the repository's folder, which opens it in your browser:

```
uvx marimo edit --sandbox week1_measure_before_you_scale.py
```