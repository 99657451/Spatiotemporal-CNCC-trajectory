# Spatiotemporal-CNCC-trajectory

Analysis notebooks for *Spatiotemporal developmental trajectory of cardiac neural crest cells from pre-migratory stage to terminal fates in cardiac outflow tract*.

## Notebooks

| Notebook | Analyses | Starting inputs |
| --- | --- | --- |
| [CNCC_preprocessing](src/CNCC_preprocessing.ipynb) | Single-cell quality control, batch integration, clustering, annotation, GFP-positive cell analysis and trajectory inference | Sample directories under `../data/sc/` or cached AnnData files under `../data/sc/h5ad/` |
| [CNCC_MES_SMC](src/CNCC_MES_SMC.ipynb) | Mesenchymal and smooth muscle cell subclustering, marker analysis, cell fate inference and gene regulatory networks | `../data/h5ad/adata_MES.h5ad` and `../data/h5ad/adata_SMC.h5ad` |

Start with the preprocessing notebook for the study-wide analysis. The MES/SMC notebook loads separate subset files. Running the first notebook alone does not supply all inputs for the second.

## Data and paths

The study reports scRNA-seq data under **CNP0006300** in [CNSA](https://db.cngb.org/cnsa/) and spatial transcriptomics data under **STT0000112** in [STOmicsDB](https://db.cngb.org/stomics/).

Use `src/` as the working directory in Jupyter. Relative paths reflect the original analysis environment. In particular, `../data/` points to the repository root's data directory, while `./data/` points to `src/data/`. Check both input and output paths before running individual sections.

Some cells read previously generated files, including processed AnnData objects, motif and enrichment tables in `./data/analysis_result/`, and gene sets in `./database/`. These files and the sequencing data are not bundled here.

## Software and local dependencies

- Use a Python 3 Jupyter kernel. Core packages include Scanpy, AnnData, NumPy, pandas, SciPy, Matplotlib and seaborn. The study used Scanpy 1.9.3.
- Individual sections also use Scrublet, harmonypy, Palantir, Mellon, scVelo, CellRank, decoupler, COSG, scvi-tools, SEACells and pySCENIC. See the imports in each notebook and [utils.py](src/utils.py) for additional dependencies.
- [read_io.py](src/read_io.py) provides readers for C4 count matrices, GEM and GEF files. It imports [utils.py](src/utils.py) and requires pandarallel, h5py, Numba and Shapely in addition to the core packages. The name `read_C4_mtx` used in the preprocessing notebook is an alias for `read_c4_mtx`.

The notebooks preserve the original analysis cells. Saved outputs and execution counts have been cleared. The notebooks have not been rerun in a clean environment.
