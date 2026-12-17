# author    : zhangzhao
# date      : 2024/01/24
# last change log: support read cellbin gef file

import numpy as np
import pandas as pd
from pandarallel import pandarallel

import h5py
from numba import njit
from shapely.geometry import Polygon
from scipy.sparse import csr_matrix
from anndata import AnnData

from typing import Optional, Union
from os import listdir
from pathlib import Path

# temporary import 
from utils import register
from utils import logger 

@njit
def bin_indices(
    coords: np.ndarray, 
    coord_min: np.ndarray = np.array([0,0]), 
    binsize: int = 50
) -> int:
    """
    Take a DNB coordinate, the mimimum coordinate and the binsize, 
    
    calculate the index of bins for the current coordinate. 

    Parameters
    ----------
    coord : `np.ndarray`
        Current x or y coordinate.
    coord_min : Union[list, np.ndarray]
        Minimal value for the current x or y coordinate on the entire tissue 
    binsize : binsize
        Size of the bins to aggregate data.

    Returns
    -------
    num: `int`
        The bin index for the current coordinate.
    """
    num = np.floor((coords - coord_min) / binsize)
    return num.astype(np.uint32)


def centroids(
    bin_indices: np.ndarray, 
    coord_min: float = 0, 
    binsize: int = 50
) -> float:
    """
    Take a bin index, the mimimum coordinate and the binsize, 
    
    calculate the centroid of the current bin.

    Parameters
    ----------
    bin_indices : `np.ndarray`
        The bin index for the current coordinate.
    coord_min : `float`
        minimal value for the current x or y coordinate 
        on the entire tissue slide measured by the spatial
    binsize : `int`
        Size of the bins to aggregate data.

    Returns
    -------
    `int`
        The bin index for the current coordinate.
    """
    coord_centroids = coord_min + bin_indices * binsize + binsize / 2
    return coord_centroids


def get_points_convex(df: pd.DataFrame, as_polygon: bool = True):
    """get cell bin points property

    Parameters
    ----------
    df : pd.DataFrame
        grouped data frame

    Returns
    -------
    pd.DataFrame
        set of property
    """
    from shapely.geometry import MultiPoint
    points = df[['x', 'y']].values
    hull = MultiPoint(points)
    if as_polygon:
        hull = hull.convex_hull
        area = hull.area
        
    x_centroid, y_centroid = (np.floor([hull.centroid.x, 
                                        hull.centroid.y])
                                .astype(np.int32))
    return pd.Series([str(hull), area, x_centroid, y_centroid],
                     index=['contour', 'area', 'center_x', 'center_y'])
    

# TODO support input a list of bin size
# TODO should I support a square bin polygon?

COUNT = 'count'
EXON = 'spliced'
INTRON = 'unspliced'
LABEL = 'label'
GENEID = 'geneID'

# TODO read_BGI_gem ?
def read_gem(
    gem: Union[str, pd.DataFrame],
    bin_size: int = 50, 
    sample: Optional[str] = None,
    label_column: Optional[str] = None,
    tag_column: Optional[str] = None,
    n_workers: int = 1, 
    verbose: bool = False,
    progress_bar: bool = False,
    # chunksize: int = 1000000, # TODO
    tissue_mask: Optional[str] = None, # TODO tissue mask image
    cell_mask: Optional[str] = None, # TODO cell mask image
    sep: str ='\t'
):  
    """
    read BGI stereo-seq gem file and return anndata object

    Parameters
    ----------
    gem_file : `str`
        gem file
    bin_size : `int`, optional
        bin size, by default 50
    sample : `str`, optional
        sample name, by default None
    label_column : `str`, optional
        label name(eg. cell name), by default None
    n_workers : `int`, optional
        num of workers(only take effect when label column is not None), by default 8

    Returns
    -------
    Anndata
        anndata object
        
    Examples
    --------
    - for square bin data 
    
    >>> adata = read_gem('path_to_gem/chip_id.gem.gz', bin_size=50)
    
    - for cell bin data
    
    >>> adata = read_gem('path_to_gem/chip_id.gem.gz', 
    ...                  label_column='label', n_workers=12) # use n_workers to speed up
    """

    # here modified according to spateo
    dtype = {
        "geneID": "category",  # geneID
        "x": np.float32,  # x
        "y": np.float32,  # y
        # Multiple different names for MID counts
        'count': np.float32,
        "MIDCounts" : np.float32,
        "MIDCount"  : np.float32,
        "UMICount"  : np.float32,
        "UMICounts" : np.float32,
        # spliced
        "ExonCount" : np.float32,
        # unspliced,  
        "IntronCount": np.float32
    }
    rename = {
        "MIDCounts" : COUNT,
        "MIDCount"  : COUNT,
        "UMICount"  : COUNT,
        "ExonCount"   : EXON,
        "IntronCount" : INTRON
    }
    
    if label_column:
        dtype.update({label_column: np.str0})
        rename.update({label_column: LABEL})
        
    if verbose:
        logger.info('read gem file...')
          
    # using python implemented datatable: github.com/h2oai/datatable
    if isinstance(gem, str):
        gem = pd.read_csv(
            gem,
            header=0, sep=sep, quotechar='"', 
            dtype=dtype, comment="#"
            ).rename(columns=rename)
    elif isinstance(gem, pd.DataFrame):
        gem = gem.astype(dtype)
       
    gem.drop_duplicates(subset=['geneID', "x", "y"], inplace=True)
    props = None
      
    if verbose: 
        logger.info('get bin index...') # TODO it may has other tags like batch
    if label_column is not None:   
        bin_size = 1
        bin_type = 'cellbin'
        # df = df[df['label'] > 0]   
        if verbose:    
            logger.info('caclulate cell bin contour...')
            
        if n_workers > 1:
            pandarallel.initialize(
                progress_bar=progress_bar, nb_workers=n_workers)    
            props = pd.DataFrame(
                gem.groupby(LABEL).parallel_apply(get_points_convex))
        else:
            props = gem.groupby(LABEL).apply(get_points_convex)
    else:    
        if bin_size > 0:
            gem[['x', 'y']] = bin_indices(
                gem[['x', 'y']].values, np.array([0, 0]), bin_size)
            gem[LABEL] = (
                gem['x'].astype(np.str0) + '-' + gem['y'].astype(np.str0))
        else:
            raise ValueError('bin_size must be greater than 0')
        bin_type = f'bin{bin_size}'

    cell_lst = sorted(gem[LABEL].unique())
    gene_lst = sorted(gem[GENEID].unique())
    
    cell_dict = dict(zip(cell_lst, range(len(cell_lst))))
    gene_dict = dict(zip(gene_lst, range(len(gene_lst))))

    rows = gem[LABEL].map(cell_dict).astype(np.int32).values
    cols = gem[GENEID].map(gene_dict).astype(np.int32).values

    # save as sparse matrix
    shape = (len(cell_lst), len(gene_lst))
    exp_mtx = csr_matrix(
        (gem[COUNT], (rows, cols)), shape=shape)

    layers = {}
    layers['counts'] = exp_mtx.copy()
    
    if EXON in gem.columns:
        layers['spliced'] = csr_matrix(
            (gem[EXON], (rows, cols)), shape=shape)

    if INTRON in gem.columns:
        layers['unspliced'] = csr_matrix(
            (gem[INTRON].values, (rows, cols)), shape=shape)
        
    obs = pd.DataFrame(index=cell_lst)
    var = pd.DataFrame(index=gene_lst)
    
    if verbose:
        logger.info('initialize AnnData object')
    adata = AnnData(X=exp_mtx, obs=obs, var=var, layers=layers)
    
    #! If we centroid the points per bins here 
    #! the distance between two bins is bin_size not 1
    if props is not None:
        adata.obs = props.loc[adata.obs_names, :]
        pos = adata.obs[['center_x', 'center_y']].values
    else:
        pos = np.array([x.split('-') for x in cell_lst], dtype=np.uint32)
    
    x1, y1 = pos.min(axis=0)
    x2, y2 = pos.max(axis=0)
    
    adata.obsm['spatial'] = pos
    adata.obs[['x', 'y']] = pos
    sample_info = dict(
        bin_type = bin_type,
        sample_name = sample if sample else None,
        bin1_num = len(gem),
        unit = f'{bin_size * 0.5} um',
        xlim = [x1, x2],
        ylim = [y1, y2],
        width = x2 - x1 + 1,
        height = y2 - y1 + 1
    )
    
    adata.obs['n_counts'] = np.sum(adata.X, axis=1).A1
    adata.obs['n_genes'] = np.sum(adata.X>0,axis=1)
    
    register(adata, sample_info=sample_info)
    return adata


def _is_square_bin(gef):
    return 'geneExp/bin1/expression' in gef
    
def _is_cell_bin(gef):
    return 'cellBin' in gef

def _gef_type(gef):
    if _is_square_bin(gef):
        return 'square'
    elif _is_cell_bin(gef):
        return 'cell'
    else:
        raise ValueError('unknown gef type')

def _contains_exon(gef):
    return 'cellBin/geneExpExon' in gef

# TODO read_BGI_gef ?
# ref: spatialdata-io
def read_gef(
    gef_file,
    bin_type: Optional[str] = None,
    bin_size: Optional[int] = None, 
    tissue_mask: str = None, # TODO tissue mask image
    sample=None):
    """ read BGI gef file and return anndata object """
    
    logger.info('read gef file...')
    gef = h5py.File(gef_file, 'r')
    bin_type = _gef_type(gef)
    
    if bin_type == 'square':
        # raise NotImplementedError('square bin is not supported yet')
        if bin_size is None:
            bin_size = 1
        
        ALL_BINS = gef['geneExp'].keys()
        if bin_size in ALL_BINS:
            arr = gef['geneExp'][f'bin{bin_size}']['gene'][:]
            var = pd.DataFrame(arr)
            var['geneName'] = var['geneName'].str.decode("utf-8")
            
            if 'geneID' in var.columns:
                var['geneID'] = var['geneID'].str.decode("utf-8")
            var.set_index('geneName', inplace=True)

            # gene info
            arr = gef['geneExp'][f'bin{bin_size}']['expression'][:]
            gem = pd.DataFrame(arr)
            gem[GENEID] = [
                name
                for _, (name, count) in var[['geneName', 'count']].iterrows()
                for _ in range(count)
            ]
            gem[EXON] = gef['geneExp'][f'bin{bin_size}']['exon'][:]
            return read_gem(
                gem, bin_size=bin_size, sample=sample)
            
        else:
            raise NotImplementedError(
                'auto calculate bin is not supported yet')

    elif bin_type == 'cell':
        bin_size = 1
        obs = pd.DataFrame(
            gef['cellBin']['cell'][:],
            columns=[
                'id',
                'x',
                'y',
                'offset',
                'geneCount',
                'expCount',
                'dnbCount',
                'area',
                'cellTypeID',
                'clusterID']
            )
        
        var = pd.DataFrame(
            gef['cellBin']['gene'][:],
            columns=[
                'geneName',
                'offset',
                'cellCount',
                'expCount',
                'maxMIDcount']
            )
        
        drop = ['offset', 'cellTypeID', 'dnbCount']
        obs.drop(columns=drop, inplace=True)
        rename_obs = {
            'geneCount': 'n_genes',
            'expCount': 'n_counts',
            'clusterID': 'clusters'
        }
        obs.rename(columns=rename_obs, inplace=True)
        
        n_genes = len(var)
        n_cells = len(obs)
        obs['id'] = obs['id'].astype(np.str0)
        var['geneName'] = var['geneName'].str.decode("utf-8")
        obs.set_index('id', inplace=True)
        var.set_index('geneName', inplace=True)

        geos = []
        arr = gef['cellBin']['cellBorder'][:]
        pos = obs[['x', 'y']].values
        for i in range(arr.shape[0]):
            poly = arr[i, :, :]
            geo = Polygon(poly[poly[:, 0] < 32767] + pos[i])
            geos.append(str(geo))
        obs['contour'] = geos
        
        cols = gef['cellBin']['cellExp']['geneID']
        count = np.array(gef['cellBin']['cellExp']['count'])
        gene_counts = np.array(gef['cellBin']['cell']['geneCount'])
        exp_len = cols.shape[0]
        rows = np.zeros((exp_len, ))

        exp_index = 0
        for i in range(gene_counts.shape[0]):
            for _ in range(gene_counts[i]):
                rows[exp_index] = i
                exp_index += 1
        
        layers = {}
        exp_matrix = csr_matrix(
            (count, (rows, cols)), 
            shape=(n_cells, n_genes), 
            dtype=np.float32
        )
        layers['counts'] = exp_matrix.copy()
        
        if _contains_exon(gef):
            exon = gef['cellBin']['geneExpExon'][:]
            exon_matrix = csr_matrix(
                (exon, (rows, cols)), 
                shape=(n_cells, n_genes), 
                dtype=np.float32
            )
            layers['spiced'] = exon_matrix
        
        x1, y1 = pos.min(axis=0)
        x2, y2 = pos.max(axis=0)
        adata = AnnData(X=exp_matrix, obs=obs, var=var)
        adata.obsm['spatial'] = pos
        sample_info = dict(
            bin_type = bin_type,
            sample_name = sample if sample else None,
            xlim = [x1, x2],
            ylim = [y1, y2],
            width = x2 - x1 + 1,
            height = y2 - y1 + 1
        )
        
        register(adata, sample_info=sample_info)
        gef.close()
        
        return adata


def _check_mtx(files, prefix=''):
    f1 = f'{prefix}matrix'
    f2 = f'{prefix}spliced'
    f3 = f'{prefix}unspliced'
    
    files = [
        i for i in files if 
        f1 in i.lower() or
        f2 in i.lower() or
        f3 in i.lower()]

    return files

        
def read_c4_mtx(
    file_path: str,
    prefix: Optional[str] = None,
    dtype = np.float32, 
    transpose: bool = True,
    verbose: bool = True,
) -> AnnData:
    """
    Read BGI C4 platform single cell data.

    Parameters
    ----------
    file path
        The filepath.
    dtype
        Numpy data type.
        
    Returns
    -------
    Anndata
        anndata object
        
    Examples
    --------
    >>> adata = read_C4_mtx('path/with/barcode_mtx_feature')
    """
    
    path = Path(file_path)
    prefix = '' if prefix is None else prefix.lower()
    # could be rewritten accounting for dtype to be more performant
    files = listdir(path)
    
    # for .mtx format
    from scipy.io import mmread
    mtx_file = _check_mtx(files, prefix)
    
    layers = None
    if len(mtx_file) == 0:
        raise ValueError('No matrix file found')
    elif len(mtx_file) == 1:
        X = mmread(path.joinpath(mtx_file[0])).astype(dtype)
    elif len(mtx_file) == 2:
        if verbose:
            print('2 matrix files founded, '
                  'automatically detect spliced and unspliced')
        try:
            s1 = [i for i in mtx_file if 'unspliced' not in i.lower()][0]
            s2 = [i for i in mtx_file if 'unspliced' in i.lower()][0]
            X1 = mmread(path.joinpath(s1)).astype(dtype)
            X2 = mmread(path.joinpath(s2)).astype(dtype)
            X = X1 + X2
            if transpose:
                X1 = csr_matrix(X1.T)
                X2 = csr_matrix(X2.T)
            layers = {'spliced': X1, 'unspliced': X2}
        except IndexError:
            raise FileNotFoundError('No spliced or unspliced matrix found')
    else:
        raise ValueError('Multiple matrix files found')

    barcode_file =  [i for i in files if f'{prefix}barcodes' in i.lower()]
    gene_file = [
        i for i in files if  
        f'{prefix}features' in i.lower() or 
        f'{prefix}genes' in i.lower()
    ]
    
    if any([len(f) > 1 for f in [barcode_file, gene_file]]):
        raise ValueError('Multiple files found')
    
    # initialize anndata
    X = csr_matrix(X.T) if transpose else csr_matrix(X)
    var = pd.read_csv(path / gene_file[0], sep='\t', header=None)

    if var.shape[1] >= 3:
        var = var.iloc[:, :3]
        var.columns = ['geneID', 'geneName', 'featureType']
    elif var.shape[1] == 2:
        var.columns = ['geneID', 'geneName']
    else:
        var.columns = ['geneName']

    var = var.set_index('geneName')
        

    obs = pd.read_csv(path.joinpath(barcode_file[0]), 
                      header=None, names=['cell'], 
                      index_col=0, sep='\t')
    
    adata = AnnData(X, obs=obs, var=var, dtype=dtype, layers=layers)
    adata.layers['counts'] = adata.X.copy()
    
    return adata


def export_DGE_table(
    adata: AnnData, 
    key:str = 'clusters', 
    top_n: int = 20, 
    save_path: Optional[str] = None
    ):
    # TODO: scanpy do not caculate pts with default param, catch this error

    columns_1 = ['names', 'scores', 'pvals',
                 'pvals_adj', 'logfoldchanges']
    columns_2 = ['pts', 'pts_rest']

    with pd.ExcelWriter(r'DGE_table.xlsx') as writer:
        for i in np.unique(adata.obs[key]):
            data_1 = [[a[i] for a in adata.uns['rank_genes_groups'][column][:top_n]]
                      for column in columns_1]
            gene_names = data_1[0]
            data_2 = [adata.uns['rank_genes_groups'][column].loc[gene_names, i].values
                      for column in columns_2]

            columns = columns_1 + columns_2
            data = data_1 + data_2

            df = pd.DataFrame(dict(zip(columns, data)))
            df.to_excel(writer, sheet_name=i, index=False)


# Preserve the spelling used in CNCC_preprocessing.ipynb.
read_C4_mtx = read_c4_mtx
