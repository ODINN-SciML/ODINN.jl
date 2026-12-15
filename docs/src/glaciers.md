# Glaciers

## Glacier types

Glaciers in `ODINN.jl` are represented by a `Glacier` type. Each glacier has its related `Climate` type. Since `ODINN.jl` supports different types of simulations, we offer the possibility to work on 1D (i.e. flowline), 2D (e.g. SIA) or even 3D (not yet implemented, e.g. Full Stokes). For now, all the simulations are workflows are focused on a 2D Shallow Ice Approximation (SIA).

```@docs
Sleipnir.Glacier2D{F <: AbstractFloat, I <: Integer}
Sleipnir.Glacier2D()
```

## Climate

Every glacier has its associated climate, following the same spatial representation (e.g. 2D). These are also retrieved using OGGM, and different types of climate can be used. By default we provide W5E5, which is downscaled (for now using very simple methods) to the glacier grid.

```@docs
Sleipnir.Climate2D
```

### Climate data

In ODINN we can leverage all the climate datasets available through OGGM. For more details, please check the [OGGM documentation regarding that](https://docs.oggm.org/en/stable/climate-data.html).

The main climate data supported include:

  - [W5E5](https://docs.oggm.org/en/stable/climate-data.html#w5e5)
  - [CRU](https://docs.oggm.org/en/stable/climate-data.html#cru)
  - [ERA5 and CERA-20C](https://docs.oggm.org/en/stable/climate-data.html#era5-and-cera-20c)
  - [HISTALP](https://docs.oggm.org/en/stable/climate-data.html#histalp)
  - Any other climate dataset. It is fairly easy to add climate datasets into OGGM.

## Observations

Besides its climate, a glacier carries the observations that an inversion can use. Each one has its date, and `observations(glacier)` lists them all in time (see [Observations and time windows](@ref)).

  - **Ice thickness** (`glacier.thicknessData`): the dated GlaThiDa campaigns, one grid per campaign, with the uncertainty of each cell, merged with the observations of the `thickness_obs` folder of the glacier when it has one (see [Your own glacier ice thickness observations](@ref)). They are attached with `use_glathida_data = true` in `SimulationParameters`.
  - **Ice surface velocity** (`glacier.velocityData`): the velocity maps of Millan et al. (2022), with `use_velocities = true`. The sign of `vy` is the one of the model velocity `Vy` (the map has a north-up grid, so ODINN flips it), so that velocity losses with `component = :xy` compare the same quantity. When the error bands of the map are in the preprocessed data, the velocity losses use them as uncertainty.
  - **Surface elevation** (`glacier.surfaceData`): DEMs, each with its date and its uncertainty. Gungnir adds the DEM of OGGM (NASADEM, February 2000, for most glaciers) and the Copernicus DEM (TanDEM-X, 2011 to 2015, with the error map of the product).
  - **Elevation change** (`glacier.dhdtData`): the glacier-wide elevation change of Hugonnet et al. (2021).

Gungnir also saves the date of the RGI outline of the glacier, which `Sleipnir.outline_date` reads.

### Your own glacier ice thickness observations

A glacier often has more thickness measurements than GlaThiDa: ground radar maps, for example. If you have other sources of ice thickness data, any raster can become a thickness observation. Put the files in a `thickness_obs` folder inside the preprocessed folder of the glacier, next to `glathida_data.csv`, and add a file `index.csv` that lists them:

```
file,date,sigma,sigma_file,crs
gpr_2020.tif,2020-07-20,5.0,,
gpr_2011.tif,2011.55,10.0,err_2011.tif,EPSG:25831
```

Each line is one observation:

  - `file` is the raster, in any format that Rasters.jl can read (GeoTIFF for example). It does not need to be on the grid of the glacier.
  - `date` is an ISO date (`2020-07-20`) or a decimal year (`2011.55`).
  - `sigma` is the measurement error of the whole map, in metres.
  - `sigma_file` is optional: a raster with one error per cell, for observations that publish a pixel-wise error. Where the raster has no value, `sigma` is used.
  - `crs` is optional: the EPSG code of files that lost their projection tag (for example `EPSG:25831`). Files that carry their own projection do not need it. The `crs` of a line is shared by `file` and `sigma_file`: they normally come from the same campaign.

With `use_glathida_data = true`, the observations of the folder are moved onto the native grid of the glacier with bilinear resampling, and merged with the GlaThiDa campaigns into `thicknessData`, in chronological order. Each observation keeps its own date and its own uncertainty, so campaigns of several sources and qualities can live together. A glacier with observations in the folder but no GlaThiDa data is kept: its `thicknessData` holds the observations of the folder alone. A cell is measured where the raster has a finite and positive value; every other cell counts as not observed. The regridded maps are cached in `thickness_obs.h5` inside the folder, with a checksum of `index.csv`, the files it lists and the glacier grid. The cache is built again when any of them changes. All the listed files must exist: to remove an observation, delete its line from `index.csv`. Deleting `thickness_obs.h5` also builds the cache again.

Reading the observation files needs [ArchGDAL](https://github.com/JuliaGeo/ArchGDAL.jl), which is not a dependency of Sleipnir: add it to the environment of your project and load it with `import ArchGDAL` (`@everywhere import ArchGDAL` when multiprocessing is on, so that every worker loads it).

### Thickness products

The initial thickness of an inversion comes from a product: the consensus thickness of Farinotti et al. (2019) (`:Farinotti19`, the default) or the one of Millan et al. (2022) (`:Millan22`). Both have gaps inside the RGI outline, and the cells without a value are outside the outline of the inversion (see [Inversion of the bed](@ref)). Millan22 has no thickness where it has no velocity (8% to 21% of the cells in the two Alpine glaciers we checked). The consensus thickness has no value in 2 to 6% of the cells, along the rim, because its raster is shifted by about one cell from the RGI mask.

## Initializing glaciers and their climate

### Standard workflow

Glaciers are identified based on the [RGI](https://rgidata.org/) (Randolph Glacier Inventory) IDs. There are two options to create `Glacier` types containing information about a given glacier for a simulation:

  - If the glacier is available in the preprocessed directory hosted on the [ODINN Hugging Face dataset](https://huggingface.co/datasets/ODINN-SciML/ODINN_prepro), there is nothing to do: ODINN downloads the required data automatically at precompilation. The list of already processed glaciers can be obtained with `get_rgi_paths()`.
  - If that is not the case, you have to use `Gungnir` to download all the necessary data for those glaciers locally. This package retrieves data from ERA5 (accessible through the Copernicus Climate Data Store) and from OGGM for the glacier outlines. [Here](https://github.com/ODINN-SciML/Gungnir/blob/main/notebooks/Example.ipynb) you will find a notebook showing how to do so. Once you have a local directory containing the data, you can override where ODINN looks for preprocessed directories by creating an `Overrides.toml` which should be placed in `~/.julia/artifacts/Overrides.toml`. It must contain the UUID of Sleipnir together with the path to your custom preprocessed directory:

```
[f5e6c550-199f-11ee-3608-394420200519]
ODINN_prepro = "/path/to/custom/dir"
```

Similarly, you can overwrite the Hugonnet et al. (2021) dataset if you want to use your own version:

```
[f5e6c550-199f-11ee-3608-394420200519]
hugonnet21_dataset = "/path/to/custom/dir"
```

See [the artifacts documentation](https://pkgdocs.julialang.org/v1/artifacts/) for more information.

```@docs
Sleipnir.initialize_glaciers
```

### Custom glaciers

Alternatively, users can create their own glaciers without using the automated initialization method [`initialize_glaciers`](@ref Sleipnir.initialize_glaciers) by manually specifying the attributes.
An empty glacier object without a grid can be created by using `Glacier2D()`.
When a grid is needed (most of the use-cases beyond debugging), each of fields have to be specified in [`Glacier2D()`](@ref Sleipnir.Glacier2D()).
