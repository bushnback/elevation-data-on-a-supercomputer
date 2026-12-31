# Elevation data on a supercomputer

What is the best way to work with a very large elevation file on a supercomputer?

This was the final project for a Big Data Analytics course at Arcada in 2025, done with a fellow student. We took a 45 GB elevation map of Australia, 122,400 x 147,600 points or about 18 billion in total, and compared five ways of loading it and calculating its lowest, highest and mean elevation. The tests ran on Puhti, a supercomputer at CSC in Finland.

## The five tests

| Test | Loading | Calculating |
| --- | --- | --- |
| 1 | Whole file into memory with Numpy | Numpy, one step at a time |
| 2 | Whole file into memory, then converted to Dask | Dask in parallel, kept in memory |
| 3 | Lazy loading with rioxarray | Dask in parallel, kept in memory |
| 4 | As test 2 | Dask in parallel, in chunks |
| 5 | As test 3 | Dask in parallel, in chunks |

## What we found

These are the results from our report:

- Calculating the statistics with Dask was 10-20% faster than with Numpy.
- Lazy loading with rioxarray used about 30% of the memory that Numpy did, but it was slow. The likely reason is disk speed, because we didn't use the fast local NVMe disks.
- Our early jobs were killed for running out of memory because calculations made copies of the array. Changing the array in place fixed that.
- Memory and processor cores were often over-allocated, so there is still a lot of room to improve.

The output of three runs is in `logs/`. Some of the test logs may be missing, and timings vary a lot from run to run, so these logs don't match the results above exactly. Treat the report's numbers as the final ones.

## Folders

- `src/`: the benchmark script
- `jobs/`: the job settings for the supercomputer
- `logs/`: output from three runs

## Running it

1. Download the 1 second SRTM Hydrologically Enforced Digital Elevation Model (DEM-H) from [Geoscience Australia](https://pid.geoscience.gov.au/dataset/ga/72759).
2. `pip install -r requirements.txt`
3. Set `DEM_PATH` to the `.tif` file.
4. Run `python src/dem_benchmark.py tests`. The other options are `info`, `mean` and `cities`.

The tests that load the whole file need well over 100 GB of memory. `jobs/puhti_job.sh` has the job settings we used on Puhti.

This is course code, kept as it was apart from a small tidy-up. The tidied version hasn't been run again on the full file.
