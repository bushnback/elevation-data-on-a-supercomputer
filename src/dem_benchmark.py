# Install the packages first: pip install -r requirements.txt
# See the README for how to run the tests.

# These are the Libraries we need
import rasterio
import numpy as np
import time
import psutil
import dask.array as da
import rioxarray
import sys
import logging
import os
import requests
from typing import Tuple, Optional


# This is the path to the DEM file. Change it as needed. 
# Good to move it to local NVMe drive on the node for fast read. 
dem_path = os.environ.get("DEM_PATH", "srtm-1sec-demh-v1-COG.tif")

# This is a timer function that can be used to time the execution of a function
#to use it just put @timeit above the function you want to run
def timeit(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"{func.__name__} took {end - start:.2f} seconds")
        return result
    return wrapper

# This function is used to measure memory usage in GB
def print_memory_usage(stage=""):
    mem = psutil.virtual_memory()
    print(f"Memory usage {stage}: {mem.used / (1024 ** 3):.2f} GB")

# This function is used to analyse the info and metadata of the file
@timeit
def dem_info(dem_path):
    print("\nRunning Dem_info function")
    with rasterio.open(dem_path) as dataset:
        shape = dataset.shape
        print(f"The file path is: {dem_path}")
        print(f"This is the shape of the dem file is: {shape}")
        print(f"There are {shape[0] * shape[1]} tiles in the file")
        print(f"Number of bands: {dataset.count}")
        print(f"This is the nodata value: {dataset.nodata}")
        print(f"This is the datatype: {dataset.dtypes}")
        print(f"This is the file metadata:\n{dataset.meta}")

# Load data to memory --> Option 1 - This function loads the array straight into memory without using dask. It needs about 120 gig
@timeit
def np_direct_load_dem_to_memory(dem_path, band=1, nodata_clean=True):
    print("\nStarting direct loading the data to memory (numpy array)")
    print_memory_usage("at start")
    with rasterio.open(dem_path) as dataset:
        transform = dataset.transform
        nodata_value = dataset.nodata  # Get NoData value from metadata
        numpy_array = dataset.read(band) # option to convert to 1nt16 out_dtype='int16' Remember to also convert nodata_value
        print("Numpy array loaded to memory")
        if nodata_clean:
            print_memory_usage("before clean")
            if nodata_value is not None:
                numpy_array = clean_array(numpy_array, nodata_value)
            else:
                print("No nodata value")
    print_memory_usage("at end")
    return numpy_array, transform

# Load data to memory --> Option 2 - Load with Dask. Only switch to the static chunks if loading the data hits memory limits

CHUNKS_SMALL = (4096, 4096) # The data is first loaded into a numpy array so without using chunking we blow out the memory
CHUNKS_MEDIUM = (8192, 8192)
CHUNKS_LARGE = (16384, 16384)

@timeit
def dask_load_dem_to_memory(dem_path, band=1, chunks=CHUNKS_MEDIUM, nodata_clean=True, lazy_load=False): # Lazy loading only can happen when nodata_clean is False
    print("\nStarting loading the data to memory with Dask")
    print_memory_usage("start")
    with rasterio.open(dem_path) as dataset:
        transform = dataset.transform
        nodata_value = dataset.nodata  # Get NoData value from metadata
        if nodata_clean: # if cleaning nodata values to nan is true (needed for calculating min, max mean function)
            print("Starting to load data to Numpy array in memory")
            numpy_array = dataset.read(band)
            print("Numpy array loaded to memory")
            print_memory_usage("before clean")
            if nodata_value is not None:
                numpy_array = clean_array(numpy_array, nodata_value)
                print("Converting Numpy Array to Dask Array")
                dem_da_array = da.from_array(numpy_array,chunks=chunks)  # Not sure if we are making life difficult by loading full array in numpy before convering but Dask arrays are immutable so canot clean them beforehand. 
                return dem_da_array, transform
            else:
                print("No nodata value. Array not cleaned")
                dem_da_array = da.from_array(numpy_array,chunks=chunks)
                return dem_da_array
        else:
            if not lazy_load:
                dem_da_array = da.from_array(dataset.read(band),chunks=chunks) # This loads the numpy array and then converts it to a dask array. Full loading of array into memory
            else: # we lazy load using hardly any memory
                print("starting Lazy Loading")
                chunk_dict = {"y": chunks[0], "x": chunks[1]}
                dem = rioxarray.open_rasterio(dem_path, masked=True, chunks=chunk_dict)
                if "band" in dem.coords:
                    dem = dem.sel(band=band)
                transform = dem.rio.transform()
                dem_da_array = dem.data  
            
            return dem_da_array, transform
    print_memory_usage("end")
    
# Adding a function here to clean the array. Gets called by Data loading functions
@timeit
def clean_array(numpy_array, nodata_value):
    
    if isinstance(numpy_array, np.ndarray):  # our numpy array case
        print("Starting to clean numpy array")
        numpy_array[numpy_array == nodata_value] = np.nan
        print("Finished cleaning numpy array")
        return numpy_array

    else:
        print("Not numpy array")
        return numpy_array

# Reduce the array size. Only works for numpy arrays. THIS CODE HAS ISSUES because it duplicates the array even if we set copy to False.
@timeit
def reduce_to_float16(array):
    print("\nStarting Float16 conversion")
    print_memory_usage("before float16 conversion")
    array = np.array(array, dtype=np.float16, copy=False)
    print_memory_usage("after float16 conversion")
    return array

# Numpy Serial Min, Max Mean. This function is called to run the min, max, mean on the array without parallelization
@timeit
def np_dem_stats(array):
    print("\nCalculating Min Max and Mean on numpy array (Serial)")
    print_memory_usage("before calculating statistics. Starting now on Min, Max")
    max_val = np.nanmax(array)   #Important that these are sequential and not execited at the same time or they blow out memory.
    min_val = np.nanmin(array)
    print_memory_usage("after calculating Max and Min")
    mean_val = np.nanmean(array) # This one probably uses more memory so calculating it last
    print_memory_usage("after calculating Mean")
    print(f"Mean: {mean_val:.2f}, Max: {max_val:.2f}, Min: {min_val:.2f}")
    return max_val, min_val

# DASK Min Max Mean. This function is called to run the min, max, mean on the array. We use i.e. nanmax to ignore nan values
@timeit
def dask_dem_stats(array, persisted=True):
    print("\nCalculating Min Max and Mean with Dask (Parallel processing yay!!)")

    if persisted:
        persisted_array = array.persist() #This is needed or Dask throws up multiple arrays...
    else:
        print("Proceeding without persisted array")
        persisted_array = array
    mean_val, max_val, min_val = da.compute(
        da.nanmean(persisted_array), 
        da.nanmax(persisted_array),   # Code here executes at the same time so multithreading. Uses same array. 
        da.nanmin(persisted_array)
        )
    print(f"Mean: {mean_val:.2f}, Max: {max_val:.2f}, Min: {min_val:.2f}")
    return max_val, min_val

#These two functions compare the performance of Numpy against a python for loop. 
# Elevation should be greater than 0 and no cleaning needed.
# This took so long to execute I added some status update to see it has not hung
@timeit
def python_min_elevation_mean(array, min_elevation):
    print(f"\nCalculating Mean above {min_elevation} elevation using Python for loop on Numpy array.")
    print_memory_usage("before calculating mean")
    
    total = 0.0
    count = 0
    total_elements = len(array.flat)
    
    for i, value in enumerate(array.flat):
        if (i + 1) % 1_000_000_000 == 0: # Print progress every billion iterations
            print(f"Processed {i + 1:,} of {total_elements:,} elements ({((i + 1)/total_elements)*100:.1f}%)")
            
        if value >= min_elevation:
            total += value
            count += 1
    try:
        result = total / count if count > 0 else 0.0
    except ZeroDivisionError:
        print(f"Warning: No values found above minimum elevation of {min_elevation}")
        result = 0.0    
    print_memory_usage("after calculating mean")
    print(f"Mean elevation above {min_elevation} (loop): {result}")
    return result

@timeit
def numpy_min_elevation_mean(array, min_elevation):
    print(f"\nCalculating Mean above {min_elevation} elevation using Numpy.")
    print_memory_usage("before calculating mean")
    filtered = array[array >= min_elevation]
    result = np.mean(filtered) if filtered.size > 0 else 0.0
    print_memory_usage("after calculating mean")
    print(f"Mean elevation above {min_elevation} (numpy): {result}")
    return result

# DASK Mean above specified elevation (this calculation uses the settings notata_clean=False because the cleaning is not needed as we ignore the no_data value anyway because it will most likely be below the threshold of min_elevation so get masked anyway)
@timeit
def dask_min_elevation_mean(array, min_elevation):
    print(f"\nCalculating Mean above {min_elevation} elevation using Dask.")
    print_memory_usage("before calculating mean")
    filtered_array = da.where(array >= min_elevation, array, np.nan)
    mean_value = da.nanmean(filtered_array)
    result = mean_value.compute()
    print(f"Mean elevation above {min_elevation}:", result)
    print_memory_usage("after calculating mean")
    return result

#This runs a side by side comparison of:
# 1. Python for loop
# 2. Numpy function
# 3. Numpy to dask conversion then Dask mean evaluation
# 4. Full Lazy load Dask
@timeit
def performance_test_mean():
    print("Starting performance test on mean (4 tests)")
    min_elevation = 0.5

    dem_da_array_lazy, _ = dask_load_dem_to_memory(dem_path, nodata_clean=False, lazy_load=True)
    dask_min_elevation_mean(dem_da_array_lazy, min_elevation)
    print("(1 of 4 completed)")
    dem_da_array, _ = dask_load_dem_to_memory(dem_path, nodata_clean=False, lazy_load=False)
    dask_min_elevation_mean(dem_da_array, min_elevation)
    print("(2 of 4 completed)")
    numpy_array, _ = np_direct_load_dem_to_memory(dem_path, nodata_clean=False)
    numpy_min_elevation_mean(numpy_array, min_elevation)
    print("(3 of 4 completed)")
    python_min_elevation_mean(numpy_array, min_elevation)
    print("4 of 4. Execution completed")


# This function calculates min and max on the dataset and returns the coordinates
@timeit
def grab_max_min_values_and_Coordinates(array, transform):
    print(f"\nGrabbing Min Max coordinates.")
    # Find indices of max and min values using Dask
    print_memory_usage("before fetching coordinates")
    if isinstance(array, np.ndarray):
        print("Using numpy methods")
        max_value = np.nanmax(array)  
        print_memory_usage("after nanmax")
        min_value = np.nanmin(array) 
        print_memory_usage("after nanmin") 
        print("Now starting to calculate nanargmin/max. This is where memory usage increases.") 
        max_index = np.nanargmax(array)
        print_memory_usage("after nanargmax")
        min_index = np.nanargmin(array)
        print_memory_usage("after nanargmin")
    else: #doing this for Dask array
        print("Using dask methods with additional masked array")
        max_value, min_value = da.compute(da.nanmax(array),da.nanmin(array))    
        masked_array = da.where(da.isnan(array), 0, array) # This is needed because the nan values break the argmin argmax because unlike numpy there is no nanargmax etc.
        max_index, min_index = da.compute(da.argmax(masked_array),da.argmin(masked_array))

    print_memory_usage("before calculating coordinates")
    max_array_coordinates, max_latlon_coords = value_to_Lat_Lon(array, max_index, transform)
    min_array_coordinates, min_latlon_coords = value_to_Lat_Lon(array, min_index, transform)
    print_memory_usage("after calculating coordinates")

    print(f"Max Value: {max_value}")
    print(f"Max Array Coordinates: {max_array_coordinates}")  # No formatting for array indices
    print(f"Max Lon and Lat coordinates: ({max_latlon_coords[0]:.6f}, {max_latlon_coords[1]:.6f})")  # Formatting for lat/lon
    print(f"Min Value: {min_value}")
    print(f"Min Array Coordinates: {min_array_coordinates}")  # No formatting for array indices
    print(f"Min Lon and Lat coordinates: ({min_latlon_coords[0]:.6f}, {min_latlon_coords[1]:.6f})")  # Formatting for lat/lon

    print_memory_usage("After fetching coordinates")

@timeit
def value_to_Lat_Lon(array, index, transform):
    # Convert the flattened index to multi-dimensional coordinates
    print("Putting index back to 2D and grabbing coordinates")
    array_coordinates = np.unravel_index(index, array.shape)

    # Convert array coordinates to latitude and longitude
    print("Converting to LAT and LON Coordinates")
    latlon_coords = rasterio.transform.xy(transform, array_coordinates[0], array_coordinates[1])

    return array_coordinates, latlon_coords

# This is a function to lazy load just a window of the geotiff based on LAT LON coordinates (Top Left, Bottom Right)
@timeit
def dask_lazy_load_window_bbox(dem_path, topleft_lon, topleft_lat, bottomright_lon, bottomright_lat):
    # Create bbox in the correct order: (minx, miny, maxx, maxy)
    bbox = (
        min(topleft_lon, bottomright_lon),
        min(topleft_lat, bottomright_lat),
        max(topleft_lon, bottomright_lon),
        max(topleft_lat, bottomright_lat)
    )

    # Open the DEM
    dem = rioxarray.open_rasterio(dem_path, chunks="auto", masked=True)

    # Reproject if needed
    if dem.rio.crs.to_epsg() != 4326:
        dem = dem.rio.reproject("EPSG:4326")

    # Clip the DEM to the bbox
    dem_window = dem.rio.clip_box(*bbox)    

    # Get the transform of the clipped window
    window_transform = dem_window.rio.transform()
    
    return dem_window, window_transform

def run_windowed_bbox():
    # Note: Make sure dem_path is defined
    dem_da_array, transform = dask_lazy_load_window_bbox(
        dem_path, 
        150.2500, -33.6000,  # topleft
        150.4000, -33.7500   # bottomright
    )
    dask_dem_stats(dem_da_array, persisted=False)


def get_city_coordinates(city_name: str) -> Optional[Tuple[float, float, float, float]]:
    """
    Get the bounding box coordinates for a city using OpenStreetMap Nominatim API.
    Returns (topleft_lon, topleft_lat, bottomright_lon, bottomright_lat) or None if city not found.
    """
    time.sleep(1)  # Respect API usage guidelines
    
    base_url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": city_name,
        "format": "json",
        "featuretype": "city",
        "limit": 1
    }
    headers = {"User-Agent": "PythonGeocoding/1.0"}
    
    try:
        response = requests.get(base_url, params=params, headers=headers)
        response.raise_for_status()
        results = response.json()
        
        if not results:
            print(f"City '{city_name}' not found")
            return None
            
        # Extract the bounding box coordinates [south, north, west, east]
        south, north, west, east = map(float, results[0]["boundingbox"])
        
        # Return as (topleft_lon, topleft_lat, bottomright_lon, bottomright_lat)
        return (west, north, east, south)
        
    except requests.exceptions.RequestException as e:
        print(f"Error fetching coordinates: {e}")
        return None

def run_windowed_bbox_for_city(city_name: str, dem_path: str):
    """
    Process DEM data for a specific city.
    """
    coords = get_city_coordinates(city_name)
    if coords:
        print(f"\nProcessing DEM for {city_name}")
        print(f"Using bounding box coordinates: {coords}")
        dem_da_array, transform = dask_lazy_load_window_bbox(dem_path, *coords)
        dask_dem_stats(dem_da_array, persisted=False)
    else:
        print("Could not process DEM for the specified city")

def find_cities():
    cities = ["Sydney","Brisbane","Perth","Darwin","Canberra"]
    for city in cities:
        run_windowed_bbox_for_city(city, dem_path)


# This function takes a lon and lat as arguments and returns the elevation at that point
def get_elevation(dem_path, lon, lat):
    """Get elevation value at a specific point"""
    with rasterio.open(dem_path) as dem:
        # Sample the raster at our point
        value = list(dem.sample([(lon, lat)]))[0][0]
        return value

def find_elevation():
    elevation = get_elevation(dem_path, 151.2093, -33.8688)
    print(f"Elevation: {elevation:.2f} meters")


@timeit
def performance_test_1():
    # 1.File loading to memory using numpy (Serial) with setting nodata value to NaN (nodata_clean=True)
    # 2.Running Numpy statistics
    # Note: The function to calculate the mean blows the memory out to 150 - 160 GB 
    print("\nRunning performance test 1")
    numpy_array, _ = np_direct_load_dem_to_memory(dem_path, nodata_clean=True)
    np_dem_stats(numpy_array)

@timeit
def performance_test_2():
    # 1.File loading to memory using numpy (Serial, Parallel) then converted to Dask array
    #   with setting nodata value to NaN (nodata_clean=True)
    # 2.Running Dask statistics
    # Note 1: There is the option to change the chunk sizes but in practice it does not have a big impact on performance
    # Note 2: When calculating the statistics we use the dask command to persist with memory. 
    #          This means the whole array sits in memory and can be used in parallel. 
    #          It performs better than dask throwing up multiple chunked arrays.
    # Note 3: Errors are sometimes thrown that a Dask array chunk has all NaN values. It doesn't affect execution
              # there is just no number to share when the worker comes back
    print("\nRunning performance test 2")
    dem_da_array, _ = dask_load_dem_to_memory(dem_path, nodata_clean=True)
    dask_dem_stats(dem_da_array)

@timeit
def performance_test_3():
    # 1.We use Dask Lazy loading File loading to memory (Chunked, parallel)
    #   with setting nodata value to NaN (nodata_clean=False) and Lazy load true (lazy_load=True)
    # 2.Running Dask statistics
    # Note1: With the lazy loading the loading of the array initially is completely deffered until it is called later.
    # Note2: Cleaning the array is not possible in this mode as Dask arrays are immutable. 
    #        If we needed to clean we would need to throw up another copy. This copy clean method has not been tested
    #        The side effect of this is that the min value will be the nodata value 
    # Note3: There is a warning that comes on because of trying to do calculation on the lowest float value
             # (RuntimeWarning: overflow encountered in reduce return)
    print("\nRunning performance test 3")
    dem_da_array, _ = dask_load_dem_to_memory(dem_path, nodata_clean=False, lazy_load=True)
    dask_dem_stats(dem_da_array)

@timeit
def performance_test_4():  # This is the same test as test 2 but with persisted set to False on dask_dem_stats()
    # 1.File loading to memory using numpy (Serial, Parallel) then converted to Dask array
    #   with setting nodata value to NaN (nodata_clean=True)
    # 2.Running Dask statistics
    # Note 1: There is the option to change the chunk sizes but in practice it does not have a big impact on performance
    # Note 2: Testing here Persist set to False on the dask dem statistics
    print("\nRunning performance test 4")
    dem_da_array, _ = dask_load_dem_to_memory(dem_path, nodata_clean=True)
    dask_dem_stats(dem_da_array, persisted=False)

@timeit
def performance_test_5(): # Same as test 3 but with persisted set to False on dask_dem_stats()
    # 1.We use Dask Lazy loading File loading to memory (Chunked, parallel)
    #   with setting nodata value to NaN (nodata_clean=False) and Lazy load true (lazy_load=True)
    # 2.Running Dask statistics
    # Note1: With the lazy loading the loading of the array initially is completely deffered until it is called later.
    # Note2: Cleaning the array is not possible in this mode as Dask arrays are immutable. 
    #        If we needed to clean we would need to throw up another copy. This copy clean method has not been tested
    #        The side effect of this is that the min value will be the nodata value 
    # Note3: There is a warning that comes on because of trying to do calculation on the lowest float value
             # (RuntimeWarning: overflow encountered in reduce return)
    print("\nRunning performance test 5")
    dem_da_array, _ = dask_load_dem_to_memory(dem_path, nodata_clean=False, lazy_load=True)
    dask_dem_stats(dem_da_array, persisted=False)

# Using this to collect print statements in a log file while also printing them in the terminal
class Tee:
    """Redirects print statements to both the terminal and a log file."""
    def __init__(self, file):
        self.terminal = sys.stdout  # Keep reference to the terminal
        self.log = file

    def write(self, message):
        self.terminal.write(message)  # Print to terminal
        self.terminal.flush()  # Ensure immediate output
        self.log.write(message)  # Write to log file
        self.log.flush()  # Ensure immediate write to file

    def flush(self):
        self.terminal.flush()
        self.log.flush()

@timeit
def run_performance_tests():
    """Runs all performance tests and logs output to both the terminal and a file."""
    file_name = "dem_script.log"

    # Set up logging (keeps error messages logged properly)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(file_name, mode="w"),  # Write to log file. Overwrites
            logging.StreamHandler(sys.stdout)  # Print to terminal
        ],
        force=True  # Ensures previous log settings don't interfere
    )

    # Open log file and redirect print output
    with open(file_name, "a") as log_file:
        sys.stdout = Tee(log_file)  # Capture print statements
        sys.stderr = Tee(log_file)  # Capture errors too

        print("\n--- New Performance Test Run ---")
        print("Running performance tests...")

        try:
            performance_test_1()
            performance_test_2()
            performance_test_3()
            performance_test_4()  # Doing the statistics the Dask way
            performance_test_5()  # Doing everything the Dask way
            print("Performance tests completed successfully.")
        except Exception as e:
            print(f"Error during tests: {e}")
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__  # Stop writing to the log before it closes


COMMANDS = {
    "info": lambda: dem_info(dem_path),         # Size, data type and metadata of the file
    "tests": run_performance_tests,             # The five tests from the report
    "mean": performance_test_mean,              # Python loop against Numpy and Dask. The loop is very slow
    "cities": find_cities,                      # Statistics for a window around five cities
}

if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in COMMANDS:
        sys.exit("Usage: python src/dem_benchmark.py [" + " | ".join(COMMANDS) + "]")
    COMMANDS[command]()
