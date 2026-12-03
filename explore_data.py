from pathlib import Path
import numpy as np


# ============================================================
# 1. FIND DATA FILES
# ============================================================

DATA_FOLDER = Path(__file__).parent / "ch2_sar_nrxl_20251106t201219233_d_cp_d18"


def find_files():
    print("\n" + "=" * 70)
    print("SEARCHING FOR DATA FILES")
    print("=" * 70)

    if not DATA_FOLDER.exists():
        print(f"ERROR: Folder not found:")
        print(DATA_FOLDER)
        return []

    files = []

    for file in DATA_FOLDER.rglob("*"):
        if file.is_file():
            files.append(file)

    print(f"\nFound {len(files)} files.")

    for i, file in enumerate(files, 1):
        print(f"{i}. {file.name}")
        print(f"   Path: {file}")
        print(f"   Size: {file.stat().st_size / (1024 * 1024):.2f} MB")

    return files


# ============================================================
# 2. CDF EXPLORATION
# ============================================================

def explore_cdf(file_path):

    try:
        import cdflib
    except ImportError:
        print("\ncdflib is not installed.")
        print("Run:")
        print("pip install cdflib")
        return

    print("\n" + "=" * 70)
    print("CDF FILE EXPLORATION")
    print("=" * 70)

    print(f"\nFile:")
    print(file_path)

    cdf = cdflib.CDF(str(file_path))

    # --------------------------------------------------------
    # Global CDF information
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("CDF INFO")
    print("-" * 70)

    info = cdf.cdf_info()

    print(info)

    # --------------------------------------------------------
    # Variables
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("VARIABLES")
    print("-" * 70)

    variables = info.get("zVariables", [])

    print(f"\nNumber of variables: {len(variables)}")

    for variable in variables:

        print("\n" + "." * 60)
        print("Variable:", variable)

        try:

            var_info = cdf.varinq(variable)

            print("Data type:", var_info.Data_Type)
            print("Number of elements:", var_info.Num_Elements)
            print("Dimensions:", var_info.Dim_Sizes)

            # Read the actual data
            data = cdf.varget(variable)

            print("Shape:", np.shape(data))

            if isinstance(data, np.ndarray):
                print("dtype:", data.dtype)

                if data.size > 0:

                    print("Minimum:", np.nanmin(data))
                    print("Maximum:", np.nanmax(data))
                    print("Mean:", np.nanmean(data))

                    print("\nFirst few values:")

                    if data.ndim == 1:
                        print(data[:10])

                    elif data.ndim == 2:
                        print(data[:5, :5])

                    else:
                        print(data.flat[:10])

            else:
                print("Value:", data)

        except Exception as e:
            print("Could not read variable.")
            print("Error:", e)

    # --------------------------------------------------------
    # Attributes
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("GLOBAL ATTRIBUTES")
    print("-" * 70)

    try:

        attributes = info.get("Attributes", {})

        for attr_name in attributes:
            print("\nAttribute:", attr_name)

            try:
                value = cdf.attget(attr_name)

                print(value)

            except Exception as e:
                print("Could not read:", e)

    except Exception as e:
        print("Could not read attributes:", e)


# ============================================================
# 3. HDF5 EXPLORATION
# ============================================================

def explore_hdf5(file_path):

    try:
        import h5py
    except ImportError:
        print("\nInstall h5py:")
        print("pip install h5py")
        return

    print("\n" + "=" * 70)
    print("HDF5 FILE EXPLORATION")
    print("=" * 70)

    print("File:", file_path)

    with h5py.File(file_path, "r") as f:

        def print_structure(name, obj):

            if isinstance(obj, h5py.Dataset):

                print("\nDATASET")
                print("Name:", name)
                print("Shape:", obj.shape)
                print("Datatype:", obj.dtype)

                if obj.size > 0:
                    try:
                        data = obj[...]

                        print("Minimum:", np.nanmin(data))
                        print("Maximum:", np.nanmax(data))
                        print("Mean:", np.nanmean(data))

                        print("Sample:", data.flat[:10])

                    except Exception as e:
                        print("Could not read data:", e)

            elif isinstance(obj, h5py.Group):

                print("\nGROUP")
                print("Name:", name)

        f.visititems(print_structure)


# ============================================================
# 4. NETCDF EXPLORATION
# ============================================================

def explore_netcdf(file_path):

    try:
        import xarray as xr
    except ImportError:
        print("\nInstall xarray:")
        print("pip install xarray netCDF4")
        return

    print("\n" + "=" * 70)
    print("NETCDF EXPLORATION")
    print("=" * 70)

    print("File:", file_path)

    try:

        ds = xr.open_dataset(file_path)

        print("\nDATASET")
        print("-" * 70)

        print(ds)

        print("\nDIMENSIONS")
        print("-" * 70)

        for name, size in ds.sizes.items():
            print(name, "=", size)

        print("\nVARIABLES")
        print("-" * 70)

        for name in ds.data_vars:

            data = ds[name]

            print("\nVariable:", name)
            print("Dimensions:", data.dims)
            print("Shape:", data.shape)
            print("Datatype:", data.dtype)

            try:
                print("Minimum:", float(data.min()))
                print("Maximum:", float(data.max()))
                print("Mean:", float(data.mean()))
            except:
                pass

            print("Attributes:")
            for key, value in data.attrs.items():
                print(" ", key, "=", value)

        print("\nGLOBAL ATTRIBUTES")
        print("-" * 70)

        for key, value in ds.attrs.items():
            print(key, "=", value)

        ds.close()

    except Exception as e:
        print("Could not open NetCDF:")
        print(e)


# ============================================================
# 5. MAIN PROGRAM
# ============================================================

def main():

    files = find_files()

    if not files:
        print("\nNo files found.")
        return

    print("\n" + "=" * 70)
    print("FILE TYPES FOUND")
    print("=" * 70)

    extensions = {}

    for file in files:

        ext = file.suffix.lower()

        if ext not in extensions:
            extensions[ext] = []

        extensions[ext].append(file)

    for ext, file_list in extensions.items():

        print(f"\n{ext if ext else '[no extension]'} : {len(file_list)} file(s)")

        for file in file_list:
            print("   ", file.name)

    # --------------------------------------------------------
    # Automatically explore recognized files
    # --------------------------------------------------------

    for file in files:

        ext = file.suffix.lower()

        if ext == ".cdf":

            explore_cdf(file)

        elif ext in [".h5", ".hdf5"]:

            explore_hdf5(file)

        elif ext in [".nc", ".nc4", ".netcdf"]:

            explore_netcdf(file)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()