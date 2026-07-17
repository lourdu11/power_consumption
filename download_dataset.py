import urllib.request
import zipfile
import os

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
zip_path = "household_power_consumption.zip"
txt_path = "household_power_consumption.txt"

if not os.path.exists(txt_path):
    print("Downloading dataset (this may take a few minutes)...")
    try:
        urllib.request.urlretrieve(url, zip_path)
        print("Download complete. Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall()
        print(f"Extracted {txt_path} successfully!")
        os.remove(zip_path) # Clean up the zip file
    except Exception as e:
        print(f"Failed to download or extract: {e}")
else:
    print(f"{txt_path} already exists!")
