import os
import requests

# Directory to save data
DATA_DIR = "C:/Users/Kirtan/Downloads/cloud_project/data"
os.makedirs(DATA_DIR, exist_ok=True)

# Dictionary of indicators and their download URLs (CSV)
world_bank_urls = {
    "GDP_Growth": "http://api.worldbank.org/v2/en/indicator/NY.GDP.MKTP.KD.ZG?downloadformat=csv",
    "Inflation": "http://api.worldbank.org/v2/en/indicator/FP.CPI.TOTL.ZG?downloadformat=csv",
    "Trade": "http://api.worldbank.org/v2/en/indicator/NE.TRD.GNFS.ZS?downloadformat=csv",
    "Population": "http://api.worldbank.org/v2/en/indicator/SP.POP.TOTL?downloadformat=csv",
    "Unemployment": "http://api.worldbank.org/v2/en/indicator/SL.UEM.TOTL.ZS?downloadformat=csv"
}

def download_csv(indicator_name, url):
    print(f" Downloading {indicator_name}...")
    response = requests.get(url)
    
    if response.status_code == 200 and "zip" in response.headers.get("Content-Type", ""):
        zip_path = os.path.join(DATA_DIR, f"{indicator_name}.zip")
        
        # Save ZIP file
        with open(zip_path, "wb") as f:
            f.write(response.content)
        print(f" Saved: {zip_path}")
        print(" Unzip the file manually and use the correct CSV (usually starts with 'API_') for Spark processing.")
    else:
        print(f" Failed to download {indicator_name}: HTTP {response.status_code}")

if __name__ == "__main__":
    for name, url in world_bank_urls.items():
        download_csv(name, url)
