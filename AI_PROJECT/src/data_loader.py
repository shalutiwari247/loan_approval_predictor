import os
import urllib.request

def download_data():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    urls = {
        'train.csv': 'https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv',
        'test.csv': 'https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/test.csv'
    }
    
    for filename, url in urls.items():
        filepath = os.path.join(data_dir, filename)
        print(f"Downloading {filename} from {url}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            print(f"Successfully downloaded and saved to {filepath}")
        except Exception as e:
            print(f"Error downloading {filename}: {e}")

if __name__ == "__main__":
    download_data()
